from __future__ import annotations

import re

from src.schemas import PolicyAnswer, PolicyChunk, RawLLMAnswer, RetrievalResult

_SMART_TRANS = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "•": " ",
        "●": " ",
        "▪": " ",
        "·": " ",
        "\xa0": " ",
        "\u200b": "",
    }
)


def normalize_for_match(text: str) -> str:
    """Normalize cosmetic typography/whitespace differences without altering words or numbers."""
    text = text.translate(_SMART_TRANS)
    # Treat PDF table pipes as spaces for matching quotes copied from table rows.
    text = text.replace("|", " ")
    # Collapse whitespace and lowercase for resilient verbatim substring checks.
    text = re.sub(r"\s+", " ", text).strip().lower()
    # Strip trailing/leading stray quotes added by some LLMs.
    text = text.strip("\"' ")
    return text


def _split_quote_segments(source_quote: str) -> list[str]:
    """Split multi-clause quotes separated by ellipsis markers into individual segments."""
    if not source_quote.strip():
        return []
    parts = re.split(r"\s*(?:\.{3,}|…)\s*", source_quote.strip())
    return [p.strip(" \"'") for p in parts if p.strip(" \"'")]


def verify_quote_against_chunks(
    source_quote: str,
    retrieved_results: list[RetrievalResult],
) -> tuple[bool, PolicyChunk | None, str]:
    """Verify that every segment of source_quote appears verbatim in retrieved chunks.

    Returns:
        (is_verified, primary_matched_chunk, note)
    """
    segments = _split_quote_segments(source_quote)
    if not segments:
        return False, None, "No supporting quote was provided."

    normalized_chunks: list[tuple[PolicyChunk, str]] = [
        (res.chunk, normalize_for_match(res.chunk.text)) for res in retrieved_results
    ]

    matched_chunks: list[PolicyChunk] = []
    missing_segments: list[str] = []

    for seg in segments:
        norm_seg = normalize_for_match(seg)
        if len(norm_seg) < 6:
            # Ignore tiny filler fragments like "and" or punctuation artifacts.
            continue
        found_chunk: PolicyChunk | None = None
        for chunk, norm_chunk_text in normalized_chunks:
            if norm_seg in norm_chunk_text:
                found_chunk = chunk
                break
        if found_chunk is None:
            missing_segments.append(seg)
        else:
            matched_chunks.append(found_chunk)

    if not matched_chunks:
        return False, None, "Quoted text did not match any retrieved policy excerpt verbatim."

    if missing_segments:
        return (
            False,
            matched_chunks[0],
            f"{len(missing_segments)} quoted segment(s) could not be verified verbatim in the retrieved excerpts.",
        )

    return True, matched_chunks[0], "Verbatim policy extract verified."


_SECTION_HEADING_RE = re.compile(r"(SECTION\s+\d+\s*:\s*[^\n]+)", re.IGNORECASE)


def _find_section_for_quote(quote: str, chunk: PolicyChunk) -> str:
    """Find the exact nearest preceding 'SECTION N:' heading inside chunk.text for quote."""
    norm_chunk = normalize_for_match(chunk.text)
    segments = _split_quote_segments(quote)
    if not segments:
        return chunk.section

    target = normalize_for_match(segments[0])
    pos = norm_chunk.find(target)
    if pos == -1:
        return chunk.section

    # Scan headings in raw chunk text and pick the last one appearing before the quote.
    best_heading = ""
    for match in _SECTION_HEADING_RE.finditer(chunk.text):
        norm_before = normalize_for_match(chunk.text[: match.start()])
        if len(norm_before) <= pos:
            best_heading = match.group(1).strip()
        else:
            break
    return best_heading or chunk.section


def enforce_grounding(
    raw: RawLLMAnswer,
    retrieved_results: list[RetrievalResult],
    rewritten_query: str = "",
) -> PolicyAnswer:
    """Apply deterministic anti-hallucination verification on top of LLM structured output."""
    if not raw.is_supported:
        return PolicyAnswer(
            reply=raw.reply
            or "I could not find this information in the provided Drive-Safe policy documents.",
            source_quote="",
            is_supported=False,
            policy_name="",
            page_number=None,
            section="",
            quote_verified=False,
            verification_note="Answer marked unsupported by the policy documents.",
            rewritten_query=rewritten_query,
            retrieved_chunks=retrieved_results,
        )

    # Model claimed supported, so we require a non-empty verbatim quote from retrieved chunks.
    if not raw.source_quote.strip():
        return PolicyAnswer(
            reply=(
                "I could not verify a supporting clause for this answer in the provided "
                "Drive-Safe policy documents, so I cannot confirm it reliably."
            ),
            source_quote="",
            is_supported=False,
            policy_name="",
            page_number=None,
            section="",
            quote_verified=False,
            verification_note="Rejected: model returned is_supported=true with an empty source_quote.",
            rewritten_query=rewritten_query,
            retrieved_chunks=retrieved_results,
        )

    verified, matched_chunk, note = verify_quote_against_chunks(raw.source_quote, retrieved_results)

    if not verified:
        return PolicyAnswer(
            reply=(
                "I could not verify an exact verbatim reference for this answer in the provided "
                "Drive-Safe policy documents. Please rephrase your question or check the policy "
                "document directly."
            ),
            source_quote="",
            is_supported=False,
            policy_name="",
            page_number=None,
            section="",
            quote_verified=False,
            verification_note=f"Rejected: {note}",
            rewritten_query=rewritten_query,
            retrieved_chunks=retrieved_results,
        )

    # Backfill reliable metadata from the actually matched chunk when available.
    policy_name = raw.policy_name or (matched_chunk.policy_name if matched_chunk else "")
    page_number = matched_chunk.page_number if matched_chunk else raw.page_number
    section = _find_section_for_quote(raw.source_quote, matched_chunk) if matched_chunk else raw.section

    return PolicyAnswer(
        reply=raw.reply,
        source_quote=raw.source_quote.strip(),
        is_supported=True,
        policy_name=policy_name,
        page_number=page_number,
        section=section,
        quote_verified=True,
        verification_note=note,
        rewritten_query=rewritten_query,
        retrieved_chunks=retrieved_results,
    )
