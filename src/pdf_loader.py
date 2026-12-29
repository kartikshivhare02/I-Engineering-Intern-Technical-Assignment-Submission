from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from src.schemas import PolicyChunk

# Common filenames to ignore when scanning the project root as a fallback.
IGNORED_PDF_NAMES = {
    "ai engineer- technical assignment.pdf",
    "ai engineer - technical assignment.pdf",
}

_SECTION_NUM_RE = re.compile(r"^(?:section\s+)?\d+(?:\.\d+)*[.):]?\s+[A-Z][^\n]{2,80}$", re.IGNORECASE)
_INLINE_SECTION_RE = re.compile(r"(SECTION\s+\d+\s*:\s*[A-Z][A-Z0-9 &/(),\-–—]{2,70})")
_ALL_CAPS_RE = re.compile(r"^[A-Z][A-Z0-9 &/(),\-–—]{3,70}$")


def clean_text(text: str) -> str:
    """Normalize whitespace and invisible PDF characters while preserving exact wording."""
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs on each line without destroying newlines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Drop excessive consecutive blank lines
    cleaned_lines: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                cleaned_lines.append("")
        else:
            blank_count = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def infer_policy_name(filename: str, first_page_text: str = "") -> str:
    """Derive a human-readable policy name from the filename or first page."""
    stem = Path(filename).stem
    lower_stem = stem.lower()
    if "essential" in lower_stem:
        return "Drive-Safe Essential"
    if "comprehensive" in lower_stem:
        return "Drive-Safe Comprehensive"

    sample = first_page_text[:600].lower()
    if "drive-safe essential" in sample or "essential plan" in sample:
        return "Drive-Safe Essential"
    if "drive-safe comprehensive" in sample or "comprehensive plan" in sample:
        return "Drive-Safe Comprehensive"

    pretty = re.sub(r"[_\-]+", " ", stem).strip()
    return pretty.title() if pretty else filename


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) < 3 or len(s) > 85:
        return False
    if s.endswith(".") and not re.match(r"^\d+\.", s):
        return False
    if _SECTION_NUM_RE.match(s):
        return True
    if _ALL_CAPS_RE.match(s) and any(ch.isalpha() for ch in s):
        return True
    return False


def _format_table(rows: list[list[str | None]]) -> str:
    """Render an extracted PDF table cleanly so row labels stay attached to values."""
    cleaned_rows: list[str] = []
    for row in rows:
        cells = [clean_text(c).replace("\n", " ") if c else "" for c in row]
        if any(cells):
            cleaned_rows.append(" | ".join(cells))
    return "\n".join(cleaned_rows)


def _extract_page_text_with_tables(page: pymupdf.Page) -> str:
    """Extract readable page text, appending structured tables when detected."""
    raw_text = clean_text(page.get_text("text"))
    table_blocks: list[str] = []
    try:
        tables = page.find_tables()
        for tbl in getattr(tables, "tables", []):
            extracted = tbl.extract()
            formatted = _format_table(extracted)
            if formatted and len(formatted.splitlines()) >= 2:
                # Avoid duplicating if every row already appears verbatim on a single line
                if formatted not in raw_text:
                    table_blocks.append(formatted)
    except Exception:
        # Table extraction is best-effort; fall back silently to raw page text.
        pass

    if table_blocks:
        tables_str = "\n\n".join(f"[Table]\n{block}" for block in table_blocks)
        return f"{raw_text}\n\n{tables_str}".strip() if raw_text else tables_str
    return raw_text


def _split_paragraphs_into_chunks(
    text: str,
    policy_name: str,
    source_file: str,
    page_number: int,
    initial_section: str,
    chunk_max_chars: int,
    chunk_overlap_chars: int,
    start_idx: int,
) -> tuple[list[PolicyChunk], str]:
    """Chunk a single page while respecting paragraph boundaries and tracking headings."""
    # Ensure "SECTION N: ..." headings start their own paragraph so chunk sections stay exact.
    text = re.sub(r"[ \t]*(?=\bSECTION\s+\d+\s*:)", "\n\n", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[PolicyChunk] = []
    current_section = initial_section
    buffer: list[str] = []
    buffer_len = 0
    idx = start_idx

    def _flush(buf: list[str], section: str) -> None:
        nonlocal idx
        body = "\n\n".join(buf).strip()
        if not body:
            return
        slug = re.sub(r"[^a-z0-9]+", "-", policy_name.lower()).strip("-") or "policy"
        chunks.append(
            PolicyChunk(
                chunk_id=f"{slug}-p{page_number}-c{idx}",
                policy_name=policy_name,
                source_file=source_file,
                page_number=page_number,
                section=section,
                text=body,
            )
        )
        idx += 1

    for para in paragraphs:
        first_line = para.splitlines()[0].strip()
        inline_match = _INLINE_SECTION_RE.search(para)
        # Update section if paragraph starts with a heading or contains an inline "SECTION N:" header.
        if _looks_like_heading(first_line) and not first_line.startswith("[Table]"):
            # Flush previous section before starting a new heading when buffer has real content.
            if buffer and buffer_len >= 120:
                _flush(buffer, current_section)
                buffer = []
                buffer_len = 0
            current_section = first_line[:80]
        elif inline_match and not first_line.startswith("[Table]"):
            # If the paragraph is mostly the new section after a previous sentence, update section cleanly.
            if inline_match.start() > 0 and buffer:
                _flush(buffer, current_section)
                buffer = []
                buffer_len = 0
            current_section = inline_match.group(1).strip()[:80]

        para_len = len(para)
        if buffer and buffer_len + para_len + 2 > chunk_max_chars:
            _flush(buffer, current_section)
            # Carry trailing paragraph overlap so adjacent clauses stay linked.
            overlap_buf: list[str] = []
            overlap_len = 0
            for prev in reversed(buffer):
                if overlap_len + len(prev) <= chunk_overlap_chars:
                    overlap_buf.insert(0, prev)
                    overlap_len += len(prev) + 2
                else:
                    break
            buffer = overlap_buf
            buffer_len = sum(len(x) + 2 for x in buffer)

        # Handle unusually long single paragraphs by splitting on sentence boundaries.
        if para_len > chunk_max_chars * 1.4:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sub_buf: list[str] = []
            sub_len = 0
            for sent in sentences:
                if sub_buf and sub_len + len(sent) + 1 > chunk_max_chars:
                    _flush(sub_buf, current_section)
                    sub_buf = sub_buf[-1:] if chunk_overlap_chars > 0 else []
                    sub_len = sum(len(x) + 1 for x in sub_buf)
                sub_buf.append(sent)
                sub_len += len(sent) + 1
            if sub_buf:
                buffer.append(" ".join(sub_buf))
                buffer_len += len(buffer[-1]) + 2
        else:
            buffer.append(para)
            buffer_len += para_len + 2

    if buffer:
        _flush(buffer, current_section)

    return chunks, current_section


def load_policy_document(
    source_name: str,
    doc: pymupdf.Document,
    chunk_max_chars: int = 900,
    chunk_overlap_chars: int = 150,
) -> tuple[str, list[PolicyChunk]]:
    """Extract all pages and chunks from an opened PyMuPDF document."""
    first_page_text = clean_text(doc[0].get_text("text")) if len(doc) > 0 else ""
    policy_name = infer_policy_name(source_name, first_page_text)
    chunks: list[PolicyChunk] = []
    current_section = "General"
    idx = 0

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        page_text = _extract_page_text_with_tables(page)
        if not page_text:
            continue
        page_chunks, current_section = _split_paragraphs_into_chunks(
            text=page_text,
            policy_name=policy_name,
            source_file=source_name,
            page_number=page_idx + 1,
            initial_section=current_section,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
            start_idx=idx,
        )
        chunks.extend(page_chunks)
        idx += len(page_chunks)

    return policy_name, chunks


def load_policy_from_path(
    pdf_path: Path,
    chunk_max_chars: int = 900,
    chunk_overlap_chars: int = 150,
) -> tuple[str, list[PolicyChunk]]:
    """Load and chunk a policy PDF from disk."""
    with pymupdf.open(str(pdf_path)) as doc:
        return load_policy_document(
            source_name=pdf_path.name,
            doc=doc,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )


def load_policy_from_bytes(
    filename: str,
    data: bytes,
    chunk_max_chars: int = 900,
    chunk_overlap_chars: int = 150,
) -> tuple[str, list[PolicyChunk]]:
    """Load and chunk a policy PDF from raw bytes (used by Streamlit uploader)."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return load_policy_document(
            source_name=filename,
            doc=doc,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )


def discover_policy_pdfs(policies_dir: Path, fallback_root: Path | None = None) -> list[Path]:
    """Find policy PDF files in policies_dir (or fallback_root excluding the assignment PDF)."""
    pdfs: list[Path] = []
    if policies_dir.exists():
        pdfs = sorted(p for p in policies_dir.glob("*.pdf") if p.name.lower() not in IGNORED_PDF_NAMES)

    if not pdfs and fallback_root is not None and fallback_root.exists():
        pdfs = sorted(p for p in fallback_root.glob("*.pdf") if p.name.lower() not in IGNORED_PDF_NAMES)

    return pdfs


def load_policies_from_directory(
    policies_dir: Path,
    fallback_root: Path | None = None,
    chunk_max_chars: int = 900,
    chunk_overlap_chars: int = 150,
) -> tuple[dict[str, str], list[PolicyChunk]]:
    """Load all discovered policy PDFs.

    Returns:
        (policy_sources, chunks) where policy_sources maps policy_name -> filename.
    """
    pdf_paths = discover_policy_pdfs(policies_dir, fallback_root=fallback_root)
    policy_sources: dict[str, str] = {}
    all_chunks: list[PolicyChunk] = []

    for pdf_path in pdf_paths:
        policy_name, chunks = load_policy_from_path(
            pdf_path,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )
        policy_sources[policy_name] = pdf_path.name
        all_chunks.extend(chunks)

    return policy_sources, all_chunks
