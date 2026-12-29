from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.chatbot import PolicyChatbot
from src.config import PROJECT_ROOT, load_settings
from src.llm_client import LLMError, create_llm_client
from src.pdf_loader import load_policies_from_directory, load_policy_from_bytes
from src.schemas import PolicyAnswer, PolicyChunk

st.set_page_config(
    page_title="Drive-Safe Policy Assistant",
    page_icon="🛡️",
    layout="wide",
)


def _format_markdown_export(records: list[dict[str, object]], policy_sources: dict[str, str]) -> str:
    lines = [
        "# Drive-Safe Motor Insurance Chatbot — Conversation Log",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Loaded Policies:** {', '.join(policy_sources.keys()) if policy_sources else 'None'}",
        "",
        "---",
        "",
    ]
    turn = 0
    for rec in records:
        if rec["role"] == "user":
            turn += 1
            lines.append(f"## Turn {turn} — Customer")
            lines.append("")
            lines.append(f"> {rec['content']}")
            lines.append("")
        else:
            ans: PolicyAnswer = rec["answer"]  # type: ignore[assignment]
            lines.append("### Assistant")
            lines.append("")
            lines.append(ans.reply)
            lines.append("")
            lines.append(f"- **Supported:** `{ans.is_supported}`")
            if ans.rewritten_query and ans.rewritten_query != rec.get("raw_question", ""):
                lines.append(f"- **Resolved Search Query:** `{ans.rewritten_query}`")
            if ans.is_supported and ans.source_quote:
                meta_parts = []
                if ans.policy_name:
                    meta_parts.append(ans.policy_name)
                if ans.page_number is not None:
                    meta_parts.append(f"Page {ans.page_number}")
                if ans.section:
                    meta_parts.append(ans.section)
                meta_str = " | ".join(meta_parts) if meta_parts else "Policy Document"
                lines.append(f"- **Policy Reference ({meta_str}):**")
                lines.append(f"  > \"{ans.source_quote}\"")
            else:
                lines.append("- **Policy Reference:** *(none — not supported by policy documents)*")
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(ans.to_assignment_dict(), ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")
            lines.append("---")
            lines.append("")
    return "\n".join(lines)


def _format_json_export(records: list[dict[str, object]]) -> str:
    turns = []
    for rec in records:
        if rec["role"] == "user":
            turns.append({"role": "user", "message": rec["content"]})
        else:
            ans: PolicyAnswer = rec["answer"]  # type: ignore[assignment]
            turns.append(
                {
                    "role": "assistant",
                    "structured_output": ans.to_assignment_dict(),
                    "policy_name": ans.policy_name,
                    "page_number": ans.page_number,
                    "section": ans.section,
                    "quote_verified": ans.quote_verified,
                    "rewritten_query": ans.rewritten_query,
                }
            )
    return json.dumps(turns, ensure_ascii=False, indent=2)


def _load_disk_policies(policies_dir: Path, chunk_max_chars: int, chunk_overlap_chars: int) -> tuple[dict[str, str], list[PolicyChunk]]:
    return load_policies_from_directory(
        policies_dir=policies_dir,
        fallback_root=PROJECT_ROOT,
        chunk_max_chars=chunk_max_chars,
        chunk_overlap_chars=chunk_overlap_chars,
    )


def _init_session() -> None:
    settings = load_settings()
    if "settings" not in st.session_state:
        st.session_state.settings = settings
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "policy_sources" not in st.session_state or "chunks" not in st.session_state:
        sources, chunks = _load_disk_policies(
            settings.policies_dir,
            settings.chunk_max_chars,
            settings.chunk_overlap_chars,
        )
        st.session_state.policy_sources = sources
        st.session_state.chunks = chunks
        st.session_state.corpus_signature = tuple(sorted(sources.items()))

    if "chatbot" not in st.session_state:
        llm_client = None
        llm_error = ""
        try:
            llm_client = create_llm_client(settings)
        except LLMError as exc:
            llm_error = str(exc)
        st.session_state.llm_error = llm_error
        st.session_state.chatbot = PolicyChatbot(
            chunks=st.session_state.chunks,
            llm_client=llm_client,
            settings=settings,
            policy_sources=st.session_state.policy_sources,
        )


def _rebuild_chatbot(sources: dict[str, str], chunks: list[PolicyChunk], keep_history: bool = False) -> None:
    settings = load_settings()
    st.session_state.settings = settings
    st.session_state.policy_sources = sources
    st.session_state.chunks = chunks
    st.session_state.corpus_signature = tuple(sorted(sources.items()))

    llm_client = None
    llm_error = ""
    try:
        llm_client = create_llm_client(settings)
    except LLMError as exc:
        llm_error = str(exc)
    st.session_state.llm_error = llm_error

    old_history = st.session_state.chatbot.history if keep_history and "chatbot" in st.session_state else []
    bot = PolicyChatbot(chunks=chunks, llm_client=llm_client, settings=settings, policy_sources=sources)
    bot.history = list(old_history)
    st.session_state.chatbot = bot


def _render_policy_reference(ans: PolicyAnswer, show_debug: bool) -> None:
    with st.expander("View Policy Reference"):
        if ans.is_supported and ans.source_quote:
            badge = "Verified verbatim extract" if ans.quote_verified else "Unverified extract"
            meta_parts = []
            if ans.policy_name:
                meta_parts.append(f"**Policy:** {ans.policy_name}")
            if ans.page_number is not None:
                meta_parts.append(f"**Page:** {ans.page_number}")
            if ans.section:
                meta_parts.append(f"**Section:** {ans.section}")
            st.caption(f"{badge}  •  " + "  |  ".join(meta_parts) if meta_parts else badge)
            st.markdown(f"> \"{ans.source_quote}\"")
        else:
            st.caption("No supporting policy clause found.")
            if ans.verification_note:
                st.write(ans.verification_note)

        st.markdown("**Structured Output JSON**")
        st.json(ans.to_assignment_dict())

    if show_debug and (ans.rewritten_query or ans.retrieved_chunks):
        with st.expander("View Retrieval Debug"):
            if ans.rewritten_query:
                st.markdown(f"**Standalone search query:** `{ans.rewritten_query}`")
            for res in ans.retrieved_chunks:
                c = res.chunk
                st.markdown(
                    f"**#{res.rank}** `{c.policy_name}` — Page {c.page_number} — *{c.section}* "
                    f"(RRF: `{res.score}`, BM25: `{res.bm25_score}`, TF-IDF: `{res.tfidf_score}`)"
                )
                st.caption(c.text[:350] + ("..." if len(c.text) > 350 else ""))


def main() -> None:
    _init_session()
    settings = st.session_state.settings

    st.title("Drive-Safe Motor Insurance Assistant")
    st.caption(
        "Ask questions about **Drive-Safe Essential** and **Drive-Safe Comprehensive** policies. "
        "Every answer is strictly grounded in the uploaded policy PDFs with verbatim source extracts."
    )

    with st.sidebar:
        st.header("Policy Documents")
        sources: dict[str, str] = st.session_state.policy_sources
        chunks: list[PolicyChunk] = st.session_state.chunks

        if sources:
            for policy_name, fname in sources.items():
                count = sum(1 for c in chunks if c.policy_name == policy_name)
                st.success(f"**{policy_name}**\n\n`{fname}` ({count} chunks)")
        else:
            st.warning(
                "No policy PDFs found in `policies/` yet. "
                "Drop **Drive-Safe Essential** and **Drive-Safe Comprehensive** PDFs into `policies/` "
                "or upload them below."
            )

        uploaded_files = st.file_uploader(
            "Upload policy PDF(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Use this if you haven't copied the PDFs into the policies/ folder.",
        )
        if uploaded_files:
            if st.button("Load Uploaded PDFs", use_container_width=True):
                new_sources: dict[str, str] = {}
                new_chunks: list[PolicyChunk] = []
                for uf in uploaded_files:
                    p_name, p_chunks = load_policy_from_bytes(
                        filename=uf.name,
                        data=uf.getvalue(),
                        chunk_max_chars=settings.chunk_max_chars,
                        chunk_overlap_chars=settings.chunk_overlap_chars,
                    )
                    new_sources[p_name] = uf.name
                    new_chunks.extend(p_chunks)
                _rebuild_chatbot(new_sources, new_chunks, keep_history=False)
                st.session_state.messages = []
                st.rerun()

        if st.button("Reload from policies/", use_container_width=True):
            disk_sources, disk_chunks = _load_disk_policies(
                settings.policies_dir,
                settings.chunk_max_chars,
                settings.chunk_overlap_chars,
            )
            _rebuild_chatbot(disk_sources, disk_chunks, keep_history=False)
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.header("LLM Configuration")
        provider = settings.resolve_provider()
        if settings.is_llm_configured() and provider:
            st.info(f"**Provider:** `{provider}`\n\n**Model:** `{settings.active_model_name()}`")
        else:
            st.error(
                "LLM not configured. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, "
                "`OPENAI_API_KEY`, `GROQ_API_KEY`, or `LLM_PROVIDER=ollama`."
            )

        st.divider()
        st.header("Controls")
        show_debug = st.toggle("Show retrieval debug info", value=False)
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.chatbot.reset()
            st.session_state.messages = []
            st.rerun()

        if st.session_state.messages:
            md_export = _format_markdown_export(st.session_state.messages, sources)
            json_export = _format_json_export(st.session_state.messages)
            st.download_button(
                "Export Log (Markdown)",
                data=md_export,
                file_name="drivesafe_conversation_log.md",
                mime="text/markdown",
                use_container_width=True,
            )
            st.download_button(
                "Export Log (JSON)",
                data=json_export,
                file_name="drivesafe_conversation_log.json",
                mime="application/json",
                use_container_width=True,
            )

        st.divider()
        with st.expander("Mandatory Test Questions"):
            sample_questions = [
                "Hi, I have a 1600cc car. What will my compulsory deductible be?",
                "And what if it were a 2200cc car?",
                "Is there an option to reduce my annual premium?",
                "If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?",
                "Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?",
                "Can I add Zero Depreciation to the Essential plan instead?",
                "Does Drive-Safe offer a No Claim Bonus (NCB) discount after 3 claim-free years?",
            ]
            for i, q in enumerate(sample_questions, start=1):
                if st.button(f"{i}. {q[:44]}...", key=f"sample_{i}", use_container_width=True, help=q):
                    st.session_state.pending_prompt = q
                    st.rerun()

    # Render conversation history.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            else:
                ans: PolicyAnswer = msg["answer"]
                st.write(ans.reply)
                _render_policy_reference(ans, show_debug=show_debug)

    user_input = st.chat_input("Ask a question about Drive-Safe Essential or Comprehensive...")
    prompt = st.session_state.pending_prompt or user_input
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching policy documents..."):
                answer = st.session_state.chatbot.ask(prompt)
            st.write(answer.reply)
            _render_policy_reference(answer, show_debug=show_debug)

        st.session_state.messages.append(
            {"role": "assistant", "answer": answer, "raw_question": prompt}
        )


if __name__ == "__main__":
    main()
