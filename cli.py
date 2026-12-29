from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.chatbot import PolicyChatbot
from src.config import PROJECT_ROOT, load_settings
from src.llm_client import LLMError, create_llm_client
from src.pdf_loader import load_policies_from_directory


def _print_answer(answer, show_debug: bool = False) -> None:
    print(f"\nAssistant: {answer.reply}")
    print(f"  [is_supported={answer.is_supported}, quote_verified={answer.quote_verified}]")
    if answer.is_supported and answer.source_quote:
        meta = " | ".join(
            part
            for part in [
                answer.policy_name,
                f"Page {answer.page_number}" if answer.page_number is not None else "",
                answer.section,
            ]
            if part
        )
        print(f"  View Policy Reference ({meta or 'Policy Document'}):")
        print(f"    \"{answer.source_quote}\"")
    else:
        print("  View Policy Reference: (none — not supported by policy documents)")
        if answer.verification_note:
            print(f"    Note: {answer.verification_note}")
    if show_debug and answer.rewritten_query:
        print(f"  [Rewritten query: {answer.rewritten_query}]")
        for res in answer.retrieved_chunks:
            print(
                f"    #{res.rank} {res.chunk.policy_name} p{res.chunk.page_number} "
                f"({res.chunk.section}) score={res.score}"
            )


def _run_batch(
    bot: PolicyChatbot,
    questions_path: Path,
    md_out: Path | None,
    json_out: Path | None,
    show_debug: bool,
) -> None:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list):
        raise ValueError("Batch file must contain a JSON array of question strings.")

    md_lines = [
        "# Drive-Safe Chatbot — Mandatory Test Conversation Log",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Loaded Policies:** {', '.join(bot.policy_sources.keys()) or 'None'}",
        f"- **LLM Provider / Model:** `{bot.settings.resolve_provider() or 'none'}` / `{bot.settings.active_model_name()}`",
        "",
        "---",
        "",
    ]
    json_records = []

    for idx, q in enumerate(questions, start=1):
        print(f"\n=== Turn {idx} ===")
        print(f"Customer: {q}")
        ans = bot.ask(str(q))
        _print_answer(ans, show_debug=show_debug)

        md_lines.extend(
            [
                f"## Turn {idx}",
                "",
                f"**Customer:** {q}",
                "",
                f"**Assistant:** {ans.reply}",
                "",
                f"- **Supported:** `{ans.is_supported}`",
                f"- **Quote Verified:** `{ans.quote_verified}`",
            ]
        )
        if ans.rewritten_query and ans.rewritten_query != q:
            md_lines.append(f"- **Resolved Search Query:** `{ans.rewritten_query}`")
        if ans.is_supported and ans.source_quote:
            meta = " | ".join(
                part
                for part in [
                    ans.policy_name,
                    f"Page {ans.page_number}" if ans.page_number is not None else "",
                    ans.section,
                ]
                if part
            )
            md_lines.append(f"- **View Policy Reference ({meta}):**")
            md_lines.append(f"  > \"{ans.source_quote}\"")
        else:
            md_lines.append("- **View Policy Reference:** *(none — unsupported / unavailable in documents)*")
        md_lines.extend(
            [
                "",
                "```json",
                json.dumps(ans.to_assignment_dict(), ensure_ascii=False, indent=2),
                "```",
                "",
                "---",
                "",
            ]
        )

        json_records.append(
            {
                "turn": idx,
                "question": q,
                "rewritten_query": ans.rewritten_query,
                "structured_output": ans.to_assignment_dict(),
                "policy_name": ans.policy_name,
                "page_number": ans.page_number,
                "section": ans.section,
                "quote_verified": ans.quote_verified,
                "verification_note": ans.verification_note,
            }
        )

    if md_out:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text("\n".join(md_lines), encoding="utf-8")
        print(f"\nSaved Markdown log to: {md_out}")

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(json_records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON log to: {json_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive-Safe Motor Insurance Policy Chatbot CLI")
    parser.add_argument("--batch", type=Path, help="Path to JSON array of test questions to run in one conversation.")
    parser.add_argument("--out", type=Path, help="Output path for Markdown conversation log (batch mode).")
    parser.add_argument("--json-out", type=Path, help="Output path for JSON conversation log (batch mode).")
    parser.add_argument("--debug", action="store_true", help="Print rewritten search query and retrieved chunks.")
    args = parser.parse_args()

    settings = load_settings()
    policy_sources, chunks = load_policies_from_directory(
        policies_dir=settings.policies_dir,
        fallback_root=PROJECT_ROOT,
        chunk_max_chars=settings.chunk_max_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
    )

    print("Drive-Safe Motor Insurance Policy Assistant")
    if policy_sources:
        print(f"Loaded {len(policy_sources)} policy document(s) ({len(chunks)} chunks):")
        for name, fname in policy_sources.items():
            print(f"  - {name} ({fname})")
    else:
        print("Warning: No policy PDFs found in policies/. Add them and restart.")

    llm_client = None
    try:
        llm_client = create_llm_client(settings)
        print(f"LLM: {llm_client.provider_name} / {llm_client.model_name}")
    except LLMError as exc:
        print(f"Warning: {exc}")

    bot = PolicyChatbot(chunks=chunks, llm_client=llm_client, settings=settings, policy_sources=policy_sources)

    if args.batch:
        _run_batch(bot, args.batch, args.out, args.json_out, show_debug=args.debug)
        return

    print("\nType your question (or 'reset' to clear memory, 'quit' to exit).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if question.lower() == "reset":
            bot.reset()
            print("Conversation memory cleared.")
            continue

        ans = bot.ask(question)
        _print_answer(ans, show_debug=args.debug)


if __name__ == "__main__":
    main()
