from __future__ import annotations

import re

from pydantic import ValidationError

from src.config import Settings
from src.grounding import enforce_grounding
from src.llm_client import BaseLLMClient, LLMError
from src.retriever import HybridPolicyRetriever
from src.schemas import ChatMessage, PolicyAnswer, PolicyChunk, RawLLMAnswer, RetrievalResult

_REWRITE_SYSTEM_PROMPT = """You rewrite the user's latest message into ONE standalone search query for retrieving motor insurance policy excerpts.

Rules:
- Resolve pronouns and follow-up references using the conversation history (for example, "it", "that", "what if it were a 2200cc car?", "instead").
- Keep exact numbers, engine capacities (e.g., 1600cc, 2200cc), rupee amounts (e.g., ₹2,500), and plan names ("Essential", "Comprehensive") verbatim.
- If the latest message is already standalone, return it unchanged.
- Do NOT answer the question. Output ONLY the rewritten search query as a single short line."""

_ANSWER_SYSTEM_PROMPT = """You are a helpful, accurate customer support assistant for Drive-Safe motor insurance.
You answer customer questions about the Drive-Safe Essential and Drive-Safe Comprehensive policy documents using ONLY the retrieved policy excerpts provided to you.

Strict Grounding Rules:
1. Answer strictly from the provided policy excerpts. NEVER guess, assume, extrapolate, or use outside motor insurance knowledge.
2. Distinguish carefully between Drive-Safe Essential and Drive-Safe Comprehensive. Never apply a benefit, add-on, or exclusion from one plan to the other unless an excerpt explicitly says so.
3. Use the conversation history ONLY to resolve follow-up context (such as engine capacity like 2200cc, plan name, or topic discussed earlier). All factual claims must still come from the retrieved policy excerpts.
4. Exclusions and explicit "not available" statements ARE supported answers! For example, if an excerpt explicitly excludes laptops/personal belongings or states Zero Depreciation is not available under Essential, answer clearly ("No, ...") with "is_supported": true and quote the exact exclusion/restriction verbatim.
5. If the retrieved excerpts do NOT contain enough information to answer the question, clearly say that this information is not available in the provided policy documents, set "is_supported": false, and set "source_quote": "".
6. Keep "reply" simple, clear, and customer-friendly (no jargon dumps). When a customer asks about adding a voluntary deductible to a compulsory deductible (or any combined amount based on earlier context), explicitly state each component and the total sum, and quote ALL relevant clauses verbatim joined with " ... ".
7. Copy "source_quote" EXACTLY verbatim from the retrieved policy excerpts—do not paraphrase, summarize, or alter numbers/wording inside source_quote. If you need two separate clauses from the excerpts (e.g., compulsory deductible AND voluntary deductible), join the two exact verbatim snippets with " ... ".
8. Return ONLY a valid JSON object matching this exact structure:
{
  "reply": "Simple, customer-friendly answer.",
  "source_quote": "Exact verbatim extract from the policy excerpt (empty string if unsupported).",
  "is_supported": true,
  "policy_name": "Drive-Safe Essential | Drive-Safe Comprehensive | Both | ''",
  "page_number": 1,
  "section": "Section name from the excerpt (empty string if unsupported)"
}"""


def _is_likely_followup(question: str) -> bool:
    """Quick heuristic to decide whether contextual query rewriting is useful."""
    q = question.strip().lower()
    words = q.split()
    if len(words) <= 6:
        return True
    followup_markers = (
        r"\bit\b",
        r"\bthat\b",
        r"\bthis\b",
        r"\bthey\b",
        r"\bthem\b",
        r"\bthose\b",
        r"\binstead\b",
        r"\bwhat if\b",
        r"\band what\b",
        r"\bsame\b",
        r"\bin addition\b",
        r"\bmy car\b",
    )
    return any(re.search(pattern, q) for pattern in followup_markers)


def _format_history(history: list[ChatMessage], max_turns: int) -> str:
    """Format recent user/assistant message pairs for prompt context."""
    recent = history[-(max_turns * 2) :]
    if not recent:
        return "None (this is the first message in the conversation)."
    lines = []
    for msg in recent:
        role = "Customer" if msg.role == "user" else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _format_excerpts(results: list[RetrievalResult]) -> str:
    """Format retrieved chunks with clear metadata labels so the LLM can cite accurately."""
    if not results:
        return "No policy excerpts were retrieved."
    blocks = []
    for res in results:
        c = res.chunk
        blocks.append(
            f"[Excerpt {res.rank} | Policy: {c.policy_name} | Page: {c.page_number} | Section: {c.section}]\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _fallback_rewrite(question: str, history: list[ChatMessage]) -> str:
    """Deterministic fallback if LLM query rewriting fails: append last user question context."""
    prev_users = [m.content for m in history if m.role == "user"]
    if not prev_users:
        return question
    # Combine current question with up to the last two customer questions for lexical continuity.
    context_tail = " ".join(prev_users[-2:])
    return f"{question} (context: {context_tail})"


class PolicyChatbot:
    """Conversational RAG chatbot grounded strictly in Drive-Safe policy PDFs."""

    def __init__(
        self,
        chunks: list[PolicyChunk],
        llm_client: BaseLLMClient | None,
        settings: Settings,
        policy_sources: dict[str, str] | None = None,
    ) -> None:
        self.chunks = chunks
        self.policy_sources = policy_sources or {}
        self.retriever = HybridPolicyRetriever(chunks)
        self.llm_client = llm_client
        self.settings = settings
        self.history: list[ChatMessage] = []

    def reset(self) -> None:
        """Clear conversational memory."""
        self.history.clear()

    def _rewrite_query(self, question: str) -> str:
        """Rewrite a follow-up question into a standalone query for retrieval."""
        if not self.history or not _is_likely_followup(question):
            return question
        if self.llm_client is None:
            return _fallback_rewrite(question, self.history)

        prompt = (
            f"Conversation History:\n{_format_history(self.history, self.settings.max_history_turns)}\n\n"
            f"Latest Customer Message:\n{question}\n\n"
            "Standalone Search Query:"
        )
        try:
            rewritten = self.llm_client.complete_text(_REWRITE_SYSTEM_PROMPT, prompt).strip()
            rewritten = rewritten.splitlines()[0].strip().strip('"')
            return rewritten if rewritten else _fallback_rewrite(question, self.history)
        except Exception:
            return _fallback_rewrite(question, self.history)

    def _generate_raw_answer(
        self,
        question: str,
        rewritten_query: str,
        retrieved: list[RetrievalResult],
    ) -> RawLLMAnswer:
        """Invoke the LLM in JSON mode and validate the structured response with Pydantic."""
        assert self.llm_client is not None
        user_prompt = (
            f"Conversation History:\n{_format_history(self.history, self.settings.max_history_turns)}\n\n"
            f"Retrieved Policy Excerpts:\n{_format_excerpts(retrieved)}\n\n"
            f"Customer Question:\n{question}\n\n"
            f"(Resolved search query for reference: {rewritten_query})\n\n"
            "Respond with the required JSON object only."
        )

        last_err: Exception | None = None
        for attempt in range(2):
            prompt_to_send = user_prompt
            if attempt == 1 and last_err is not None:
                prompt_to_send += (
                    f"\n\nYour previous output could not be validated ({last_err}). "
                    "Return ONLY a valid JSON object matching the exact schema."
                )
            try:
                payload = self.llm_client.complete_json(_ANSWER_SYSTEM_PROMPT, prompt_to_send)
                return RawLLMAnswer.model_validate(payload)
            except (LLMError, ValidationError) as exc:
                last_err = exc
        raise LLMError(f"Could not obtain a valid structured answer from the LLM: {last_err}")

    def ask(self, question: str) -> PolicyAnswer:
        """Process one customer message with memory, retrieval, structured LLM output, and grounding."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return PolicyAnswer(
                reply="Please type a question about the Drive-Safe Essential or Comprehensive policy.",
                source_quote="",
                is_supported=False,
                verification_note="Empty query.",
            )

        if not self.chunks:
            return PolicyAnswer(
                reply=(
                    "No policy PDFs are loaded yet. Please place the Drive-Safe Essential and "
                    "Drive-Safe Comprehensive PDFs in the `policies/` folder (or upload them in the sidebar)."
                ),
                source_quote="",
                is_supported=False,
                verification_note="Policy corpus is empty.",
            )

        if self.llm_client is None:
            return PolicyAnswer(
                reply=(
                    "No LLM provider is configured yet. Copy `.env.example` to `.env` and add "
                    "your API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`) or set "
                    "`LLM_PROVIDER=ollama` to generate answers."
                ),
                source_quote="",
                is_supported=False,
                verification_note="LLM client not configured.",
            )

        rewritten_query = self._rewrite_query(cleaned_question)
        retrieved = self.retriever.retrieve(rewritten_query, top_k=self.settings.top_k)

        try:
            raw_answer = self._generate_raw_answer(cleaned_question, rewritten_query, retrieved)
        except LLMError as exc:
            return PolicyAnswer(
                reply=f"Sorry, I ran into an error reaching the language model: {exc}",
                source_quote="",
                is_supported=False,
                verification_note="LLM request failed.",
                rewritten_query=rewritten_query,
                retrieved_chunks=retrieved,
            )

        verified_answer = enforce_grounding(
            raw=raw_answer,
            retrieved_results=retrieved,
            rewritten_query=rewritten_query,
        )

        # Persist turn in conversational memory.
        self.history.append(ChatMessage(role="user", content=cleaned_question))
        self.history.append(ChatMessage(role="assistant", content=verified_answer.reply))

        return verified_answer
