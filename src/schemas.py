from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PolicyChunk(BaseModel):
    """A retrievable segment extracted from a motor insurance policy PDF."""

    chunk_id: str
    policy_name: str
    source_file: str
    page_number: int
    section: str = "General"
    text: str


class RetrievalResult(BaseModel):
    """A ranked policy chunk returned by the hybrid retriever."""

    chunk: PolicyChunk
    score: float
    bm25_score: float = 0.0
    tfidf_score: float = 0.0
    rank: int = 0


class ChatMessage(BaseModel):
    """A single conversational message stored in memory."""

    role: Literal["user", "assistant"]
    content: str


class RawLLMAnswer(BaseModel):
    """Schema requested directly from the LLM (native JSON mode)."""

    reply: str = Field(..., description="Simple, customer-friendly answer strictly grounded in the policy text.")
    source_quote: str = Field(
        default="",
        description=(
            "Exact verbatim text copied from the provided policy excerpts supporting the answer. "
            "If combining two separate clauses, join them with ' ... '. Leave empty if unsupported."
        ),
    )
    is_supported: bool = Field(
        ...,
        description="True only if the provided policy excerpts explicitly support the reply.",
    )
    policy_name: str = Field(
        default="",
        description="Name of the policy document supporting the answer (e.g., 'Drive-Safe Essential', 'Drive-Safe Comprehensive', 'Both', or '').",
    )
    page_number: int | None = Field(
        default=None,
        description="1-based page number of the primary supporting excerpt, or null if unsupported.",
    )
    section: str = Field(
        default="",
        description="Section heading of the primary supporting excerpt, or '' if unsupported.",
    )

    @field_validator("source_quote", "policy_name", "section", mode="before")
    @classmethod
    def _none_to_empty(cls, value: object) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("reply", mode="before")
    @classmethod
    def _clean_reply(cls, value: object) -> str:
        return "" if value is None else str(value).strip()


class PolicyAnswer(RawLLMAnswer):
    """Final verified response returned by the chatbot."""

    quote_verified: bool = False
    verification_note: str = ""
    rewritten_query: str = ""
    retrieved_chunks: list[RetrievalResult] = Field(default_factory=list)

    def to_assignment_dict(self) -> dict[str, object]:
        """Exact JSON structure specified in the assignment prompt."""
        return {
            "reply": self.reply,
            "source_quote": self.source_quote if self.is_supported else "",
            "is_supported": self.is_supported,
        }
