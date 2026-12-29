from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.chatbot import PolicyChatbot
from src.config import Settings
from src.grounding import enforce_grounding, verify_quote_against_chunks
from src.llm_client import BaseLLMClient, LLMError, extract_json_object
from src.pdf_loader import discover_policy_pdfs, infer_policy_name, load_policies_from_directory
from src.retriever import HybridPolicyRetriever, tokenize
from src.schemas import PolicyChunk, RawLLMAnswer, RetrievalResult


def _create_temp_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 60), text, fontsize=11)
    doc.save(str(path))
    doc.close()


class MockLLMClient(BaseLLMClient):
    def __init__(
        self,
        rewrite_responses: list[str | Exception] | None = None,
        json_responses: list[dict[str, Any] | Exception] | None = None,
    ) -> None:
        self.provider_name = "mock"
        self.model_name = "mock-1"
        self.rewrite_responses = list(rewrite_responses or [])
        self.json_responses = list(json_responses or [])
        self.rewrite_prompts: list[str] = []
        self.json_prompts: list[str] = []

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        self.rewrite_prompts.append(user_prompt)
        if not self.rewrite_responses:
            return "compulsory deductible 2200cc car"
        item = self.rewrite_responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self.json_prompts.append(user_prompt)
        if not self.json_responses:
            raise LLMError("No mock JSON response queued.")
        item = self.json_responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def sample_chunks() -> list[PolicyChunk]:
    return [
        PolicyChunk(
            chunk_id="ess-p1-c0",
            policy_name="Drive-Safe Essential",
            source_file="essential.pdf",
            page_number=1,
            section="1. Deductibles",
            text=(
                "Compulsory Deductible: For private cars up to 1500cc, the compulsory deductible is Rs. 1,000. "
                "For private cars above 1500cc up to 2000cc, the compulsory deductible is Rs. 2,000. "
                "For private cars exceeding 2000cc, the compulsory deductible is Rs. 3,000."
            ),
        ),
        PolicyChunk(
            chunk_id="ess-p2-c1",
            policy_name="Drive-Safe Essential",
            source_file="essential.pdf",
            page_number=2,
            section="2. Add-ons",
            text="Zero Depreciation cover is NOT available as an add-on under the Drive-Safe Essential plan.",
        ),
        PolicyChunk(
            chunk_id="comp-p1-c0",
            policy_name="Drive-Safe Comprehensive",
            source_file="comprehensive.pdf",
            page_number=1,
            section="1. Voluntary Deductible",
            text=(
                "Customers may opt for a Voluntary Deductible of Rs. 2,500 or Rs. 5,000 to reduce their "
                "annual own-damage premium. Voluntary deductible applies in addition to the compulsory deductible."
            ),
        ),
        PolicyChunk(
            chunk_id="comp-p2-c1",
            policy_name="Drive-Safe Comprehensive",
            source_file="comprehensive.pdf",
            page_number=2,
            section="2. Exclusions",
            text=(
                "Personal belongings such as laptops, mobile phones, and luggage left inside the vehicle "
                "are strictly excluded from coverage, even in the event of break-in or theft."
            ),
        ),
        PolicyChunk(
            chunk_id="comp-p3-c2",
            policy_name="Drive-Safe Comprehensive",
            source_file="comprehensive.pdf",
            page_number=3,
            section="3. Optional Add-ons",
            text="Zero Depreciation add-on cover is available exclusively with the Drive-Safe Comprehensive plan.",
        ),
    ]


def test_pdf_discovery_and_loading(tmp_path: Path) -> None:
    # Ensure the assignment PDF itself is ignored when scanning a fallback root.
    _create_temp_pdf(tmp_path / "AI Engineer- Technical Assignment.pdf", ["Assignment text"])
    _create_temp_pdf(
        tmp_path / "Drive-Safe_Essential.pdf",
        ["1. Deductibles\n\nCompulsory deductible applies based on engine capacity."],
    )
    _create_temp_pdf(
        tmp_path / "Drive-Safe_Comprehensive.pdf",
        ["1. Exclusions\n\nPersonal belongings including laptops are excluded."],
    )

    pdfs = discover_policy_pdfs(tmp_path / "policies", fallback_root=tmp_path)
    assert [p.name for p in pdfs] == ["Drive-Safe_Comprehensive.pdf", "Drive-Safe_Essential.pdf"]

    sources, chunks = load_policies_from_directory(tmp_path / "policies", fallback_root=tmp_path)
    assert set(sources.keys()) == {"Drive-Safe Essential", "Drive-Safe Comprehensive"}
    assert len(chunks) == 2
    assert any("Compulsory deductible" in c.text for c in chunks)
    assert infer_policy_name("policy_a.pdf", "Welcome to Drive-Safe Essential Plan") == "Drive-Safe Essential"


def test_tokenizer_aligns_units() -> None:
    tokens_joined = tokenize("1600cc engine")
    tokens_spaced = tokenize("1600 cc engine")
    assert "1600cc" in tokens_joined
    assert "1600cc" in tokens_spaced
    assert tokenize("my laptop") == tokenize("laptops")


def test_hybrid_retriever_policy_awareness(sample_chunks: list[PolicyChunk]) -> None:
    retriever = HybridPolicyRetriever(sample_chunks)

    # Laptop exclusion should retrieve the Comprehensive exclusions chunk first.
    res_laptop = retriever.retrieve("Does the Comprehensive plan cover my laptop?", top_k=4)
    assert res_laptop[0].chunk.chunk_id == "comp-p2-c1"
    # Even when Comprehensive is named, a comparison chunk from Essential is kept for top_k >= 4.
    assert any(r.chunk.policy_name == "Drive-Safe Essential" for r in res_laptop)

    # Asking about Zero Dep on Essential should return BOTH Essential (not available) and Comprehensive (exclusive).
    res_zd = retriever.retrieve("Can I add Zero Depreciation to the Essential plan instead?", top_k=4)
    chunk_ids = {r.chunk.chunk_id for r in res_zd}
    assert "ess-p2-c1" in chunk_ids
    assert "comp-p3-c2" in chunk_ids


def test_grounding_verbatim_and_hallucination_rejection(sample_chunks: list[PolicyChunk]) -> None:
    retrieved = [
        RetrievalResult(chunk=sample_chunks[0], score=0.03, rank=1),
        RetrievalResult(chunk=sample_chunks[2], score=0.02, rank=2),
    ]

    # Single verbatim quote passes.
    ok, chunk, _ = verify_quote_against_chunks(
        "For private cars exceeding 2000cc, the compulsory deductible is Rs. 3,000.",
        retrieved,
    )
    assert ok is True
    assert chunk is not None and chunk.page_number == 1

    # Multi-clause quote joined with ' ... ' passes when both segments are verbatim.
    multi_quote = (
        "For private cars exceeding 2000cc, the compulsory deductible is Rs. 3,000. ... "
        "Voluntary deductible applies in addition to the compulsory deductible."
    )
    ok_multi, _, _ = verify_quote_against_chunks(multi_quote, retrieved)
    assert ok_multi is True

    # Fabricated quote must be rejected and downgraded to is_supported=False.
    hallucinated = RawLLMAnswer(
        reply="Your compulsory deductible is Rs. 1,500.",
        source_quote="For private cars exceeding 2000cc, the deductible is Rs. 1,500.",
        is_supported=True,
        policy_name="Drive-Safe Essential",
    )
    checked = enforce_grounding(hallucinated, retrieved)
    assert checked.is_supported is False
    assert checked.quote_verified is False
    assert checked.source_quote == ""

    # Empty quote when is_supported=True must also be rejected.
    empty_quote = RawLLMAnswer(
        reply="Yes, it is covered.",
        source_quote="",
        is_supported=True,
    )
    checked_empty = enforce_grounding(empty_quote, retrieved)
    assert checked_empty.is_supported is False
    assert checked_empty.quote_verified is False


def test_extract_json_object_handles_fences() -> None:
    raw = 'Here is the result:\n```json\n{"reply": "Hi", "source_quote": "", "is_supported": false}\n```'
    parsed = extract_json_object(raw)
    assert parsed["reply"] == "Hi"
    assert parsed["is_supported"] is False


def test_multiturn_chatbot_memory_and_assignment_schema(sample_chunks: list[PolicyChunk]) -> None:
    mock_llm = MockLLMClient(
        rewrite_responses=[
            "What will my compulsory deductible be for a 2200cc car?",
        ],
        json_responses=[
            {
                "reply": "For a 1600cc car, your compulsory deductible is Rs. 2,000.",
                "source_quote": "For private cars above 1500cc up to 2000cc, the compulsory deductible is Rs. 2,000.",
                "is_supported": True,
                "policy_name": "Drive-Safe Essential",
                "page_number": 1,
                "section": "1. Deductibles",
            },
            # Simulate a transient invalid payload first to verify retry logic.
            LLMError("Temporary parse error"),
            {
                "reply": "For a 2200cc car, your compulsory deductible is Rs. 3,000.",
                "source_quote": "For private cars exceeding 2000cc, the compulsory deductible is Rs. 3,000.",
                "is_supported": True,
                "policy_name": "Drive-Safe Essential",
                "page_number": 1,
                "section": "1. Deductibles",
            },
            {
                "reply": "This information is not available in the provided Drive-Safe policy documents.",
                "source_quote": "",
                "is_supported": False,
                "policy_name": "",
                "page_number": None,
                "section": "",
            },
        ],
    )

    bot = PolicyChatbot(chunks=sample_chunks, llm_client=mock_llm, settings=Settings(top_k=4))

    ans1 = bot.ask("Hi, I have a 1600cc car. What will my compulsory deductible be?")
    assert ans1.is_supported is True
    assert ans1.quote_verified is True
    assert list(ans1.to_assignment_dict().keys()) == ["reply", "source_quote", "is_supported"]

    ans2 = bot.ask("And what if it were a 2200cc car?")
    assert ans2.is_supported is True
    assert ans2.rewritten_query == "What will my compulsory deductible be for a 2200cc car?"
    assert len(mock_llm.rewrite_prompts) == 1
    assert "1600cc" in mock_llm.rewrite_prompts[0]

    ans3 = bot.ask("What is the claim helpline phone number for roadside emergencies outside India?")
    assert ans3.is_supported is False
    assert ans3.to_assignment_dict() == {
        "reply": "This information is not available in the provided Drive-Safe policy documents.",
        "source_quote": "",
        "is_supported": False,
    }


def test_chatbot_graceful_when_empty_or_unconfigured(sample_chunks: list[PolicyChunk]) -> None:
    bot_empty = PolicyChatbot(chunks=[], llm_client=None, settings=Settings())
    ans_empty = bot_empty.ask("What is my deductible?")
    assert ans_empty.is_supported is False
    assert "policies/" in ans_empty.reply

    bot_no_llm = PolicyChatbot(chunks=sample_chunks, llm_client=None, settings=Settings())
    ans_no_llm = bot_no_llm.ask("What is my deductible?")
    assert ans_no_llm.is_supported is False
    assert ".env" in ans_no_llm.reply
