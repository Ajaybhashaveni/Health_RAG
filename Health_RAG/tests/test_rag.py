"""Unit tests for prompt building, citation extraction, and mocked Claude answering in rag.py."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rag import (
    REFUSAL_PHRASE,
    answer_question,
    build_prompt,
    extract_citations,
    is_refusal,
)
from store import RetrievedChunk


def _mock_claude_client(reply_text: str) -> MagicMock:
    """Build a mock Anthropic client whose messages.create returns reply_text."""
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=reply_text)]
    )
    return client


def _sample_retrieved() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="doc1.pdf::p5::c0",
            text="Providers must file a redetermination request within 120 days.",
            source="doc1.pdf",
            page=5,
            score=0.91,
        ),
        RetrievedChunk(
            chunk_id="doc2.pdf::p2::c1",
            text="Telehealth services require an interactive telecommunications system.",
            source="doc2.pdf",
            page=2,
            score=0.84,
        ),
    ]


def test_build_prompt_includes_context_citation_format_and_refusal_rule() -> None:
    """Prompt instructs strict grounding, [file, page] citations, and refusal fallback."""
    system_prompt, user_prompt = build_prompt(
        question="What is the filing deadline for redetermination?",
        chunks=_sample_retrieved(),
    )

    assert "ONLY" in system_prompt
    assert "[file, page]" in system_prompt
    assert REFUSAL_PHRASE in system_prompt
    assert "[doc1.pdf, 5]" in user_prompt
    assert "120 days" in user_prompt
    assert "What is the filing deadline for redetermination?" in user_prompt


def test_build_prompt_rejects_blank_question() -> None:
    """Blank question raises ValueError."""
    with pytest.raises(ValueError):
        build_prompt("   ", _sample_retrieved())


def test_extract_citations_parses_formats_and_deduplicates() -> None:
    """Citation extractor handles [file, page] variants and preserves unique order."""
    answer = (
        "You must file within 120 days [doc1.pdf, 5]. "
        "See also [doc2.pdf, page 2] and repeat [doc1.pdf, p. 5]."
    )
    assert extract_citations(answer) == [("doc1.pdf", 5), ("doc2.pdf", 2)]


def test_answer_question_mocks_claude_and_extracts_sources() -> None:
    """answer_question passes top-k retrieved context to Claude and returns cited sources."""
    fake_store = MagicMock()
    fake_store.query.return_value = _sample_retrieved()
    fake_client = _mock_claude_client(
        "A redetermination request must be filed within 120 days [doc1.pdf, 5]."
    )

    result = answer_question(
        question="When must a redetermination request be filed?",
        store=fake_store,
        top_k=5,
        client=fake_client,
        model="claude-test-model",
    )

    fake_store.query.assert_called_once_with(
        question="When must a redetermination request be filed?",
        top_k=5,
    )
    fake_client.messages.create.assert_called_once()
    call_kwargs = fake_client.messages.create.call_args.kwargs
    assert call_kwargs["model"] == "claude-test-model"
    assert call_kwargs["temperature"] == 0.0
    assert len(result.sources) == 1
    assert result.sources[0].source == "doc1.pdf"
    assert result.sources[0].page == 5
    assert result.sources[0].score == 0.91


def test_answer_question_refusal_returns_empty_sources() -> None:
    """Refusal response clears sources and is detected by is_refusal."""
    fake_store = MagicMock()
    fake_store.query.return_value = _sample_retrieved()
    fake_client = _mock_claude_client(REFUSAL_PHRASE)

    result = answer_question(
        question="What is the 2026 Medicaid dental reimbursement rate in Texas?",
        store=fake_store,
        client=fake_client,
    )

    assert is_refusal(result.answer) is True
    assert result.sources == []


def test_answer_question_empty_retrieval_skips_llm() -> None:
    """If no chunks are retrieved, return refusal immediately without calling Claude."""
    fake_store = MagicMock()
    fake_store.query.return_value = []
    fake_client = _mock_claude_client("Should not be called")

    result = answer_question("Any policy?", store=fake_store, client=fake_client)

    assert result.answer == REFUSAL_PHRASE
    assert result.sources == []
    fake_client.messages.create.assert_not_called()
