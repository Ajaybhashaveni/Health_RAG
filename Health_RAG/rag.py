"""Retrieval-augmented generation pipeline using ChromaDB and the Claude API."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Sequence

from anthropic import Anthropic
from dotenv import load_dotenv

from store import PolicyVectorStore, RetrievedChunk

REFUSAL_PHRASE = "I don't know based on the provided documents"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = f"""You are a healthcare reimbursement policy assistant answering questions strictly from official public Medicare/CMS/HHS policy excerpts.

Rules you MUST follow:
1. Answer ONLY using facts explicitly stated in the provided Context excerpts. Do NOT use outside knowledge, extrapolate, or guess.
2. Cite every factual claim inline using the exact format [file, page], for example [oig-ma-prior-auth-denials-2022.pdf, 12].
3. If the provided Context does not contain enough information to answer the question reliably, respond with ONLY this exact sentence:
{REFUSAL_PHRASE}
4. Never fabricate policy rules, CPT/HCPCS codes, dollar thresholds, timelines, or citations."""

_CITATION_PATTERN = re.compile(
    r"\[([^\[\],]+?\.(?:pdf|txt|md))\s*,\s*(?:page\s*|p\.?\s*)?(\d+)\]",
    re.IGNORECASE,
)


class MissingApiKeyError(RuntimeError):
    """Raised when ANTHROPIC_API_KEY is missing from the environment."""


@dataclass(frozen=True)
class SourceCitation:
    """A source document and page referenced in a RAG response."""

    source: str
    page: int
    score: float | None = None

    def to_dict(self) -> dict[str, str | int | float | None]:
        """Serialize source citation for API responses."""
        return {"source": self.source, "page": self.page, "score": self.score}


@dataclass(frozen=True)
class RagResult:
    """Structured output returned by the RAG pipeline."""

    answer: str
    sources: list[SourceCitation]
    retrieved_chunks: list[RetrievedChunk]


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit [file, page] headers for prompting."""
    if not chunks:
        return "(No relevant context excerpts retrieved.)"

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"Excerpt {idx} — Source: [{chunk.source}, {chunk.page}] (similarity={chunk.score:.4f})"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> tuple[str, str]:
    """Build the (system_prompt, user_prompt) pair for Claude."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("question must not be empty")

    context_block = format_context(chunks)
    user_prompt = (
        f"Context:\n{context_block}\n\n"
        f"Question: {cleaned_question}\n\n"
        f"Answer (cite sources as [file, page], or reply \"{REFUSAL_PHRASE}\" if context is insufficient):"
    )
    return SYSTEM_PROMPT, user_prompt


def extract_citations(answer: str) -> list[tuple[str, int]]:
    """Parse unique (source, page) pairs cited in [file, page] format."""
    seen: set[tuple[str, int]] = set()
    citations: list[tuple[str, int]] = []
    for match in _CITATION_PATTERN.finditer(answer):
        source = match.group(1).strip()
        page = int(match.group(2))
        key = (source, page)
        if key not in seen:
            seen.add(key)
            citations.append(key)
    return citations


def is_refusal(answer: str) -> bool:
    """Return True if the model declined to answer due to insufficient context."""
    return REFUSAL_PHRASE.lower() in answer.strip().lower()


def _extract_text_from_message(message: Any) -> str:
    """Extract concatenated text blocks from an Anthropic Messages API response."""
    parts: list[str] = []
    for block in getattr(message, "content", []):
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(parts).strip()


def _build_sources(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> list[SourceCitation]:
    """Select grounded source citations for the response."""
    if is_refusal(answer):
        return []

    score_lookup = {(c.source, c.page): c.score for c in retrieved_chunks}
    parsed = extract_citations(answer)
    if parsed:
        return [
            SourceCitation(source=src, page=pg, score=score_lookup.get((src, pg)))
            for src, pg in parsed
        ]

    seen: set[tuple[str, int]] = set()
    fallback: list[SourceCitation] = []
    for chunk in retrieved_chunks:
        key = (chunk.source, chunk.page)
        if key not in seen:
            seen.add(key)
            fallback.append(SourceCitation(source=chunk.source, page=chunk.page, score=chunk.score))
    return fallback


def create_anthropic_client() -> Anthropic:
    """Create an Anthropic client using ANTHROPIC_API_KEY from the environment."""
    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key or api_key == "your_anthropic_api_key_here":
        raise MissingApiKeyError(
            "ANTHROPIC_API_KEY is not set. Add a valid key to .env or your environment."
        )
    return Anthropic(api_key=api_key)


def answer_question(
    question: str,
    store: PolicyVectorStore,
    top_k: int = 5,
    client: Any | None = None,
    model: str | None = None,
    max_tokens: int = 700,
) -> RagResult:
    """Retrieve top-k chunks and generate a grounded answer via the Claude API."""
    retrieved = store.query(question=question, top_k=top_k)
    if not retrieved:
        return RagResult(answer=REFUSAL_PHRASE, sources=[], retrieved_chunks=[])

    system_prompt, user_prompt = build_prompt(question=question, chunks=retrieved)
    anthropic_client = client if client is not None else create_anthropic_client()
    chosen_model = model or os.getenv("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL)

    response = anthropic_client.messages.create(
        model=chosen_model,
        max_tokens=max_tokens,
        temperature=0.0,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    answer = _extract_text_from_message(response) or REFUSAL_PHRASE
    sources = _build_sources(answer=answer, retrieved_chunks=retrieved)
    return RagResult(answer=answer, sources=sources, retrieved_chunks=retrieved)
