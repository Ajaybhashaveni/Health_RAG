"""Unit tests for ChromaDB vector store and idempotent retrieval in store.py."""

from __future__ import annotations

import uuid

import chromadb
import pytest

from ingest import DocumentChunk, split_text_into_chunks
from store import PolicyVectorStore

VOCAB = ("telehealth", "prior", "authorization", "denial", "appeal", "psychotherapy", "billing")


def deterministic_embed(texts: list[str]) -> list[list[float]]:
    """Lightweight keyword-frequency unit-norm embedding for fast deterministic tests."""
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        counts = [float(lower.count(term)) for term in VOCAB]
        norm = sum(v * v for v in counts) ** 0.5
        if norm == 0.0:
            vectors.append([1.0] + [0.0] * (len(VOCAB) - 1))
        else:
            vectors.append([v / norm for v in counts])
    return vectors


def make_test_store(enable_reranker: bool = False, rerank_fn=None) -> PolicyVectorStore:
    """Create an isolated in-memory ChromaDB PolicyVectorStore for unit tests."""
    return PolicyVectorStore(
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
        client=chromadb.EphemeralClient(),
        embed_fn=deterministic_embed,
        enable_reranker=enable_reranker,
        rerank_fn=rerank_fn,
    )


def sample_chunks() -> list[DocumentChunk]:
    """Build small sample DocumentChunk objects across two documents."""
    c1 = split_text_into_chunks(
        "Medicare Advantage prior authorization denial rates and appeal overturn rates.",
        source="prior-auth.pdf",
        page=4,
    )
    c2 = split_text_into_chunks(
        "Telehealth billing requirements for originating sites and audio-video communication.",
        source="telehealth.pdf",
        page=9,
    )
    c3 = split_text_into_chunks(
        "Outpatient psychotherapy billing documentation requirements.",
        source="psychotherapy.pdf",
        page=2,
    )
    return [*c1, *c2, *c3]


def test_upsert_and_query_returns_top_k_with_metadata() -> None:
    """Querying returns the most relevant chunk first with source and page metadata."""
    store = make_test_store()
    chunks = sample_chunks()
    stats = store.upsert_chunks(chunks)

    assert stats["added_or_updated"] == 3
    assert stats["total"] == 3

    results = store.query("prior authorization denial appeal", top_k=2)
    assert len(results) == 2
    assert results[0].source == "prior-auth.pdf"
    assert results[0].page == 4
    assert 0.0 <= results[0].score <= 1.0


def test_upsert_is_idempotent() -> None:
    """Re-ingesting identical chunks skips all re-embeddings and creates zero duplicates."""
    store = make_test_store()
    chunks = sample_chunks()

    first = store.upsert_chunks(chunks)
    second = store.upsert_chunks(chunks)

    assert first["added_or_updated"] == 3
    assert second["added_or_updated"] == 0
    assert second["skipped"] == 3
    assert second["pruned"] == 0
    assert store.count() == 3


def test_upsert_updates_changed_chunk_and_prunes_stale() -> None:
    """Changed chunk content is updated and removed chunks are pruned."""
    store = make_test_store()
    chunks = sample_chunks()
    store.upsert_chunks(chunks)

    updated_c1 = split_text_into_chunks(
        "Updated Medicare Advantage prior authorization denial policy details.",
        source="prior-auth.pdf",
        page=4,
    )[0]
    stats = store.upsert_chunks([updated_c1, chunks[1]])

    assert stats["added_or_updated"] == 1
    assert stats["skipped"] == 1
    assert stats["pruned"] == 1
    assert store.count() == 2


def test_query_validation_and_empty_store() -> None:
    """Empty store returns [] and invalid query inputs raise ValueError."""
    store = make_test_store()
    assert store.query("any question", top_k=5) == []

    with pytest.raises(ValueError):
        store.query("   ", top_k=5)

    with pytest.raises(ValueError):
        store.query("valid question", top_k=0)


def test_hybrid_bm25_rrf_reranker_and_list_documents() -> None:
    """Hybrid search, reranker fallback, min_score threshold, and list_documents all work."""
    def failing_reranker(_q: str, _passages: list[str]) -> list[float]:
        raise RuntimeError("reranker unavailable")

    store = make_test_store(enable_reranker=True, rerank_fn=failing_reranker)
    store.upsert_chunks(sample_chunks())

    docs = store.list_documents()
    assert len(docs) == 3
    assert [d["source"] for d in docs] == ["prior-auth.pdf", "psychotherapy.pdf", "telehealth.pdf"]

    # Should fall back cleanly to RRF ranking when reranker raises
    results = store.query("telehealth originating sites", top_k=2, mode="hybrid")
    assert len(results) == 2
    assert any(r.source == "telehealth.pdf" for r in results)

    # Dense-only mode and min_score filtering
    dense_results = store.query("prior authorization denial", top_k=2, mode="dense")
    assert len(dense_results) == 2
    assert store.query("prior authorization denial", top_k=2, min_score=2.0) == []

    # Working reranker reorders candidates
    def reverse_reranker(_q: str, passages: list[str]) -> list[float]:
        return [float(i) for i in range(len(passages))]

    store_rr = make_test_store(enable_reranker=True, rerank_fn=reverse_reranker)
    store_rr.upsert_chunks(sample_chunks())
    rr_results = store_rr.query("prior authorization", top_k=3, mode="hybrid")
    assert len(rr_results) == 3
