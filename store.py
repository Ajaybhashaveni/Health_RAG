"""Local ChromaDB vector store with Hybrid (Dense + BM25 + RRF) retrieval and optional reranking."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from ingest import DocumentChunk

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_COLLECTION_NAME = "healthcare_policies"
DEFAULT_PERSIST_DIR = Path("data/chroma")
UPSERT_BATCH_SIZE = 128
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk along with its relevance score and provenance."""

    chunk_id: str
    text: str
    source: str
    page: int
    score: float


EmbedFn = Callable[[list[str]], list[list[float]]]
RerankFn = Callable[[str, list[str]], list[float]]


def _tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return _TOKEN_RE.findall(text.lower())


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around SentenceTransformer for query and document embedding."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]


class CrossEncoderReranker:
    """Lazy-loading CrossEncoder reranker for (query, passage) scoring."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            logger.info("Loading reranker model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def __call__(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._get_model()
        pairs = [(query, p) for p in passages]
        scores = model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]


class PolicyVectorStore:
    """Idempotent persistent ChromaDB store with Hybrid (Dense + BM25 + RRF) retrieval."""

    def __init__(
        self,
        persist_dir: Path | str = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        client: ClientAPI | None = None,
        embed_fn: EmbedFn | None = None,
        rerank_fn: RerankFn | None = None,
        enable_reranker: bool | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.embedding_model = embedding_model

        if client is None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        else:
            self._client = client

        self._embed_fn: EmbedFn = embed_fn or SentenceTransformerEmbedder(embedding_model)
        if enable_reranker is None:
            enable_reranker = os.getenv("ENABLE_RERANKER", "true").strip().lower() in {
                "1",
                "true",
                "yes",
            }
        self._enable_reranker = enable_reranker
        self._rerank_fn: RerankFn | None = (
            rerank_fn
            if rerank_fn is not None
            else (CrossEncoderReranker() if self._enable_reranker else None)
        )

        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25_index: BM25Okapi | None = None
        self._bm25_chunks: list[RetrievedChunk] = []

    def count(self) -> int:
        """Return total number of chunks currently persisted in the collection."""
        return int(self._collection.count())

    def list_documents(self) -> list[dict[str, Any]]:
        """Return sorted summary of indexed documents and their chunk counts."""
        total = self.count()
        if total == 0:
            return []
        per_source: dict[str, dict[str, Any]] = {}
        offset = 0
        while offset < total:
            batch = self._collection.get(limit=500, offset=offset, include=["metadatas"])
            ids = batch.get("ids") or []
            metas = batch.get("metadatas") or []
            if not ids:
                break
            for meta in metas:
                meta_dict = meta or {}
                src = str(meta_dict.get("source", "unknown"))
                page = int(meta_dict.get("page", 1))
                entry = per_source.setdefault(src, {"source": src, "chunks": 0, "pages": set()})
                entry["chunks"] += 1
                entry["pages"].add(page)
            offset += len(ids)

        return [
            {"source": src, "chunks": info["chunks"], "pages": len(info["pages"])}
            for src, info in sorted(per_source.items())
        ]

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        prune_stale: bool = True,
    ) -> dict[str, int]:
        """Idempotently insert or update chunks in ChromaDB."""
        incoming_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        existing_hashes = self._load_existing_hashes()

        to_upsert: list[DocumentChunk] = []
        skipped = 0
        for chunk in chunks:
            if existing_hashes.get(chunk.chunk_id) == chunk.content_hash:
                skipped += 1
            else:
                to_upsert.append(chunk)

        pruned = 0
        if prune_stale:
            stale_ids = [cid for cid in existing_hashes if cid not in incoming_by_id]
            for start in range(0, len(stale_ids), UPSERT_BATCH_SIZE):
                batch_ids = stale_ids[start : start + UPSERT_BATCH_SIZE]
                self._collection.delete(ids=batch_ids)
            pruned = len(stale_ids)

        for start in range(0, len(to_upsert), UPSERT_BATCH_SIZE):
            batch = to_upsert[start : start + UPSERT_BATCH_SIZE]
            embeddings = self._embed_fn([c.text for c in batch])
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.to_metadata() for c in batch],
                embeddings=embeddings,
            )

        if to_upsert or pruned:
            self._bm25_index = None
            self._bm25_chunks = []

        return {
            "added_or_updated": len(to_upsert),
            "skipped": skipped,
            "pruned": pruned,
            "total": self.count(),
        }

    def query(
        self,
        question: str,
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: int = 60,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using hybrid (Dense + BM25 + RRF + optional rerank) or dense search."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        total = self.count()
        if total == 0:
            return []

        candidate_k = min(max(top_k * 4, 20), total)
        dense_hits = self._dense_search(cleaned, n_results=candidate_k)

        if mode == "dense" or total <= 1:
            candidates = dense_hits
        else:
            bm25_hits = self._bm25_search(cleaned, n_results=candidate_k)
            candidates = self._reciprocal_rank_fusion(
                dense_hits=dense_hits,
                bm25_hits=bm25_hits,
                rrf_k=rrf_k,
                limit=candidate_k,
            )

        if self._rerank_fn is not None and len(candidates) > 1:
            candidates = self._rerank_candidates(cleaned, candidates)

        deduped = self._deduplicate_chunks(candidates)
        if min_score > 0.0:
            deduped = [c for c in deduped if c.score >= min_score]
        return deduped[:top_k]

    def _dense_search(self, question: str, n_results: int) -> list[RetrievedChunk]:
        query_embedding = self._embed_fn([question])[0]
        raw: Any = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, distances, strict=True):
            meta_dict = meta or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    text=str(doc),
                    source=str(meta_dict.get("source", "unknown")),
                    page=int(meta_dict.get("page", 1)),
                    score=round(max(0.0, 1.0 - float(dist)), 4),
                )
            )
        return results

    def _ensure_bm25_index(self) -> None:
        if self._bm25_index is not None:
            return
        total = self.count()
        if total == 0:
            return
        chunks: list[RetrievedChunk] = []
        tokenized: list[list[str]] = []
        offset = 0
        while offset < total:
            batch = self._collection.get(
                limit=500,
                offset=offset,
                include=["documents", "metadatas"],
            )
            ids = batch.get("ids") or []
            docs = batch.get("documents") or []
            metas = batch.get("metadatas") or []
            if not ids:
                break
            for cid, doc, meta in zip(ids, docs, metas, strict=True):
                meta_dict = meta or {}
                text = str(doc)
                chunks.append(
                    RetrievedChunk(
                        chunk_id=str(cid),
                        text=text,
                        source=str(meta_dict.get("source", "unknown")),
                        page=int(meta_dict.get("page", 1)),
                        score=0.0,
                    )
                )
                tokenized.append(_tokenize_for_bm25(text))
            offset += len(ids)

        if tokenized:
            self._bm25_chunks = chunks
            self._bm25_index = BM25Okapi(tokenized)

    def _bm25_search(self, question: str, n_results: int) -> list[RetrievedChunk]:
        self._ensure_bm25_index()
        if self._bm25_index is None or not self._bm25_chunks:
            return []
        tokens = _tokenize_for_bm25(question)
        if not tokens:
            return []
        scores = self._bm25_index.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[:n_results]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            raw_score = float(scores[idx])
            if raw_score <= 0.0:
                continue
            chunk = self._bm25_chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    page=chunk.page,
                    score=round(raw_score, 4),
                )
            )
        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        dense_hits: list[RetrievedChunk],
        bm25_hits: list[RetrievedChunk],
        rrf_k: int = 60,
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        """Combine dense and BM25 rankings using Reciprocal Rank Fusion."""
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for rank, chunk in enumerate(dense_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, chunk in enumerate(bm25_hits, start=1):
            if chunk.chunk_id not in chunk_map:
                chunk_map[chunk.chunk_id] = chunk
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

        max_possible = 2.0 / (rrf_k + 1)
        ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:limit]
        fused: list[RetrievedChunk] = []
        for cid, rrf_val in ordered:
            base = chunk_map[cid]
            normalized = round(min(1.0, rrf_val / max_possible), 4)
            fused.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    source=base.source,
                    page=base.page,
                    score=normalized,
                )
            )
        return fused

    def _rerank_candidates(
        self,
        question: str,
        candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Rerank candidates using CrossEncoder logits blended with RRF rank."""
        assert self._rerank_fn is not None
        try:
            logits = self._rerank_fn(question, [c.text for c in candidates])
        except Exception as exc:
            logger.warning("Reranker failed (%s); falling back to RRF ranking", exc)
            return candidates

        # Blend normalized cross-encoder score (sigmoid) with RRF score for stability
        import math

        reranked: list[RetrievedChunk] = []
        for chunk, logit in zip(candidates, logits, strict=True):
            ce_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(logit)))))
            blended = round(0.75 * ce_prob + 0.25 * chunk.score, 4)
            reranked.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    page=chunk.page,
                    score=blended,
                )
            )
        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked

    @staticmethod
    def _deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Remove duplicate chunk_ids or identical normalized text passages."""
        seen_ids: set[str] = set()
        seen_texts: set[str] = set()
        unique: list[RetrievedChunk] = []
        for chunk in chunks:
            norm = " ".join(chunk.text.split())[:200]
            if chunk.chunk_id in seen_ids or norm in seen_texts:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_texts.add(norm)
            unique.append(chunk)
        return unique

    def _load_existing_hashes(self) -> dict[str, str]:
        """Fetch existing chunk IDs and content hashes from the collection."""
        total = self.count()
        if total == 0:
            return {}
        existing: dict[str, str] = {}
        offset = 0
        batch_limit = 500
        while offset < total:
            batch = self._collection.get(
                limit=batch_limit,
                offset=offset,
                include=["metadatas"],
            )
            ids = batch.get("ids") or []
            metas = batch.get("metadatas") or []
            if not ids:
                break
            for cid, meta in zip(ids, metas, strict=True):
                content_hash = str((meta or {}).get("content_hash", ""))
                existing[str(cid)] = content_hash
            offset += len(ids)
        return existing


def get_default_store() -> PolicyVectorStore:
    """Construct a PolicyVectorStore configured from environment variables."""
    return PolicyVectorStore(
        persist_dir=Path(os.getenv("CHROMA_PERSIST_DIR", str(DEFAULT_PERSIST_DIR))),
        collection_name=os.getenv("CHROMA_COLLECTION", DEFAULT_COLLECTION_NAME),
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
