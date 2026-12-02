"""Local ChromaDB vector store backed by sentence-transformers embeddings."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import chromadb
from chromadb.api import ClientAPI
from sentence_transformers import SentenceTransformer

from ingest import DocumentChunk

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "healthcare_policies"
DEFAULT_PERSIST_DIR = Path("data/chroma")
UPSERT_BATCH_SIZE = 128


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk along with its similarity score and provenance."""

    chunk_id: str
    text: str
    source: str
    page: int
    score: float


EmbedFn = Callable[[list[str]], list[list[float]]]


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


class PolicyVectorStore:
    """Idempotent persistent ChromaDB store for healthcare policy chunks."""

    def __init__(
        self,
        persist_dir: Path | str = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        client: ClientAPI | None = None,
        embed_fn: EmbedFn | None = None,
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
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of chunks currently persisted in the collection."""
        return int(self._collection.count())

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        prune_stale: bool = True,
    ) -> dict[str, int]:
        """Idempotently insert or update chunks in ChromaDB.

        Chunks whose chunk_id and content_hash already match what is stored are skipped
        without recomputing embeddings. Optionally prunes chunks no longer present in
        the current ingestion set.
        """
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

        return {
            "added_or_updated": len(to_upsert),
            "skipped": skipped,
            "pruned": pruned,
            "total": self.count(),
        }

    def query(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve the top-k most semantically similar chunks for a question."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        query_embedding = self._embed_fn([cleaned])[0]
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
        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            meta_dict = meta or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    text=str(doc),
                    source=str(meta_dict.get("source", "unknown")),
                    page=int(meta_dict.get("page", 1)),
                    score=round(1.0 - float(dist), 4),
                )
            )
        return results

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
            for cid, meta in zip(ids, metas):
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
