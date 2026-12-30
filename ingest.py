"""Document loading and overlapping token-based chunking for healthcare policy docs."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypdf
import tiktoken
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_ENCODING = "cl100k_base"


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk extracted from a source document with provenance metadata."""

    chunk_id: str
    text: str
    source: str
    page: int
    chunk_index: int
    token_count: int
    content_hash: str

    def to_metadata(self) -> dict[str, str | int]:
        """Serialize chunk metadata for vector store persistence."""
        return {
            "source": self.source,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "content_hash": self.content_hash,
        }


def normalize_text(text: str) -> str:
    """Normalize whitespace in extracted document text without collapsing paragraphs."""
    cleaned = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_text_into_chunks(
    text: str,
    source: str,
    page: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[DocumentChunk]:
    """Split a single page's text into overlapping token windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
    if page < 1:
        raise ValueError("page must be >= 1")

    normalized = normalize_text(text)
    if not normalized:
        return []

    encoding = tiktoken.get_encoding(encoding_name)
    tokens = encoding.encode(normalized)
    if not tokens:
        return []

    stride = chunk_size - chunk_overlap
    chunks: list[DocumentChunk] = []

    for chunk_index, start in enumerate(range(0, len(tokens), stride)):
        window = tokens[start : start + chunk_size]
        chunk_text = encoding.decode(window).strip()
        if not chunk_text:
            continue
        chunk_id = f"{source}::p{page}::c{chunk_index}"
        content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                text=chunk_text,
                source=source,
                page=page,
                chunk_index=chunk_index,
                token_count=len(window),
                content_hash=content_hash,
            )
        )
        if start + chunk_size >= len(tokens):
            break

    return chunks


def extract_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extract 1-indexed (page_number, text) pairs from a supported file."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")

    if suffix == ".pdf":
        reader = pypdf.PdfReader(str(file_path))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = normalize_text(page.extract_text() or "")
            if text:
                pages.append((idx, text))
        return pages

    text = normalize_text(file_path.read_text(encoding="utf-8"))
    return [(1, text)] if text else []


def load_and_chunk_directory(
    raw_dir: Path | str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[DocumentChunk]:
    """Load all supported documents in raw_dir and split them into overlapping chunks."""
    directory = Path(raw_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {directory}")

    files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    all_chunks: list[DocumentChunk] = []

    for file_path in files:
        pages = extract_pages(file_path)
        file_chunks = 0
        for page_num, page_text in pages:
            page_chunks = split_text_into_chunks(
                text=page_text,
                source=file_path.name,
                page=page_num,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                encoding_name=encoding_name,
            )
            all_chunks.extend(page_chunks)
            file_chunks += len(page_chunks)
        logger.info("Loaded %s: %d pages -> %d chunks", file_path.name, len(pages), file_chunks)

    return all_chunks


def summarize_chunks(chunks: Sequence[DocumentChunk]) -> dict[str, int]:
    """Compute basic ingestion statistics for logging and CLI output."""
    sources = {chunk.source for chunk in chunks}
    pages = {(chunk.source, chunk.page) for chunk in chunks}
    return {
        "files": len(sources),
        "pages": len(pages),
        "chunks": len(chunks),
    }


def ensure_store_populated(
    store: Any,
    raw_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
) -> dict[str, int] | None:
    """Populate the vector store automatically if it is currently empty."""
    if store.count() > 0:
        return None

    from download_corpus import DEFAULT_MANIFEST_PATH, ensure_corpus

    target_raw = Path(raw_dir or os.getenv("RAW_DATA_DIR", "data/raw"))
    target_manifest = Path(manifest_path or os.getenv("MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)))

    existing_pdfs = list(target_raw.glob("*.pdf")) if target_raw.exists() else []
    if len(existing_pdfs) < 7:
        logger.info("Corpus incomplete (%d PDFs found); downloading official HHS-OIG PDFs...", len(existing_pdfs))
        ensure_corpus(raw_dir=target_raw, manifest_path=target_manifest)

    chunks = load_and_chunk_directory(target_raw)
    stats = store.upsert_chunks(chunks)
    logger.info("Auto-populated store with %d chunks", stats["total"])
    return stats


def main() -> None:
    """CLI entrypoint to ingest raw documents and build the local ChromaDB store."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv()

    raw_dir = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
    persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma"))
    collection_name = os.getenv("CHROMA_COLLECTION", "healthcare_policies")
    embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    chunks = load_and_chunk_directory(raw_dir)
    summary = summarize_chunks(chunks)

    from store import PolicyVectorStore

    store = PolicyVectorStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_model=embedding_model,
    )
    stats = store.upsert_chunks(chunks)
    print(
        f"Ingested {summary['files']} files ({summary['pages']} non-empty pages, "
        f"{summary['chunks']} chunks). Store stats: added_or_updated={stats['added_or_updated']}, "
        f"skipped={stats['skipped']}, pruned={stats['pruned']}, total_in_store={stats['total']}"
    )


if __name__ == "__main__":
    main()
