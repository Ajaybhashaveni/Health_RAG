"""Unit tests for document loading and token-based chunking in ingest.py."""

from __future__ import annotations

from pathlib import Path

import pytest
import tiktoken

from ingest import (
    load_and_chunk_directory,
    split_text_into_chunks,
    summarize_chunks,
)


def test_split_text_into_chunks_token_count_and_overlap() -> None:
    """Chunks respect token size and preserve exact token overlap between windows."""
    encoding = tiktoken.get_encoding("cl100k_base")
    words = [f"policyterm{i}" for i in range(600)]
    text = " ".join(words)

    chunks = split_text_into_chunks(
        text=text,
        source="cms-guide.pdf",
        page=3,
        chunk_size=500,
        chunk_overlap=50,
    )

    assert len(chunks) >= 2
    assert chunks[0].token_count == 500
    assert chunks[0].source == "cms-guide.pdf"
    assert chunks[0].page == 3
    assert chunks[0].chunk_id == "cms-guide.pdf::p3::c0"
    assert chunks[1].chunk_id == "cms-guide.pdf::p3::c1"

    overlap_text = encoding.decode(encoding.encode(chunks[0].text)[-50:]).strip()
    assert chunks[0].text.endswith(overlap_text)
    assert chunks[1].text.startswith(overlap_text)
    assert len(encoding.encode(overlap_text)) >= 49


def test_split_text_empty_and_whitespace_returns_empty() -> None:
    """Blank or whitespace-only text yields no chunks."""
    assert split_text_into_chunks("", source="empty.pdf", page=1) == []
    assert split_text_into_chunks("   \n\t  ", source="blank.txt", page=1) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "page"),
    [
        (0, 0, 1),
        (-10, 0, 1),
        (100, -1, 1),
        (100, 100, 1),
        (100, 150, 1),
        (100, 10, 0),
    ],
)
def test_split_text_invalid_params(chunk_size: int, chunk_overlap: int, page: int) -> None:
    """Invalid chunking parameters raise ValueError."""
    with pytest.raises(ValueError):
        split_text_into_chunks(
            text="Medicare billing policy text.",
            source="policy.pdf",
            page=page,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_load_and_chunk_directory_txt_and_md_and_metadata(tmp_path: Path) -> None:
    """Supported text and markdown files are loaded with filename and page=1 metadata."""
    (tmp_path / "appeals.txt").write_text("Redetermination must be filed within 120 days.", encoding="utf-8")
    (tmp_path / "telehealth.md").write_text("# Telehealth\nPOS 10 is patient home.", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    chunks = load_and_chunk_directory(tmp_path, chunk_size=50, chunk_overlap=10)
    summary = summarize_chunks(chunks)

    assert summary == {"files": 2, "pages": 2, "chunks": 2}
    sources = {c.source for c in chunks}
    assert sources == {"appeals.txt", "telehealth.md"}
    assert all(c.page == 1 for c in chunks)


def test_load_and_chunk_directory_missing_dir(tmp_path: Path) -> None:
    """Missing input directory raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_and_chunk_directory(tmp_path / "does_not_exist")
