"""Unit tests for automated HHS-OIG corpus downloading and PDF validation."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pypdf
import pytest

from download_corpus import CORPUS_SPECS, ensure_corpus, validate_pdf_file


def _make_valid_pdf_bytes() -> bytes:
    """Create minimal valid PDF bytes (>1 KB) using pypdf."""
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    from io import BytesIO

    buf = BytesIO()
    writer.write(buf)
    data = buf.getvalue()
    # Pad comment so length exceeds 1024-byte sanity threshold while remaining valid PDF
    return data + b"\n%" + (b"0" * 1024)


def test_validate_pdf_file_valid_and_invalid(tmp_path: Path) -> None:
    """validate_pdf_file accepts valid PDFs and rejects missing or corrupt files."""
    missing = tmp_path / "missing.pdf"
    assert validate_pdf_file(missing) == (False, 0, "")

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"<html>403 Forbidden</html>" * 100)
    assert validate_pdf_file(corrupt) == (False, 0, "")

    good = tmp_path / "good.pdf"
    good.write_bytes(_make_valid_pdf_bytes())
    valid, pages, digest = validate_pdf_file(good)
    assert valid is True
    assert pages == 1
    assert len(digest) == 64


def test_ensure_corpus_downloads_with_retry_and_skips_cached(tmp_path: Path) -> None:
    """ensure_corpus retries transient HTTP 503 errors, writes manifest, and skips cached files."""
    valid_pdf = _make_valid_pdf_bytes()
    attempts: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        attempts[url] = attempts.get(url, 0) + 1
        if attempts[url] == 1 and url.endswith("OEI-09-18-00260.pdf"):
            return httpx.Response(503, content=b"Service Unavailable")
        return httpx.Response(200, content=valid_pdf)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    raw_dir = tmp_path / "raw"
    manifest_path = tmp_path / "manifest.json"

    first_records = ensure_corpus(raw_dir=raw_dir, manifest_path=manifest_path, client=client)
    assert len(first_records) == len(CORPUS_SPECS)
    assert all(r["status"] == "downloaded" for r in first_records)
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["document_count"] == len(CORPUS_SPECS)

    second_records = ensure_corpus(raw_dir=raw_dir, manifest_path=manifest_path, client=client)
    assert all(r["status"] == "verified_cached" for r in second_records)


def test_ensure_corpus_rejects_non_pdf_payload(tmp_path: Path) -> None:
    """ensure_corpus raises RuntimeError when upstream returns HTML instead of PDF."""
    def bad_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>Not a PDF</html>")

    client = httpx.Client(transport=httpx.MockTransport(bad_handler))
    with pytest.raises(RuntimeError, match="Failed to download"):
        ensure_corpus(raw_dir=tmp_path / "raw", manifest_path=tmp_path / "m.json", client=client)
