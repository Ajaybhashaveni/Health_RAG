"""Automated downloader and integrity verifier for the 7 HHS-OIG Medicare policy PDFs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pypdf

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_MANIFEST_PATH = Path("data/manifest.json")


@dataclass(frozen=True)
class PolicyDocumentSpec:
    """Official metadata and source URL for a public HHS-OIG report."""

    report_id: str
    filename: str
    title: str
    url: str
    issued: str


CORPUS_SPECS: tuple[PolicyDocumentSpec, ...] = (
    PolicyDocumentSpec(
        report_id="OEI-09-18-00260",
        filename="oig-ma-prior-auth-denials-2022.pdf",
        title="Some Medicare Advantage Organization Denials of Prior Authorization Requests Raise Concerns About Beneficiary Access to Medically Necessary Care",
        url="https://oig.hhs.gov/oei/reports/OEI-09-18-00260.pdf",
        issued="April 2022",
    ),
    PolicyDocumentSpec(
        report_id="OEI-04-10-00180",
        filename="oig-em-coding-improper-payments-2014.pdf",
        title="Coding Trends of Medicare Evaluation and Management Services",
        url="https://oig.hhs.gov/oei/reports/oei-04-10-00180.pdf",
        issued="May 2012",
    ),
    PolicyDocumentSpec(
        report_id="OEI-04-10-00181",
        filename="oig-em-coding-trends-2014.pdf",
        title="Improper Payments for Evaluation and Management Services Cost Medicare Billions in 2010",
        url="https://oig.hhs.gov/oei/reports/oei-04-10-00181.pdf",
        issued="May 2014",
    ),
    PolicyDocumentSpec(
        report_id="A-09-21-03021",
        filename="oig-psychotherapy-telehealth-a092103021.pdf",
        title="Medicare Improperly Paid Providers for Some Psychotherapy Services, Including Those Provided via Telehealth, During the First Year of the COVID-19 Public Health Emergency",
        url="https://oig.hhs.gov/oas/reports/region9/92103021.pdf",
        issued="May 2023",
    ),
    PolicyDocumentSpec(
        report_id="A-05-16-00058",
        filename="oig-telehealth-audit-a051600058.pdf",
        title="CMS Paid Practitioners for Telehealth Services That Did Not Meet Medicare Requirements",
        url="https://oig.hhs.gov/oas/reports/region5/51600058.pdf",
        issued="April 2018",
    ),
    PolicyDocumentSpec(
        report_id="OEI-02-20-00720",
        filename="oig-telehealth-program-integrity-2022.pdf",
        title="Medicare Telehealth Services During the First Year of the Pandemic: Program Integrity Risks",
        url="https://oig.hhs.gov/oei/reports/OEI-02-20-00720.pdf",
        issued="September 2022",
    ),
    PolicyDocumentSpec(
        report_id="OEI-02-20-00520",
        filename="oig-telehealth-utilization-2022.pdf",
        title="Telehealth Was Critical for Providing Services to Medicare Beneficiaries During the First Year of the COVID-19 Pandemic",
        url="https://oig.hhs.gov/oei/reports/OEI-02-20-00520.pdf",
        issued="March 2022",
    ),
)


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_file(path: Path) -> tuple[bool, int, str]:
    """Validate PDF magic header and readability via pypdf.

    Returns (is_valid, page_count, sha256_hex).
    """
    if not path.exists() or not path.is_file():
        return False, 0, ""
    raw = path.read_bytes()
    if len(raw) < 1024 or not raw.startswith(b"%PDF"):
        return False, 0, ""
    try:
        reader = pypdf.PdfReader(str(path))
        page_count = len(reader.pages)
        if page_count <= 0:
            return False, 0, ""
        return True, page_count, sha256_bytes(raw)
    except Exception:
        return False, 0, ""


def _download_with_retries(
    client: httpx.Client,
    url: str,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> bytes:
    """Download URL bytes with exponential backoff on transient errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.get(url)
            if response.status_code != 200:
                raise httpx.HTTPStatusError(
                    f"Unexpected HTTP {response.status_code} for {url}",
                    request=response.request,
                    response=response,
                )
            content = response.content
            if not content.startswith(b"%PDF"):
                raise ValueError(f"Downloaded payload from {url} is not a valid PDF")
            return content
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep_for = backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Attempt %d/%d failed for %s (%s). Retrying in %.1fs...",
                    attempt,
                    max_retries,
                    url,
                    exc,
                    sleep_for,
                )
                time.sleep(sleep_for)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_exc}")


def ensure_corpus(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    force: bool = False,
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Ensure all 7 official HHS-OIG PDFs exist locally, are valid, and update manifest."""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    owns_client = client is None
    http_client = client or httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "healthcare-policy-rag/1.0"},
    )

    try:
        for spec in CORPUS_SPECS:
            dest = target_dir / spec.filename
            valid, pages, digest = validate_pdf_file(dest)

            if valid and not force:
                status = "verified_cached"
                size_bytes = dest.stat().st_size
                logger.info("SKIP %s (%d pages, %d KB)", spec.filename, pages, size_bytes // 1024)
            else:
                content = _download_with_retries(http_client, spec.url)
                dest.write_bytes(content)
                valid, pages, digest = validate_pdf_file(dest)
                if not valid:
                    raise RuntimeError(f"Downloaded file failed PDF validation: {dest}")
                size_bytes = len(content)
                status = "downloaded"
                logger.info("OK   %s (%d pages, %d KB)", spec.filename, pages, size_bytes // 1024)

            records.append(
                {
                    **asdict(spec),
                    "pages": pages,
                    "size_bytes": size_bytes,
                    "sha256": digest,
                    "status": status,
                }
            )
    finally:
        if owns_client:
            http_client.close()

    manifest_payload = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "document_count": len(records),
        "documents": records,
    }
    manifest_file.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return records


def main() -> None:
    """CLI entrypoint for restoring and verifying the 7-PDF HHS-OIG corpus."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Download and verify HHS-OIG Medicare PDFs.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--force", action="store_true", help="Re-download even if valid files exist.")
    args = parser.parse_args()

    records = ensure_corpus(raw_dir=args.raw_dir, manifest_path=args.manifest, force=args.force)
    total_pages = sum(r["pages"] for r in records)
    print(f"Verified {len(records)} official HHS-OIG PDFs ({total_pages} total pages). Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
