"""Evaluation runner for HealthRAG AI.

Computes:
1. Retrieval Hit Rate@5 (exact source file + page) & Document-level Hit Rate@5
2. Mean Reciprocal Rank (MRR@5) & average retrieval latency (ms)
3. Citation Accuracy, Unsupported-Answer Rate, and end-to-end latency (when an LLM API key is configured)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag import (  # noqa: E402
    MissingApiKeyError,
    answer_question,
    build_llm_backends,
    extract_citations,
    is_refusal,
)
from store import PolicyVectorStore, RetrievedChunk, get_default_store  # noqa: E402

DEFAULT_QUESTIONS_PATH = ROOT_DIR / "eval" / "questions.json"
DEFAULT_RESULTS_PATH = ROOT_DIR / "eval" / "results.md"


@dataclass(frozen=True)
class QuestionOutcome:
    """Evaluation outcome for a single benchmark question."""

    qid: str
    question: str
    answerable: bool
    expected_source: str | None
    expected_page: int | None
    retrieved: list[RetrievedChunk]
    retrieval_hit_exact: bool | None
    retrieval_hit_file: bool | None
    reciprocal_rank: float | None
    retrieval_latency_ms: float
    llm_ran: bool
    e2e_latency_ms: float | None
    answer: str | None
    cited_pairs: list[tuple[str, int]]
    citation_match: bool | None
    unsupported_answer: bool | None


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load and validate evaluation questions JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty list in {path}")
    return data


def evaluate(
    questions: list[dict[str, Any]],
    store: PolicyVectorStore,
    top_k: int = 5,
    retrieval_only: bool = False,
) -> tuple[list[QuestionOutcome], dict[str, Any]]:
    """Run retrieval (and LLM answering when configured) over all questions."""
    backends = None
    llm_enabled = False
    provider_label = None

    if not retrieval_only:
        try:
            backends = build_llm_backends()
            llm_enabled = True
            provider_label = f"{backends[0].provider_name}:{backends[0].model_name}"
        except MissingApiKeyError:
            llm_enabled = False

    outcomes: list[QuestionOutcome] = []

    for item in questions:
        qid = str(item["id"])
        question = str(item["question"])
        answerable = bool(item["answerable"])
        expected_source = item.get("expected_source")
        expected_page = item.get("expected_page")

        t0 = time.perf_counter()
        retrieved = store.query(question, top_k=top_k)
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        retrieved_pairs = [(c.source, c.page) for c in retrieved]
        retrieved_files = {c.source for c in retrieved}

        if answerable and expected_source is not None and expected_page is not None:
            target = (expected_source, int(expected_page))
            hit_exact: bool | None = target in retrieved_pairs
            hit_file: bool | None = expected_source in retrieved_files
            rr: float | None = (
                1.0 / (retrieved_pairs.index(target) + 1) if target in retrieved_pairs else 0.0
            )
        else:
            hit_exact = None
            hit_file = None
            rr = None

        answer_text: str | None = None
        cited_pairs: list[tuple[str, int]] = []
        citation_match: bool | None = None
        unsupported_answer: bool | None = None
        e2e_ms: float | None = None

        if llm_enabled and backends is not None:
            t_llm = time.perf_counter()
            rag_res = answer_question(
                question=question,
                store=store,
                top_k=top_k,
                backends=backends,
            )
            e2e_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)
            answer_text = rag_res.answer
            cited_pairs = extract_citations(answer_text)
            if not cited_pairs and rag_res.sources:
                cited_pairs = [(s.source, s.page) for s in rag_res.sources]

            refused = is_refusal(answer_text)
            if answerable:
                citation_match = (
                    not refused
                    and expected_source is not None
                    and expected_page is not None
                    and (expected_source, int(expected_page)) in cited_pairs
                )
            else:
                unsupported_answer = not refused

        outcomes.append(
            QuestionOutcome(
                qid=qid,
                question=question,
                answerable=answerable,
                expected_source=expected_source,
                expected_page=int(expected_page) if expected_page is not None else None,
                retrieved=retrieved,
                retrieval_hit_exact=hit_exact,
                retrieval_hit_file=hit_file,
                reciprocal_rank=rr,
                retrieval_latency_ms=ret_ms,
                llm_ran=llm_enabled,
                e2e_latency_ms=e2e_ms,
                answer=answer_text,
                cited_pairs=cited_pairs,
                citation_match=citation_match,
                unsupported_answer=unsupported_answer,
            )
        )

    answerable_outcomes = [o for o in outcomes if o.answerable]
    unanswerable_outcomes = [o for o in outcomes if not o.answerable]

    exact_hits = sum(1 for o in answerable_outcomes if o.retrieval_hit_exact)
    file_hits = sum(1 for o in answerable_outcomes if o.retrieval_hit_file)
    total_answerable = len(answerable_outcomes)
    total_unanswerable = len(unanswerable_outcomes)
    mrr = (
        sum(o.reciprocal_rank or 0.0 for o in answerable_outcomes) / total_answerable
        if total_answerable
        else 0.0
    )
    avg_ret_ms = round(
        sum(o.retrieval_latency_ms for o in outcomes) / len(outcomes),
        2,
    )
    ret_sorted = sorted(o.retrieval_latency_ms for o in outcomes)
    p95_ret_ms = round(ret_sorted[min(len(ret_sorted) - 1, int(0.95 * len(ret_sorted)))], 2)
    e2e_values = sorted(o.e2e_latency_ms for o in outcomes if o.e2e_latency_ms is not None)
    avg_e2e_ms = round(sum(e2e_values) / len(e2e_values), 2) if e2e_values else None
    p95_e2e_ms = (
        round(e2e_values[min(len(e2e_values) - 1, int(0.95 * len(e2e_values)))], 2)
        if e2e_values
        else None
    )

    metrics: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "store_chunks": store.count(),
        "top_k": top_k,
        "retrieval_mode": "hybrid_bm25_rrf_rerank" if store._rerank_fn is not None else "hybrid_bm25_rrf",
        "llm_enabled": llm_enabled,
        "model": provider_label,
        "total_questions": len(outcomes),
        "answerable_count": total_answerable,
        "unanswerable_count": total_unanswerable,
        "retrieval_exact_hits": exact_hits,
        "retrieval_file_hits": file_hits,
        "retrieval_hit_rate_at_5": exact_hits / total_answerable if total_answerable else 0.0,
        "retrieval_file_hit_rate_at_5": file_hits / total_answerable if total_answerable else 0.0,
        "mrr_at_5": round(mrr, 4),
        "avg_retrieval_latency_ms": avg_ret_ms,
        "p95_retrieval_latency_ms": p95_ret_ms,
        "avg_e2e_latency_ms": avg_e2e_ms,
        "p95_e2e_latency_ms": p95_e2e_ms,
        "citation_matches": (
            sum(1 for o in answerable_outcomes if o.citation_match) if llm_enabled else None
        ),
        "citation_accuracy": (
            sum(1 for o in answerable_outcomes if o.citation_match) / total_answerable
            if llm_enabled and total_answerable
            else None
        ),
        "unsupported_answers": (
            sum(1 for o in unanswerable_outcomes if o.unsupported_answer) if llm_enabled else None
        ),
        "unsupported_answer_rate": (
            sum(1 for o in unanswerable_outcomes if o.unsupported_answer) / total_unanswerable
            if llm_enabled and total_unanswerable
            else None
        ),
    }
    return outcomes, metrics


def format_markdown_report(
    outcomes: list[QuestionOutcome],
    metrics: dict[str, Any],
) -> str:
    """Format evaluation metrics and per-question results as Markdown."""
    hit_pct = f"{metrics['retrieval_hit_rate_at_5'] * 100:.1f}%"
    file_hit_pct = f"{metrics['retrieval_file_hit_rate_at_5'] * 100:.1f}%"

    if metrics["llm_enabled"]:
        cit_str = f"{metrics['citation_matches']}/{metrics['answerable_count']} ({metrics['citation_accuracy'] * 100:.1f}%)"
        unsup_str = f"{metrics['unsupported_answers']}/{metrics['unanswerable_count']} ({metrics['unsupported_answer_rate'] * 100:.1f}%)"
        e2e_str = f"{metrics['avg_e2e_latency_ms']} ms (P95: {metrics['p95_e2e_latency_ms']} ms)"
        mode_str = f"Full RAG (`{metrics['model']}`)"
    else:
        cit_str = "Pending (no LLM API key configured)"
        unsup_str = "Pending (no LLM API key configured)"
        e2e_str = "Pending (no LLM API key configured)"
        mode_str = "Retrieval-only (no LLM API key configured)"

    lines = [
        "# Evaluation Results — `HealthRAG AI` (`healthcare-policy-rag`)",
        "",
        f"- **Run timestamp:** {metrics['timestamp_utc']}",
        f"- **Mode:** {mode_str}",
        f"- **Retrieval pipeline:** `{metrics['retrieval_mode']}`",
        f"- **Indexed chunks:** {metrics['store_chunks']}",
        f"- **Top-K:** {metrics['top_k']}",
        f"- **Dataset:** {metrics['total_questions']} questions ({metrics['answerable_count']} answerable, {metrics['unanswerable_count']} unanswerable)",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| **Retrieval Hit Rate@5 (exact file + page)** | {metrics['retrieval_exact_hits']}/{metrics['answerable_count']} ({hit_pct}) |",
        f"| **Retrieval Hit Rate@5 (document file only)** | {metrics['retrieval_file_hits']}/{metrics['answerable_count']} ({file_hit_pct}) |",
        f"| **Mean Reciprocal Rank (MRR@5)** | {metrics['mrr_at_5']:.4f} |",
        f"| **Avg Retrieval Latency** | {metrics['avg_retrieval_latency_ms']} ms (P95: {metrics['p95_retrieval_latency_ms']} ms) |",
        f"| **Citation Accuracy** | {cit_str} |",
        f"| **Unsupported-Answer Rate** | {unsup_str} |",
        f"| **Avg End-to-End Latency** | {e2e_str} |",
        "",
        "## Per-Question Breakdown",
        "",
        "| ID | Answerable | Expected Source & Page | Top-3 Retrieved | Hit@5 (Exact) | RR | Latency (ms) | Citation / Refusal |",
        "| --- | :---: | --- | --- | :---: | :---: | :---: | --- |",
    ]

    for o in outcomes:
        expected = f"`{o.expected_source}`, p.{o.expected_page}" if o.expected_source else "— (unanswerable)"
        top_refs = ", ".join(f"`{c.source}` p.{c.page}" for c in o.retrieved[:3])

        if o.retrieval_hit_exact is None:
            hit_cell = "—"
            rr_cell = "—"
        elif o.retrieval_hit_exact:
            hit_cell = "PASS"
            rr_cell = f"{o.reciprocal_rank:.2f}" if o.reciprocal_rank is not None else "—"
        elif o.retrieval_hit_file:
            hit_cell = "FILE_ONLY"
            rr_cell = "0.00"
        else:
            hit_cell = "MISS"
            rr_cell = "0.00"

        if not o.llm_ran:
            llm_cell = "Pending API key"
        elif o.answerable:
            cited = ", ".join(f"`{s}` p.{p}" for s, p in o.cited_pairs) or "none"
            llm_cell = f"{'MATCH' if o.citation_match else 'MISMATCH'} ({cited})"
        else:
            llm_cell = "UNSUPPORTED" if o.unsupported_answer else "REFUSED (OK)"

        lines.append(
            f"| {o.qid} | {'Yes' if o.answerable else 'No'} | {expected} | {top_refs} | {hit_cell} | {rr_cell} | {o.retrieval_latency_ms:.1f} | {llm_cell} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for running the evaluation suite."""
    load_dotenv()

    parser = argparse.ArgumentParser(description="Evaluate HealthRAG AI.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval metrics only without calling an LLM API.",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions)
    store = get_default_store()
    if store.count() == 0:
        raise RuntimeError("ChromaDB store is empty. Run `python ingest.py` first.")

    outcomes, metrics = evaluate(
        questions=questions,
        store=store,
        top_k=args.top_k,
        retrieval_only=args.retrieval_only,
    )

    report = format_markdown_report(outcomes, metrics)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(report, encoding="utf-8")

    print("=== HealthRAG AI Evaluation ===")
    print(f"Indexed chunks           : {metrics['store_chunks']}")
    print(f"Retrieval mode           : {metrics['retrieval_mode']}")
    print(
        f"Retrieval Hit Rate@5     : {metrics['retrieval_exact_hits']}/{metrics['answerable_count']} "
        f"({metrics['retrieval_hit_rate_at_5'] * 100:.1f}%) [exact file+page]"
    )
    print(
        f"Retrieval File Hit@5     : {metrics['retrieval_file_hits']}/{metrics['answerable_count']} "
        f"({metrics['retrieval_file_hit_rate_at_5'] * 100:.1f}%) [file match]"
    )
    print(f"Mean Reciprocal Rank@5   : {metrics['mrr_at_5']:.4f}")
    print(f"Avg Retrieval Latency    : {metrics['avg_retrieval_latency_ms']} ms")
    if metrics["llm_enabled"]:
        print(
            f"Citation Accuracy        : {metrics['citation_matches']}/{metrics['answerable_count']} "
            f"({metrics['citation_accuracy'] * 100:.1f}%)"
        )
        print(
            f"Unsupported-Answer Rate  : {metrics['unsupported_answers']}/{metrics['unanswerable_count']} "
            f"({metrics['unsupported_answer_rate'] * 100:.1f}%)"
        )
        print(f"Avg E2E Latency          : {metrics['avg_e2e_latency_ms']} ms")
    else:
        print("Citation Accuracy        : N/A (no LLM API key configured)")
        print("Unsupported-Answer Rate  : N/A (no LLM API key configured)")
    print(f"Saved report to          : {args.results}")


if __name__ == "__main__":
    main()
