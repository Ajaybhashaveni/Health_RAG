# Test Plan — HealthRAG AI

## Scope

Automated verification of corpus restoration, document chunking, hybrid retrieval, LLM orchestration, FastAPI endpoints, security controls, and browser UI.

## Test Categories

| Category | Module | Key Scenarios |
| --- | --- | --- |
| Corpus Download & Integrity | `tests/test_corpus.py` | Valid/corrupt PDF checks, HTTP 503 retry, HTML payload rejection, cached skip, manifest generation |
| Ingestion & Chunking | `tests/test_ingest.py` | 500-token windows, 50-token overlap, invalid params, empty/whitespace text, `.txt`/`.md`/`.pdf` loading, `ensure_store_populated` |
| Vector Store & Hybrid Search | `tests/test_store.py` | Top-k ordering, idempotent upserts, stale pruning, BM25 + RRF hybrid mode, reranker fallback, `min_score` threshold, `list_documents` |
| RAG & Multi-Provider LLM | `tests/test_rag.py` | Prompt formatting, citation regex parsing, hallucinated citation filtering, refusal on empty/low-relevance context, prompt-injection block, Anthropic/Gemini/Groq backends, retry & fallback |
| FastAPI & Security Middleware | `tests/test_api.py` | `/`, `/health`, `/ready` (200 & 503), `/api/status`, `/api/documents`, `/retrieve`, `/ask`, 422 validation, 429 rate limit, 413 payload limit, 503 missing key |

## Exit Criteria

- 100% passing `pytest` suite (`0` failures).
- `ruff check` passes with `0` lint errors.
- Backend code coverage >= 85%.
