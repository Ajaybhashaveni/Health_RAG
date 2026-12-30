# Defect & Resolution Report — HealthRAG AI

| ID | Severity | Component | Defect Identified | Resolution | Status |
| --- | :---: | --- | --- | --- | :---: |
| DEF-01 | High | Corpus | `data/raw/*.pdf` gitignored with no automated download script; fresh clones/containers started empty | Added `download_corpus.py` with retry, `%PDF` validation, SHA-256 `data/manifest.json`, and `ensure_store_populated()` startup hook | Resolved |
| DEF-02 | Medium | Retrieval | Dense-only search achieved 75.0% exact `(file, page)` Hit@5 due to repeated executive-summary snippets | Added `BM25Okapi` + Reciprocal Rank Fusion + `CrossEncoder` reranking; exact Hit@5 improved to **95.0% (19/20)** | Resolved |
| DEF-03 | Medium | Testing | `pytest` collected `life_saver_ai/backend/tests/` causing module import collisions | Added `pytest.ini` scoping `testpaths = tests` and `norecursedirs` | Resolved |
| DEF-04 | Medium | API / Ops | No `/ready` distinction from `/health`, no rate limiting, and no payload size limit | Added `/ready` (503 when empty), sliding-window rate limiter (429), 16 KB body limit (413), and security headers | Resolved |
| DEF-05 | Low | LLM | Single-provider lock-in to Anthropic Claude without retries or fallback | Added configurable `AnthropicBackend`, `GeminiBackend`, `GroqBackend`, bounded retries, and automatic fallback | Resolved |
