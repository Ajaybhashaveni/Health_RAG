# HealthRAG AI (`healthcare-policy-rag`)

Live Website link:https://healthrag-ai.onrender.com

[![CI/CD — Lint, Test, Coverage, Security & Docker](https://github.com/Ajaybhashaveni/Health_RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Ajaybhashaveni/Health_RAG/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Hybrid%20BM25%20%2B%20RRF-orange)
![Coverage](https://img.shields.io/badge/Coverage-87%25-brightgreen)

**Evidence-Based Healthcare Policy Intelligence** — A production-ready Retrieval-Augmented Generation (RAG) assistant for researching public Medicare & HHS-OIG reimbursement, prior-authorization denial, telehealth, and evaluation & management (E/M) policy documents.

> **Deployment Note:** Configured for Render (`https://healthrag-ai.onrender.com` via `render.yaml`), currently awaiting Render dashboard verification / `GROQ_API_KEY` environment setup. Runs end-to-end locally and via Docker.

> **Educational Research & Zero-PHI Notice:** This application indexes **only public federal HHS-OIG Medicare reports** (7 PDFs, 280 pages, 454 chunks). No patient data or Protected Health Information (PHI) is collected, stored, or processed. It is an educational research tool and not medical, billing, or legal advice.

## Architecture

```mermaid
flowchart TB
    A["download_corpus.py<br/>7 Official HHS-OIG PDFs + SHA-256 Manifest"] --> B["ingest.py<br/>pypdf + tiktoken (500 tokens, 50 overlap)"]
    B --> C["store.py<br/>ChromaDB (all-MiniLM-L6-v2) + BM25Okapi"]
    Q["User Question"] --> V["api.py (FastAPI)<br/>Validation, Rate Limit, Injection Guard"]
    V --> R["Hybrid Retrieval (RRF k=60) + CrossEncoder Reranker"]
    C --> R
    R --> L["rag.py<br/>Claude / Gemini / Groq + Retry + Fallback"]
    L --> CV["Citation Validator ([file, page])"]
    CV --> V
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full design details.

## Core Features

- **Automated Corpus Restoration:** [`download_corpus.py`](download_corpus.py) fetches all 7 official HHS-OIG PDFs, validates HTTP responses and `%PDF` headers, retries transient failures, and maintains [`data/manifest.json`](data/manifest.json) with SHA-256 checksums.
- **Hybrid Retrieval + Reranking:** Combines ChromaDB dense cosine search (`all-MiniLM-L6-v2`), `BM25Okapi` lexical search, Reciprocal Rank Fusion (`k=60`), and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking (configurable via `ENABLE_RERANKER`).
- **Multi-Provider LLM Layer:** Supports **Groq** (`openai/gpt-oss-120b`), **Anthropic Claude** (`claude-sonnet-4-6`), and **Google Gemini** (`gemini-2.5-flash`) with timeouts, bounded retries, automatic fallback, and explicit **Retrieval-Only Mode** when no API key is set.
- **HealthRAG AI Dashboard ([`static/index.html`](static/index.html)):** Responsive chat UI with dark/light themes, clickable `[file, page]` citations, source evidence cards, XSS-safe Markdown rendering, copy/clear controls, and live status/document panels.
- **Production Security & Ops:** Prompt-injection filtering, `16 KB` payload cap (`413`), per-IP rate limiting (`429`), restricted CORS, `X-Process-Time-Ms` latency header, `/health` vs. `/ready` probes, and GitHub Actions CI/CD.

## Setup & Usage

### 1. Local Installation

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Optional: set ANTHROPIC_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY in .env
```

### 2. Restore Corpus & Build Index (Idempotent)

```bash
python download_corpus.py
python ingest.py
```

### 3. Run the Application

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

- Web UI: `http://127.0.0.1:8000/`
- Swagger Docs: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`
- Liveness: `GET /health` · Readiness: `GET /ready` · Status: `GET /api/status` · Corpus: `GET /api/documents`

### 4. Docker

```bash
docker build -t healthrag-ai .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=your_key healthrag-ai
```

### 5. Deploy on Render

[`render.yaml`](render.yaml) is pre-configured for Render Blueprint deployment (`buildCommand` runs `download_corpus.py` and `ingest.py` automatically). See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Testing & Evaluation Results

### Automated Tests & Code Coverage

```bash
ruff check api.py rag.py store.py ingest.py download_corpus.py eval/run_eval.py tests/
pytest -v --cov --cov-report=term-missing
```

- **Lint (`ruff check`):** `0` errors
- **Unit & Integration Tests (`pytest`):** **`37 passed, 0 failed`**
- **Backend Code Coverage:** **`87%`** (`api.py`: 91%, `store.py`: 87%, `rag.py`: 85%, `download_corpus.py`: 85%, `ingest.py`: 84%)

### RAG Benchmark ([`eval/results.md`](eval/results.md))

Measured on the 25-question benchmark (20 answerable + 5 unanswerable) over 454 indexed chunks using `groq:openai/gpt-oss-120b`:

| Metric | Baseline (Dense-Only) | Upgraded (`hybrid_bm25_rrf_rerank` + `openai/gpt-oss-120b`) |
| --- | :---: | :---: |
| **Document-Level Hit Rate@5** | 19/20 (95.0%) | **20/20 (100.0%)** |
| **Exact Page-Level Hit Rate@5** | 15/20 (75.0%) | **19/20 (95.0%)** |
| **Mean Reciprocal Rank (MRR@5)** | — | **0.8333** |
| **Avg Retrieval Latency** | — | **1816.26 ms** *(P95: **2651.71 ms**, CPU reranker)* |
| **Citation Accuracy** | — | **19/20 (95.0%)** |
| **Unsupported-Answer Rate** | — | **0/5 (0.0%)** |
| **Avg End-to-End Latency** | — | **13746.93 ms** *(P95: **21352.88 ms**, incl. Groq API)* |

### UI Verification Screenshot

![HealthRAG AI Responsive UI](docs/screenshots/healthrag-mobile.png)

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- [docs/SECURITY.md](docs/SECURITY.md)
- [docs/TEST_PLAN.md](docs/TEST_PLAN.md)
- [docs/TEST_REPORT.md](docs/TEST_REPORT.md)
- [docs/DEFECT_REPORT.md](docs/DEFECT_REPORT.md)
- [docs/healthcare-policy-rag-overview.pdf](docs/healthcare-policy-rag-overview.pdf)

## Limitations & Next Steps

- CPU Cross-Encoder reranking averages ~1.86s per query; set `ENABLE_RERANKER=false` on constrained 512 MB free-tier hosts (`render.yaml` already sets `ENABLE_RERANKER=false`).
- Single-turn stateless QA API (`/ask`); client UI maintains session chat history locally.
- Live public deployment requires adding your `GROQ_API_KEY` (or `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`) in the host's Environment settings so `/ask` is enabled for public visitors without them supplying a key.

## Author

**Bhashaveni Ajay** — [GitHub](https://github.com/Ajaybhashaveni) · [Repository](https://github.com/Ajaybhashaveni/Health_RAG)
