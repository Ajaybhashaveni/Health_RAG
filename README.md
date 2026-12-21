# healthcare-policy-rag

A grounded retrieval-augmented generation (RAG) assistant for answering questions over public Medicare/CMS/HHS reimbursement, claims-denial, telehealth, and evaluation & management (E/M) policy documents.

> **Privacy / PHI Notice:** This repository uses **only public federal policy documents** (HHS-OIG Medicare reports). No real patient data or Protected Health Information (PHI) is stored or processed anywhere.

## Architecture

```mermaid
flowchart LR
    A["data/raw/<br/>Public Medicare PDFs"] --> B["ingest.py<br/>pypdf + tiktoken<br/>(500 tokens, 50 overlap)"]
    B --> C["store.py<br/>all-MiniLM-L6-v2 +<br/>ChromaDB (idempotent)"]
    Q["User Question"] --> D["api.py (FastAPI)<br/>GET /health, POST /ask"]
    D --> E["rag.py<br/>Top-5 Cosine Retrieval"]
    C --> E
    E --> F["Claude API<br/>Grounded Prompt +<br/>[file, page] Citations"]
    F --> D
    G["eval/questions.json<br/>(25 questions)"] --> H["eval/run_eval.py"]
    C --> H
    E --> H
    H --> I["eval/results.md"]
```

## Project Structure

- [`ingest.py`](ingest.py) — Loads `.pdf`, `.txt`, and `.md` files from `data/raw/`, normalizes text, and splits pages into ~500-token chunks with 50-token overlap while preserving `source` filename and 1-indexed `page` metadata.
- [`store.py`](store.py) — Wraps `sentence-transformers` (`all-MiniLM-L6-v2`) and a local persistent ChromaDB collection (`data/chroma/`) with content-hash-based idempotent upserts and stale-chunk pruning.
- [`rag.py`](rag.py) — Queries top-5 chunks, builds a strict grounding prompt requiring `[file, page]` citations and `"I don't know based on the provided documents"` when context is insufficient, and calls the Claude Messages API (`ANTHROPIC_API_KEY`).
- [`api.py`](api.py) — FastAPI service exposing `GET /` (interactive live demo UI), `GET /health`, `POST /retrieve` (top-k local chunk search), and `POST /ask` (`{answer, sources}`) with Pydantic input validation.
- [`eval/questions.json`](eval/questions.json) & [`eval/run_eval.py`](eval/run_eval.py) — 25-question benchmark (20 answerable with expected `(source, page)`, 5 unanswerable) measuring Retrieval Hit Rate@5, Citation Accuracy, and Unsupported-Answer Rate, saving output to [`eval/results.md`](eval/results.md).
- [`tests/`](tests/) — `pytest` unit test suite covering chunking, vector store idempotency/retrieval, prompt construction/citation parsing (mocked Claude), and FastAPI endpoints.

## Corpus (`data/raw/`)

7 public HHS-OIG Medicare reimbursement & claims-denial PDFs (280 non-empty pages, 454 indexed chunks):

1. `oig-ma-prior-auth-denials-2022.pdf` (OEI-09-18-00260 — Medicare Advantage prior authorization & payment denials)
2. `oig-em-coding-improper-payments-2014.pdf` (OEI-04-10-00180 — E/M coding trends)
3. `oig-em-coding-trends-2014.pdf` (OEI-04-10-00181 — E/M improper payments)
4. `oig-psychotherapy-telehealth-a092103021.pdf` (A-09-21-03021 — Psychotherapy & telehealth payments)
5. `oig-telehealth-audit-a051600058.pdf` (A-05-16-00058 — Distant-site telehealth compliance audit)
6. `oig-telehealth-program-integrity-2022.pdf` (OEI-02-20-00720 — Telehealth program integrity risks)
7. `oig-telehealth-utilization-2022.pdf` (OEI-02-20-00520 — Telehealth utilization & preventive services)

*(Note: `data/raw/*.pdf` and `data/chroma/` are gitignored; add your own public PDFs into `data/raw/` or re-download public CMS/HHS-OIG guidance before running `ingest.py`.)*

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=...
```

## Usage

### 1. Ingest documents (idempotent)

```bash
python ingest.py
```

### 2. Run the FastAPI server

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

Health check:
```bash
curl http://127.0.0.1:8000/health
```

Ask a question:
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What percentage of denied Medicare Advantage payment requests met Medicare coverage rules?\", \"top_k\": 5}"
```

### 3. Run unit tests

```bash
pytest -v
```

### 4. Run evaluation

With `ANTHROPIC_API_KEY` set in `.env` (runs all 3 metrics):
```bash
python eval/run_eval.py
```

Retrieval-only mode (no API key required):
```bash
python eval/run_eval.py --retrieval-only
```

## Results

Measured on the 454-chunk index (`all-MiniLM-L6-v2`, top-5 cosine retrieval) and 25-question benchmark ([`eval/results.md`](eval/results.md)):

| Check / Metric | Observed Result | Notes |
| --- | --- | --- |
| **Unit Tests (`pytest -v`)** | **25 passed** | Covers chunking, store idempotency/query, prompt/citations, and FastAPI (Claude mocked) |
| **Retrieval Hit Rate@5 (exact file + page)** | **15/20 (75.0%)** | Document-level file hit rate@5 is 19/20 (95.0%) |
| **Citation Accuracy** | Pending `ANTHROPIC_API_KEY` | Run `python eval/run_eval.py` with key configured to populate |
| **Unsupported-Answer Rate** | Pending `ANTHROPIC_API_KEY` | Run `python eval/run_eval.py` with key configured to populate |

## Limitations

- **Dense-only retrieval:** Uses `all-MiniLM-L6-v2` embeddings without BM25 hybrid search or cross-encoder reranking; exact regulatory codes (e.g., statutory section numbers) can rank below top-5 when multiple documents discuss the same guideline.
- **Page-level vs. section-level matching:** OIG reports repeat headline findings in executive summaries, tables of contents, and body sections, so relevant context is sometimes retrieved from a different page of the same PDF than the single expected page (`FILE_ONLY` vs. exact `(file, page)` match).
- **PDF text extraction:** Relies on `pypdf` text extraction; scanned PDFs without embedded OCR text or complex multi-column tables may lose structure.
- **Single-turn stateless QA:** `POST /ask` answers each question independently without multi-turn conversation history.
- **Live LLM evaluation pending key:** Citation Accuracy and Unsupported-Answer Rate in [`eval/results.md`](eval/results.md) remain unpopulated until `ANTHROPIC_API_KEY` is provided.
