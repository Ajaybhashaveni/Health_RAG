# Deployment Guide — HealthRAG AI

## Local Development

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows
pip install -r requirements.txt
cp .env.example .env
python download_corpus.py
python ingest.py
uvicorn api:app --host 127.0.0.1 --port 8000
```

## Docker

```bash
docker build -t healthrag-ai .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=your_key healthrag-ai
```

The `Dockerfile` pre-downloads the 7 HHS-OIG PDFs and builds `data/chroma/` during image build, with runtime auto-initialization as a fallback if build-time network is restricted.

## Render (Free / Low-Cost Cloud Hosting)

`render.yaml` is pre-configured for 1-click Render Blueprint deployment:

1. Open [Render Dashboard](https://dashboard.render.com) -> **New +** -> **Blueprint**.
2. Select `Ajaybhashaveni/Health_RAG` (branch `main`).
3. Add at least one LLM key (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY`) — or leave unset to run in Retrieval-Only Mode.
4. Note: `render.yaml` sets `ENABLE_RERANKER=false` on the 512 MB free tier so `all-MiniLM-L6-v2` + `BM25` + `ChromaDB` stay comfortably within RAM limits. Set `ENABLE_RERANKER=true` on >= 1 GB instances.

## Health & Readiness Endpoints

- `GET /health` — Liveness probe (`200 OK`).
- `GET /ready` — Readiness probe (`200 OK` only when `indexed_chunks > 0`; `503` when empty).
- `GET /api/status` — Detailed retrieval mode, chunk count, and configured LLM providers.
