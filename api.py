"""FastAPI service exposing /health and /ask endpoints for healthcare policy QA."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from rag import MissingApiKeyError, answer_question, create_anthropic_client
from store import PolicyVectorStore, get_default_store

load_dotenv()

DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))

app = FastAPI(
    title="healthcare-policy-rag",
    description="Grounded Q&A assistant over public Medicare/CMS reimbursement & claims guidance.",
    version="0.1.0",
)


class AskRequest(BaseModel):
    """Validated request body for POST /ask."""

    question: str = Field(..., min_length=3, max_length=1000, description="Policy question to answer.")
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_validate_question(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank-only questions."""
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("question must contain at least 3 non-whitespace characters")
        return cleaned


class SourceItem(BaseModel):
    """Source citation metadata returned alongside an answer."""

    source: str
    page: int
    score: float | None = None


class AskResponse(BaseModel):
    """Response payload for POST /ask."""

    answer: str
    sources: list[SourceItem]


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    collection: str
    document_chunks: int


class RetrievedChunkItem(BaseModel):
    """Retrieved chunk payload returned by POST /retrieve."""

    chunk_id: str
    source: str
    page: int
    score: float
    text: str


class RetrieveResponse(BaseModel):
    """Response payload for POST /retrieve."""

    question: str
    chunks: list[RetrievedChunkItem]


@lru_cache(maxsize=1)
def get_store() -> PolicyVectorStore:
    """Return the singleton PolicyVectorStore instance."""
    return get_default_store()


def get_llm_client() -> Any:
    """Provide the Anthropic client dependency."""
    return create_anthropic_client()


@app.exception_handler(MissingApiKeyError)
def missing_api_key_handler(_request: Request, exc: MissingApiKeyError) -> JSONResponse:
    """Return 503 when ANTHROPIC_API_KEY is not configured."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>healthcare-policy-rag — Live Demo</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    .wrap { max-width: 920px; margin: 0 auto; padding: 32px 20px 64px; }
    header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.6rem; }
    .badge { padding: 6px 12px; border-radius: 999px; background: var(--card); border: 1px solid var(--border); font-size: 0.85rem; color: var(--muted); }
    .badge strong { color: var(--ok); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 20px; }
    textarea { width: 100%; min-height: 82px; padding: 12px; border-radius: 8px; border: 1px solid var(--border); background: #0b1220; color: var(--text); font: inherit; resize: vertical; }
    .controls { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
    button { padding: 10px 16px; border-radius: 8px; border: none; font: inherit; font-weight: 600; cursor: pointer; }
    .btn-primary { background: var(--accent); color: #082f49; }
    .btn-secondary { background: #334155; color: var(--text); }
    .samples { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
    .chip { background: #0b1220; border: 1px solid var(--border); color: var(--muted); padding: 6px 10px; border-radius: 8px; font-size: 0.82rem; cursor: pointer; }
    .chip:hover { border-color: var(--accent); color: var(--text); }
    .chunk { background: #0b1220; border: 1px solid var(--border); border-radius: 8px; padding: 14px; margin-top: 12px; }
    .chunk-head { display: flex; justify-content: space-between; font-size: 0.85rem; color: var(--accent); margin-bottom: 6px; font-weight: 600; }
    .muted { color: var(--muted); font-size: 0.9rem; }
    pre { white-space: pre-wrap; margin: 0; font-family: inherit; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>healthcare-policy-rag</h1>
        <div class="muted">Grounded Medicare &amp; CMS Reimbursement Q&amp;A (Zero PHI)</div>
      </div>
      <div class="badge" id="health-badge">Checking store...</div>
    </header>

    <div class="card">
      <label for="question" class="muted">Ask a policy question (or test an out-of-scope question):</label>
      <textarea id="question" placeholder="e.g., What percentage of denied Medicare Advantage payment requests met Medicare coverage rules?"></textarea>
      <div class="samples">
        <button class="chip" onclick="setQ('What percentage of denied Medicare Advantage payment requests met Medicare coverage rules?')">MA Payment Denials</button>
        <button class="chip" onclick="setQ('Which HCPCS code do telehealth originating sites bill for the facility fee?')">Telehealth Q3014</button>
        <button class="chip" onclick="setQ('What percentage of E/M consultations failed to meet Medicare coverage requirements in 2006?')">E/M Consultations</button>
        <button class="chip" onclick="setQ('What is the 2026 Texas Medicaid dental cleaning rate?')">Unanswerable (Refusal Test)</button>
      </div>
      <div class="controls">
        <button class="btn-primary" onclick="runRetrieve()">Search Top-5 Chunks (Local)</button>
        <button class="btn-secondary" onclick="runAsk()">Ask Claude (Requires API Key)</button>
        <a href="/docs" class="muted" style="margin-left:auto;color:#38bdf8;">Swagger API Docs &rarr;</a>
      </div>
    </div>

    <div class="card" id="output" style="display:none;"></div>
  </div>
  <script>
    function setQ(q) { document.getElementById('question').value = q; }
    async function loadHealth() {
      try {
        const r = await fetch('/health');
        const d = await r.json();
        document.getElementById('health-badge').innerHTML = `Status: <strong>${d.status}</strong> &middot; ${d.document_chunks} chunks`;
      } catch { document.getElementById('health-badge').textContent = 'Offline'; }
    }
    async function runRetrieve() {
      const q = document.getElementById('question').value.trim();
      const out = document.getElementById('output');
      out.style.display = 'block';
      out.innerHTML = '<div class="muted">Retrieving top-5 chunks...</div>';
      const r = await fetch('/retrieve', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: q, top_k: 5}) });
      const d = await r.json();
      if (!r.ok) { out.innerHTML = `<div style="color:#f59e0b">${JSON.stringify(d)}</div>`; return; }
      out.innerHTML = '<h3>Top-5 Retrieved Policy Excerpts</h3>' + d.chunks.map((c, i) =>
        `<div class="chunk"><div class="chunk-head"><span>#${i+1} [${c.source}, p.${c.page}]</span><span>similarity: ${c.score.toFixed(4)}</span></div><pre>${c.text.replace(/</g,'&lt;')}</pre></div>`
      ).join('');
    }
    async function runAsk() {
      const q = document.getElementById('question').value.trim();
      const out = document.getElementById('output');
      out.style.display = 'block';
      out.innerHTML = '<div class="muted">Querying Claude API...</div>';
      const r = await fetch('/ask', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: q, top_k: 5}) });
      const d = await r.json();
      if (!r.ok) { out.innerHTML = `<div style="color:#f59e0b"><strong>HTTP ${r.status}:</strong> ${d.detail || JSON.stringify(d)}</div>`; return; }
      const srcs = (d.sources || []).map(s => `[${s.source}, p.${s.page}]`).join(', ') || 'None';
      out.innerHTML = `<h3>Grounded Answer</h3><pre>${d.answer.replace(/</g,'&lt;')}</pre><div class="muted" style="margin-top:12px;"><strong>Sources:</strong> ${srcs}</div>`;
    }
    loadHealth();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_ui() -> HTMLResponse:
    """Serve a lightweight interactive demo UI for retrieval and Q&A."""
    return HTMLResponse(content=_DEMO_HTML)


@app.get("/health", response_model=HealthResponse)
def health(store: Annotated[PolicyVectorStore, Depends(get_store)]) -> HealthResponse:
    """Health check reporting vector store readiness and chunk count."""
    return HealthResponse(
        status="ok",
        collection=store.collection_name,
        document_chunks=store.count(),
    )


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(
    payload: AskRequest,
    store: Annotated[PolicyVectorStore, Depends(get_store)],
) -> RetrieveResponse:
    """Retrieve the top-k matching policy chunks without calling the LLM."""
    chunks = store.query(question=payload.question, top_k=payload.top_k)
    return RetrieveResponse(
        question=payload.question,
        chunks=[
            RetrievedChunkItem(
                chunk_id=c.chunk_id,
                source=c.source,
                page=c.page,
                score=c.score,
                text=c.text,
            )
            for c in chunks
        ],
    )


@app.post("/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    store: Annotated[PolicyVectorStore, Depends(get_store)],
    client: Annotated[Any, Depends(get_llm_client)],
) -> AskResponse:
    """Answer a healthcare policy question using retrieved context and Claude."""
    result = answer_question(
        question=payload.question,
        store=store,
        top_k=payload.top_k,
        client=client,
    )
    return AskResponse(
        answer=result.answer,
        sources=[SourceItem(**src.to_dict()) for src in result.sources],
    )
