"""FastAPI service for HealthRAG AI with readiness checks, rate limiting, and security controls."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from download_corpus import DEFAULT_MANIFEST_PATH
from ingest import ensure_store_populated
from rag import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    MissingApiKeyError,
    PromptInjectionError,
    ProviderExecutionError,
    answer_question,
    build_llm_backends,
    detect_prompt_injection,
    get_configured_providers,
)
from store import PolicyVectorStore, get_default_store

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("healthrag.api")

DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))
MAX_REQUEST_BYTES = int(os.getenv("MAX_REQUEST_BYTES", "16384"))
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class SlidingWindowRateLimiter:
    """Thread-safe-enough in-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int = RATE_LIMIT_PER_MINUTE, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        """Clear recorded hits (useful for testing)."""
        self._hits.clear()

    def allow(self, key: str) -> tuple[bool, int]:
        """Return (is_allowed, retry_after_seconds)."""
        if self.max_requests <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
            return False, retry_after
        bucket.append(now)
        return True, 0


rate_limiter = SlidingWindowRateLimiter()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start background corpus/index initialization so /health binds immediately."""
    skip_init = os.getenv("SKIP_STARTUP_INIT", "0").strip().lower() in {"1", "true", "yes"}
    if not skip_init:
        def _init_worker() -> None:
            try:
                store = get_store()
                ensure_store_populated(store)
            except Exception as exc:
                logger.error("Startup corpus initialization failed: %s", exc)

        threading.Thread(target=_init_worker, name="healthrag-init", daemon=True).start()
    yield


app = FastAPI(
    title="HealthRAG AI",
    description="Evidence-Based Healthcare Policy Intelligence over public HHS-OIG Medicare reports.",
    version="1.0.0",
    lifespan=lifespan,
)

_allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:8005,http://localhost:8005,https://healthrag-ai.onrender.com",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_and_latency_middleware(request: Request, call_next: Any) -> Any:
    """Enforce payload size limits, rate limits on query routes, and log request latency."""
    start = time.perf_counter()

    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_REQUEST_BYTES:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={"detail": f"Request body exceeds {MAX_REQUEST_BYTES} byte limit."},
        )

    if request.url.path in {"/ask", "/retrieve"} and request.method == "POST":
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = rate_limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(retry_after)},
                content={"detail": "Rate limit exceeded. Please retry shortly."},
            )

    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    logger.info("%s %s -> %d (%.2fms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


class AskRequest(BaseModel):
    """Validated request body for POST /ask and POST /retrieve."""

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
        """Trim surrounding whitespace, reject blank-only strings, and block injection attempts."""
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("question must contain at least 3 non-whitespace characters")
        if detect_prompt_injection(cleaned):
            raise ValueError("question contains disallowed instruction-override patterns")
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
    provider: str = "unknown"
    model: str = "unknown"
    latency_ms: float = 0.0


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    service: str
    collection: str
    document_chunks: int
    timestamp_utc: str


class ReadyResponse(BaseModel):
    """Response payload for GET /ready."""

    status: str
    indexed_chunks: int
    indexed_documents: int
    llm_configured: bool
    providers: list[str]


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
    retrieval_mode: str
    latency_ms: float
    chunks: list[RetrievedChunkItem]


@lru_cache(maxsize=1)
def get_store() -> PolicyVectorStore:
    """Return the singleton PolicyVectorStore instance."""
    return get_default_store()


def get_llm_backends() -> list[Any]:
    """Provide configured LLM backends dependency."""
    return build_llm_backends()


@app.exception_handler(MissingApiKeyError)
def missing_api_key_handler(_request: Request, exc: MissingApiKeyError) -> JSONResponse:
    """Return 503 when no LLM API key is configured."""
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


@app.exception_handler(PromptInjectionError)
def prompt_injection_handler(_request: Request, exc: PromptInjectionError) -> JSONResponse:
    """Return 400 when prompt injection is detected."""
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.exception_handler(ProviderExecutionError)
def provider_error_handler(_request: Request, exc: ProviderExecutionError) -> JSONResponse:
    """Return 502 when upstream LLM providers fail."""
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": str(exc)},
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_ui() -> HTMLResponse:
    """Serve the HealthRAG AI web interface."""
    if STATIC_INDEX_PATH.exists():
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>HealthRAG AI</h1><p>Frontend asset static/index.html not found.</p>",
        status_code=status.HTTP_200_OK,
    )


@app.get("/health", response_model=HealthResponse)
def health(store: Annotated[PolicyVectorStore, Depends(get_store)]) -> HealthResponse:
    """Liveness check reporting service status and current chunk count."""
    return HealthResponse(
        status="ok",
        service="healthcare-policy-rag",
        collection=store.collection_name,
        document_chunks=store.count(),
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )


@app.get("/ready", response_model=ReadyResponse)
def ready(store: Annotated[PolicyVectorStore, Depends(get_store)]) -> JSONResponse | ReadyResponse:
    """Readiness check ensuring the vector index is populated before serving queries."""
    chunk_count = store.count()
    docs = store.list_documents() if chunk_count > 0 else []
    providers = get_configured_providers()

    if chunk_count <= 0:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "not_ready",
                "reason": "Document index is empty. Run ingestion or wait for startup initialization.",
                "indexed_chunks": 0,
                "indexed_documents": 0,
                "llm_configured": bool(providers),
                "providers": providers,
            },
        )

    return ReadyResponse(
        status="ready",
        indexed_chunks=chunk_count,
        indexed_documents=len(docs),
        llm_configured=bool(providers),
        providers=providers,
    )


@app.get("/api/status")
def api_status(store: Annotated[PolicyVectorStore, Depends(get_store)]) -> dict[str, Any]:
    """Return detailed system, retrieval, and LLM provider status for the dashboard."""
    chunk_count = store.count()
    docs = store.list_documents() if chunk_count > 0 else []
    providers = get_configured_providers()
    active_provider = providers[0] if providers else None
    model_map = {
        "anthropic": os.getenv("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL),
        "gemini": os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        "groq": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
    }

    return {
        "app_name": "HealthRAG AI",
        "subtitle": "Evidence-Based Healthcare Policy Intelligence",
        "status": "ready" if chunk_count > 0 else "empty_index",
        "indexed_chunks": chunk_count,
        "indexed_documents": len(docs),
        "retrieval_mode": "hybrid_bm25_rrf_rerank" if store._rerank_fn is not None else "hybrid_bm25_rrf",
        "llm_configured": bool(providers),
        "providers": providers,
        "active_provider": active_provider,
        "active_model": model_map.get(active_provider) if active_provider else None,
        "mode": "rag" if providers else "retrieval_only",
        "github_url": "https://github.com/Ajaybhashaveni/Health_RAG",
    }


@app.get("/api/documents")
def api_documents(store: Annotated[PolicyVectorStore, Depends(get_store)]) -> dict[str, Any]:
    """List indexed documents enriched with official HHS-OIG manifest metadata."""
    indexed = {d["source"]: d for d in store.list_documents()}
    manifest_path = Path(os.getenv("MANIFEST_PATH", str(DEFAULT_MANIFEST_PATH)))
    manifest_docs: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in payload.get("documents", []):
                manifest_docs[str(item["filename"])] = item
        except Exception as exc:
            logger.warning("Failed to read manifest %s: %s", manifest_path, exc)

    combined: list[dict[str, Any]] = []
    all_sources = sorted(set(indexed.keys()) | set(manifest_docs.keys()))
    for src in all_sources:
        idx_info = indexed.get(src, {})
        man_info = manifest_docs.get(src, {})
        combined.append(
            {
                "source": src,
                "report_id": man_info.get("report_id", "N/A"),
                "title": man_info.get("title", src),
                "issued": man_info.get("issued", "N/A"),
                "url": man_info.get("url"),
                "pages": man_info.get("pages") or idx_info.get("pages", 0),
                "chunks": idx_info.get("chunks", 0),
                "indexed": src in indexed,
            }
        )
    return {"count": len(combined), "documents": combined}


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(
    payload: AskRequest,
    store: Annotated[PolicyVectorStore, Depends(get_store)],
) -> RetrieveResponse:
    """Retrieve the top-k matching policy chunks without calling an LLM."""
    t0 = time.perf_counter()
    chunks = store.query(question=payload.question, top_k=payload.top_k)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    mode = "hybrid_bm25_rrf_rerank" if store._rerank_fn is not None else "hybrid_bm25_rrf"
    return RetrieveResponse(
        question=payload.question,
        retrieval_mode=mode,
        latency_ms=latency_ms,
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
    backends: Annotated[list[Any], Depends(get_llm_backends)],
) -> AskResponse:
    """Answer a healthcare policy question using retrieved context and a configured LLM."""
    t0 = time.perf_counter()
    result = answer_question(
        question=payload.question,
        store=store,
        top_k=payload.top_k,
        backends=backends,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return AskResponse(
        answer=result.answer,
        sources=[SourceItem(**src.to_dict()) for src in result.sources],
        provider=result.provider,
        model=result.model,
        latency_ms=latency_ms,
    )
