"""FastAPI service exposing /health and /ask endpoints for healthcare policy QA."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import JSONResponse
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


@app.get("/health", response_model=HealthResponse)
def health(store: Annotated[PolicyVectorStore, Depends(get_store)]) -> HealthResponse:
    """Health check reporting vector store readiness and chunk count."""
    return HealthResponse(
        status="ok",
        collection=store.collection_name,
        document_chunks=store.count(),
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
