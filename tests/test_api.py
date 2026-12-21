"""Unit tests for the FastAPI service in api.py with mocked Claude and store dependencies."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from api import app, get_llm_client, get_store
from rag import MissingApiKeyError
from store import RetrievedChunk


def _make_fake_store(chunks: list[RetrievedChunk] | None = None, count: int = 42) -> MagicMock:
    store = MagicMock()
    store.collection_name = "healthcare_policies"
    store.count.return_value = count
    store.query.return_value = chunks if chunks is not None else [
        RetrievedChunk(
            chunk_id="oig.pdf::p8::c0",
            text="MAOs overturned 75 percent of appealed prior authorization denials.",
            source="oig.pdf",
            page=8,
            score=0.88,
        )
    ]
    return store


def _make_fake_claude(answer_text: str) -> MagicMock:
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=answer_text)]
    )
    return client


def test_health_endpoint() -> None:
    """GET /health returns collection status and persisted chunk count."""
    app.dependency_overrides[get_store] = lambda: _make_fake_store(count=123)
    try:
        client = TestClient(app)
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "collection": "healthcare_policies",
        "document_chunks": 123,
    }


def test_ask_endpoint_success_with_mocked_claude() -> None:
    """POST /ask returns grounded answer and cited sources."""
    fake_store = _make_fake_store()
    fake_claude = _make_fake_claude(
        "MAOs overturned 75% of appealed prior authorization denials [oig.pdf, 8]."
    )
    app.dependency_overrides[get_store] = lambda: fake_store
    app.dependency_overrides[get_llm_client] = lambda: fake_claude
    try:
        client = TestClient(app)
        response = client.post(
            "/ask",
            json={"question": "  What percentage of appealed denials were overturned?  "},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert "75%" in body["answer"]
    assert body["sources"] == [{"source": "oig.pdf", "page": 8, "score": 0.88}]


def test_ask_endpoint_validation_rejects_blank_and_invalid_top_k() -> None:
    """POST /ask rejects invalid questions and out-of-range top_k with HTTP 422."""
    app.dependency_overrides[get_store] = lambda: _make_fake_store()
    app.dependency_overrides[get_llm_client] = lambda: _make_fake_claude("unused")
    try:
        client = TestClient(app)
        r_blank = client.post("/ask", json={"question": "   "})
        r_short = client.post("/ask", json={"question": "hi"})
        r_topk_low = client.post("/ask", json={"question": "Valid policy question?", "top_k": 0})
        r_topk_high = client.post("/ask", json={"question": "Valid policy question?", "top_k": 25})
    finally:
        app.dependency_overrides.clear()

    assert r_blank.status_code == 422
    assert r_short.status_code == 422
    assert r_topk_low.status_code == 422
    assert r_topk_high.status_code == 422


def test_ask_endpoint_missing_api_key_returns_503() -> None:
    """Missing ANTHROPIC_API_KEY surfaces cleanly as HTTP 503."""

    def raise_missing_key() -> None:
        raise MissingApiKeyError("ANTHROPIC_API_KEY is not set.")

    app.dependency_overrides[get_store] = lambda: _make_fake_store()
    app.dependency_overrides[get_llm_client] = raise_missing_key
    try:
        client = TestClient(app)
        response = client.post("/ask", json={"question": "What does CMS require for telehealth?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


def test_demo_ui_and_retrieve_endpoint() -> None:
    """GET / serves the demo UI and POST /retrieve returns ranked chunks without calling Claude."""
    app.dependency_overrides[get_store] = lambda: _make_fake_store()
    try:
        client = TestClient(app)
        ui_resp = client.get("/")
        ret_resp = client.post(
            "/retrieve",
            json={"question": "What happened to appealed prior authorization denials?", "top_k": 5},
        )
    finally:
        app.dependency_overrides.clear()

    assert ui_resp.status_code == 200
    assert "healthcare-policy-rag" in ui_resp.text
    assert ret_resp.status_code == 200
    data = ret_resp.json()
    assert len(data["chunks"]) == 1
    assert data["chunks"][0]["source"] == "oig.pdf"
    assert data["chunks"][0]["page"] == 8
