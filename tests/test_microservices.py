from __future__ import annotations

from fastapi.testclient import TestClient

from commerce_service.app import app
from commerce_service.cache_and_pgvector import PGVECTOR_SCHEMA_SQL, TTLCache
from pdf_qa_service.rag_engine import PDFVectorRAGEngine, TextChunk


def test_commerce_api_search_and_intent_ranking() -> None:
    client = TestClient(app)

    health = client.get("/")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    res = client.get("/api/v1/search", params={"q": "remote work headphones laptop"})
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "WORK_FROM_HOME_SETUP"
    assert body["total_found"] >= 2
    assert body["contextual_summary"]

    budget = client.get("/api/v1/search", params={"q": "cheap keyboard", "max_price": 150})
    assert budget.status_code == 200
    b_body = budget.json()
    assert b_body["intent"] == "PRICE_SENSITIVE_SEARCH"
    assert all(item["product"]["price"] <= 150 for item in b_body["results"])


def test_pdf_rag_engine_grounding_and_citations() -> None:
    chunks = [
        TextChunk(
            chunk_id="p1-c1",
            page_number=1,
            content="FastAPI microservices expose RESTful endpoints with automatic OpenAPI validation using Pydantic.",
        ),
        TextChunk(
            chunk_id="p2-c2",
            page_number=2,
            content="FAISS vector search enables fast dense similarity retrieval across embedded PDF chunks.",
        ),
    ]
    rag = PDFVectorRAGEngine(chunks)
    ans = rag.answer("How does FAISS vector search help PDF retrieval?")
    assert "FAISS" in ans.answer
    assert len(ans.citations) >= 1
    assert ans.citations[0][1] == 2


def test_redis_ttl_cache_and_pgvector_schema() -> None:
    cache = TTLCache(ttl_seconds=60)
    cache.set("k1", {"hits": 3})
    assert cache.get("k1") == {"hits": 3}
    assert "CREATE EXTENSION IF NOT EXISTS vector" in PGVECTOR_SCHEMA_SQL
    assert "ivfflat" in PGVECTOR_SCHEMA_SQL
