from __future__ import annotations

import json
import os
import time
from typing import Any, Optional


class TTLCache:
    """Redis-backed response cache with an automatic in-memory TTL fallback for local dev/testing."""

    def __init__(self, ttl_seconds: int = 300, redis_url: Optional[str] = None) -> None:
        self.ttl_seconds = ttl_seconds
        self._memory: dict[str, tuple[float, str]] = {}
        self._redis = None
        url = (redis_url or os.getenv("REDIS_URL", "")).strip()
        if url:
            try:
                import redis

                client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    def get(self, key: str) -> Optional[Any]:
        if self._redis is not None:
            raw = self._redis.get(key)
            return json.loads(raw) if raw else None
        entry = self._memory.get(key)
        if not entry:
            return None
        expires_at, raw = entry
        if time.time() > expires_at:
            self._memory.pop(key, None)
            return None
        return json.loads(raw)

    def set(self, key: str, value: Any) -> None:
        raw = json.dumps(value)
        if self._redis is not None:
            self._redis.setex(key, self.ttl_seconds, raw)
            return
        self._memory[key] = (time.time() + self.ttl_seconds, raw)


PGVECTOR_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    source_file TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding vector(1536),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding
    ON document_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
""".strip()
