from __future__ import annotations

import re
from typing import Dict, List, Optional

from fastapi import FastAPI, Query
from pydantic import BaseModel

from commerce_service.cache_and_pgvector import TTLCache


class Product(BaseModel):
    id: str
    title: str
    category: str
    brand: str
    price: float
    description: str
    popularity_score: float
    rating: float


class SearchResultItem(BaseModel):
    product: Product
    relevance_score: float
    ranking_factors: Dict[str, float]


class RecommendationResponse(BaseModel):
    query: str
    intent: str
    total_found: int
    results: List[SearchResultItem]
    contextual_summary: str


PRODUCT_CATALOG: List[Product] = [
    Product(
        id="PROD-001",
        title='Ultra-Thin 14" Lightweight Laptop',
        category="Electronics",
        brand="TechPro",
        price=899.99,
        description="High-performance lightweight notebook with 16GB RAM, 512GB SSD, 14-hour battery life. Perfect for travel and remote engineering work.",
        popularity_score=0.92,
        rating=4.7,
    ),
    Product(
        id="PROD-002",
        title="Ergonomic Mesh Office Chair with Lumbar Support",
        category="Office Furniture",
        brand="ErgoDesk",
        price=249.50,
        description="Breathable mesh task chair designed to alleviate lower back pain during long coding sessions.",
        popularity_score=0.85,
        rating=4.5,
    ),
    Product(
        id="PROD-003",
        title="Noise-Cancelling Wireless Over-Ear Headphones",
        category="Audio",
        brand="AcousticMax",
        price=199.00,
        description="Active noise cancellation (ANC), 40-hour playback, ambient sound mode, crystal clear microphone for video calls.",
        popularity_score=0.95,
        rating=4.8,
    ),
    Product(
        id="PROD-004",
        title="Mechanical Keyboard Compact 75% Layout",
        category="Peripherals",
        brand="KeyCraft",
        price=119.99,
        description="Hot-swappable tactile switches, RGB backlighting, wireless Bluetooth 5.2 and USB-C connectivity.",
        popularity_score=0.88,
        rating=4.6,
    ),
]


class CommerceIntelligenceEngine:
    def __init__(self, catalog: List[Product]) -> None:
        self.catalog = catalog

    def classify_intent(self, query: str) -> str:
        q = query.lower()
        words = set(re.findall(r"\b\w+\b", q))
        if words & {"cheap", "budget", "under", "affordable", "price"}:
            return "PRICE_SENSITIVE_SEARCH"
        if (words & {"best", "top", "premium"}) or "high performance" in q:
            return "QUALITY_FIRST_SEARCH"
        if words & {"work", "office", "remote", "desk"}:
            return "WORK_FROM_HOME_SETUP"
        return "GENERAL_PRODUCT_SEARCH"

    def rank_products(
        self,
        query: str,
        intent: str,
        max_price: Optional[float] = None,
    ) -> List[SearchResultItem]:
        tokens = set(re.findall(r"\w+", query.lower()))
        ranked_items: List[SearchResultItem] = []

        for p in self.catalog:
            if max_price is not None and p.price > max_price:
                continue

            prod_text = f"{p.title} {p.category} {p.brand} {p.description}".lower()
            overlap_count = sum(1 for t in tokens if t in prod_text)
            text_score = min(overlap_count / max(len(tokens), 1), 1.0)

            if intent == "PRICE_SENSITIVE_SEARCH":
                price_norm = max(0.0, 1.0 - (p.price / 1500.0))
                final_score = (text_score * 0.40) + (price_norm * 0.40) + ((p.rating / 5.0) * 0.20)
            elif intent == "QUALITY_FIRST_SEARCH":
                final_score = (text_score * 0.40) + ((p.rating / 5.0) * 0.35) + (p.popularity_score * 0.25)
            else:
                final_score = (text_score * 0.60) + ((p.rating / 5.0) * 0.20) + (p.popularity_score * 0.20)

            if text_score > 0 or not tokens:
                ranked_items.append(
                    SearchResultItem(
                        product=p,
                        relevance_score=round(final_score, 3),
                        ranking_factors={
                            "text_match": round(text_score, 2),
                            "rating_normalized": round(p.rating / 5.0, 2),
                            "popularity": p.popularity_score,
                        },
                    )
                )

        ranked_items.sort(key=lambda x: x.relevance_score, reverse=True)
        return ranked_items

    def generate_contextual_rag_summary(
        self,
        query: str,
        top_products: List[SearchResultItem],
    ) -> str:
        if not top_products:
            return f"No suitable products matched query '{query}' under current filters."

        best = top_products[0].product
        return (
            f"Based on your query '{query}', top recommendation is {best.title} by {best.brand} "
            f"(${best.price:.2f}) rated {best.rating}/5. It aligns best with your intent and feature weights."
        )


app = FastAPI(
    title="AI-Powered Commerce Intelligence API",
    description="Contextual product search, dynamic ML ranking, and RAG recommendation service",
    version="1.0.0",
)

engine = CommerceIntelligenceEngine(PRODUCT_CATALOG)
search_cache = TTLCache(ttl_seconds=120)


@app.get("/")
def health_check() -> dict[str, str]:
    return {"status": "healthy", "service": "Commerce Intelligence Engine"}


@app.get("/api/v1/search", response_model=RecommendationResponse)
def search_and_rank(
    q: str = Query(..., description="User search query"),
    max_price: Optional[float] = Query(None, description="Max budget filter"),
) -> RecommendationResponse:
    cache_key = f"search:{q.strip().lower()}:{max_price}"
    cached = search_cache.get(cache_key)
    if cached is not None:
        return RecommendationResponse.model_validate(cached)

    intent = engine.classify_intent(q)
    results = engine.rank_products(query=q, intent=intent, max_price=max_price)
    summary = engine.generate_contextual_rag_summary(q, results)
    resp = RecommendationResponse(
        query=q,
        intent=intent,
        total_found=len(results),
        results=results,
        contextual_summary=summary,
    )
    search_cache.set(cache_key, resp.model_dump())
    return resp
