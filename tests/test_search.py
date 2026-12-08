"""Unit tests for Web Search pipeline: URL dedup, context trimming, Tavily retry, and DDG fallback."""

from __future__ import annotations

import httpx

from deep_research.services.interfaces import SearchResult
from deep_research.services.search import (
    FallbackSearchService,
    TavilySearchService,
    classify_domain_credibility,
    deduplicate_and_trim_results,
    fuse_and_rank_web_results,
    normalize_url,
)


def test_normalize_url_strips_tracking_params_and_fragments() -> None:
    u1 = "https://Example.com/blog/vllm/?utm_source=twitter&id=42&fbclid=abc#section-2"
    u2 = "https://example.com/blog/vllm?id=42"
    assert normalize_url(u1) == normalize_url(u2)


def test_deduplicate_and_trim_results_ranks_and_enforces_budget() -> None:
    raw = [
        SearchResult(
            title="Duplicate Low Score",
            url="https://example.com/post?utm_source=x",
            snippet="short",
            content="short",
            score=0.4,
        ),
        SearchResult(
            title="Duplicate High Score",
            url="https://example.com/post/",
            snippet="better",
            content="A" * 500,
            score=0.95,
        ),
        SearchResult(
            title="Second Unique",
            url="https://other.org/bench",
            snippet="bench",
            content="B" * 500,
            score=0.80,
        ),
    ]
    cleaned = deduplicate_and_trim_results(
        raw,
        top_k=5,
        max_chars_per_result=200,
        max_total_chars=360,
    )
    assert len(cleaned) == 1
    assert cleaned[0].title == "Duplicate High Score"
    assert len(cleaned[0].content) <= 200


def test_tavily_retries_transient_429_then_succeeds() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"detail": "rate limited"})
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "vLLM Official Docs",
                        "url": "https://docs.vllm.ai",
                        "content": "PagedAttention architecture overview.",
                        "score": 0.93,
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = TavilySearchService(api_key="test-key", max_retries=2, http_client=client)
    res = service.search("vLLM PagedAttention", max_results=3)

    assert attempts["count"] == 2
    assert len(res) == 1
    assert res[0].url == "https://docs.vllm.ai"
    assert res[0].score == 0.93


def test_fallback_switches_to_secondary_when_primary_fails_or_empty() -> None:
    class _BrokenPrimary:
        def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            raise RuntimeError("Quota exceeded")

    class _EmptyPrimary:
        def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            return []

    class _HealthyFallback:
        def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            return [
                SearchResult(
                    title="Fallback Hit",
                    url="https://fallback.example.com",
                    snippet="backup data",
                    content="backup data",
                    score=0.75,
                )
            ]

    s1 = FallbackSearchService([("tavily", _BrokenPrimary()), ("ddg", _HealthyFallback())])
    r1 = s1.search("test")
    assert len(r1) == 1 and r1[0].title == "Fallback Hit"

    s2 = FallbackSearchService([("tavily", _EmptyPrimary()), ("ddg", _HealthyFallback())])
    r2 = s2.search("test")
    assert len(r2) == 1 and r2[0].title == "Fallback Hit"


def test_tavily_forwards_time_range_topic_and_parses_published_date() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Reuters AI Chip Market Update",
                        "url": "https://www.reuters.com/technology/ai-chips-2026/",
                        "content": "Global AI accelerator shipments grew sharply.",
                        "score": 0.91,
                        "published_date": "2026-11-18",
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = TavilySearchService(api_key="test-key", http_client=client)
    hits = service.search("AI chip market", max_results=3, time_range="month", topic="news")

    assert captured_payload["time_range"] == "month"
    assert captured_payload["topic"] == "news"
    assert len(hits) == 1
    assert hits[0].published_date == "2026-11-18"
    assert hits[0].domain == "reuters.com"
    assert hits[0].credibility_tier == "reputable"


def test_domain_credibility_and_fusion_diversity_cap() -> None:
    assert classify_domain_credibility("https://arxiv.org/abs/2501.00001")[0] == "authoritative"
    assert classify_domain_credibility("https://docs.vllm.ai/en/latest/")[0] == "authoritative"
    assert classify_domain_credibility("https://www.reuters.com/tech/1")[0] == "reputable"
    assert classify_domain_credibility("https://www.pinterest.com/pin/1", blocked_domains=["pinterest.com"])[0] == "blocked"

    q1_hits = [
        SearchResult(title="Farm Post", url="https://baijiahao.baidu.com/s?id=1", snippet="farm", content="farm", score=0.90),
        SearchResult(title="Blocked Pin", url="https://pinterest.com/pin/123", snippet="pin", content="pin", score=0.99),
        SearchResult(title="ArXiv Paper", url="https://arxiv.org/abs/2501.12345", snippet="paper", content="paper", score=0.88),
        SearchResult(title="Blog 1", url="https://sameblog.io/post-1", snippet="p1", content="p1", score=0.86),
        SearchResult(title="Blog 2", url="https://sameblog.io/post-2", snippet="p2", content="p2", score=0.85),
        SearchResult(title="Blog 3", url="https://sameblog.io/post-3", snippet="p3", content="p3", score=0.84),
    ]
    q2_hits = [
        SearchResult(title="ArXiv Paper Dup", url="https://arxiv.org/abs/2501.12345?utm_source=x", snippet="paper", content="paper", score=0.92),
    ]

    ranked = fuse_and_rank_web_results(
        [("q1", q1_hits), ("q2", q2_hits)],
        top_k=6,
        max_results_per_domain=2,
        enable_credibility_boost=True,
        blocked_domains=["pinterest.com"],
    )

    urls = [r.url for r in ranked]
    assert all("pinterest.com" not in u for u in urls)
    # ArXiv hit in both queries + authoritative boost must rank #1
    assert ranked[0].domain == "arxiv.org"
    assert ranked[0].credibility_tier == "authoritative"
    # Per-domain diversity cap limits sameblog.io to at most 2 entries
    sameblog_count = sum(1 for r in ranked if r.domain == "sameblog.io")
    assert sameblog_count == 2
