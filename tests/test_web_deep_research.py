"""Unit tests for Deep Web Researcher: SSRF guard, fallback fetching, online Mini-RAG,
multi-hop evidence evaluation, and code-verified URL grounding (zero API cost)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from deep_research.core.config import AppSettings
from deep_research.core.schemas import (
    SubTask,
    WebClaimDraft,
    WebClaimReview,
    WebClaimVerificationOutput,
    WebDistillOutput,
    WebEvidenceCheckOutput,
    WebQueryPlanOutput,
    WebSubQuery,
)
from deep_research.graph.subgraphs.web_researcher import build_web_researcher_subgraph
from deep_research.services.interfaces import FetchedPage, SearchResult, ServiceContainer
from deep_research.services.stubs import StubCodeSandboxService, StubRAGService
from deep_research.services.web_fetcher import (
    FallbackWebFetcher,
    TavilyExtractFetcher,
    TrafilaturaWebFetcher,
    is_safe_public_url,
    select_relevant_passages,
)

# ---------------------------------------------------------------------------
# 1. SSRF Guardrail & Fetcher Fallback Tests
# ---------------------------------------------------------------------------


def test_ssrf_guard_blocks_private_and_non_http_urls() -> None:
    blocked_cases = [
        "http://127.0.0.1:8000/admin",
        "http://localhost:6333/collections",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.10/secret",
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "http://service.internal/metrics",
    ]
    for bad in blocked_cases:
        safe, reason = is_safe_public_url(bad, verify_dns=False)
        assert not safe, f"Expected SSRF guard to block {bad}"
        assert reason

    safe_ok, _ = is_safe_public_url("https://arxiv.org/abs/2501.00001", verify_dns=False)
    assert safe_ok


def test_trafilatura_fetcher_extracts_caches_and_falls_back_to_tavily() -> None:
    http_calls = {"count": 0}
    tavily_calls = {"count": 0}

    long_html = (
        "<html><head><title>DeepSeek Inference Architecture</title>"
        '<meta name="date" content="2026-04-12" /></head>'
        "<body><nav>Home Pricing Login</nav><article>"
        "<h1>DeepSeek Inference Architecture</h1>"
        "<p>DeepSeek introduced Multi-head Latent Attention (MLA) to compress KV cache by 93.3% "
        "during long-context decoding while maintaining benchmark quality across math and coding tasks. "
        "In production benchmarks published in April 2026, throughput reached 4200 tokens/sec per H800 node.</p>"
        "</article></body></html>"
    )

    def primary_handler(request: httpx.Request) -> httpx.Response:
        http_calls["count"] += 1
        if "blocked-by-js" in str(request.url):
            return httpx.Response(403, text="Forbidden")
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=long_html,
        )

    def tavily_handler(request: httpx.Request) -> httpx.Response:
        tavily_calls["count"] += 1
        body = json.loads(request.content.decode("utf-8"))
        # SSRF-blocked localhost URL must never be forwarded to fallback!
        assert all("127.0.0.1" not in u for u in body["urls"])
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://example.org/blocked-by-js",
                        "raw_content": (
                            "Extracted via Tavily: Enterprise annual recurring revenue reached $1.45B in FY2025, "
                            "up 42% YoY with gross margin expanding to 78.2%."
                        ),
                    }
                ]
            },
        )

    primary = TrafilaturaWebFetcher(
        http_client=httpx.Client(transport=httpx.MockTransport(primary_handler)),
        min_valid_chars=80,
    )
    fallback = TavilyExtractFetcher(
        api_key="test-tavily-key",
        http_client=httpx.Client(transport=httpx.MockTransport(tavily_handler)),
    )
    fetcher = FallbackWebFetcher(primary=primary, fallback=fallback)

    urls = [
        "https://docs.example.org/mla-guide",
        "https://example.org/blocked-by-js",
        "http://127.0.0.1:8080/secret",
    ]
    res = fetcher.fetch_many(urls)

    assert res["https://docs.example.org/mla-guide"].success is True
    assert "93.3%" in res["https://docs.example.org/mla-guide"].content
    assert res["https://example.org/blocked-by-js"].success is True
    assert res["https://example.org/blocked-by-js"].extractor == "tavily_extract"
    assert "$1.45B" in res["https://example.org/blocked-by-js"].content
    assert res["http://127.0.0.1:8080/secret"].success is False
    assert res["http://127.0.0.1:8080/secret"].extractor == "blocked"
    assert tavily_calls["count"] == 1

    # Second fetch of already-fetched URL hits in-memory cache (no extra HTTP request)
    prev_http_calls = http_calls["count"]
    cached_res = primary.fetch_many(["https://docs.example.org/mla-guide?utm_source=test"])
    assert http_calls["count"] == prev_http_calls
    assert cached_res["https://docs.example.org/mla-guide?utm_source=test"].extractor == "cache"


# ---------------------------------------------------------------------------
# 2. Online Mini-RAG Passage Selection Test
# ---------------------------------------------------------------------------


def test_online_mini_rag_retrieves_buried_metric_instead_of_truncating_head() -> None:
    filler_intro = "\n\n".join(
        [
            f"Section {i}: General company history, office culture, press release boilerplate, "
            "and mission statement unrelated to quantitative inference latency benchmarks. " * 4
            for i in range(1, 8)
        ]
    )
    buried_needle = (
        "Section 8 Quantitative Benchmark: On H100 80GB GPUs with FP8 quantization, "
        "vLLM v0.8 achieved 3850 tokens/s output throughput and 42ms TTFT p99 latency, "
        "outperforming baseline TGI by 2.4x under 128 concurrent users."
    )
    long_article = f"{filler_intro}\n\n{buried_needle}"
    assert len(long_article) > 2500

    class _MockReranker:
        def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
            scored = [
                (idx, 0.99 if "3850 tokens/s" in doc else 0.10)
                for idx, doc in enumerate(documents)
            ]
            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:top_n]

    passages = select_relevant_passages(
        query="vLLM v0.8 H100 FP8 throughput TTFT p99 latency",
        page_text=long_article,
        max_passages=2,
        chunk_size=500,
        reranker=_MockReranker(),
    )
    joined = "\n".join(passages)
    assert "3850 tokens/s" in joined
    assert "42ms TTFT" in joined


# ---------------------------------------------------------------------------
# 3. Full Deep Web Subgraph: Multi-Hop + Deep Fetch + Anti-Hallucination
# ---------------------------------------------------------------------------


class _MultiHopFakeSearch:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, str]] = []

    def search(
        self,
        query: str,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str = "general",
    ) -> list[SearchResult]:
        self.calls.append((query, time_range, topic))
        if "throughput" in query.lower() or "benchmark" in query.lower():
            return [
                SearchResult(
                    title="Official vLLM 2026 Benchmark Report",
                    url="https://docs.vllm.ai/benchmarks/2026-h100",
                    snippet="Overview of vLLM serving benchmarks.",
                    content="Overview of vLLM serving benchmarks.",
                    score=0.94,
                    published_date="2026-03-10",
                )
            ]
        return [
            SearchResult(
                title="Inference Engine Market Overview",
                url="https://www.reuters.com/tech/inference-engines-2026",
                snippet="vLLM and SGLang are leading open-source LLM serving engines in 2026.",
                content="vLLM and SGLang are leading open-source LLM serving engines in 2026.",
                score=0.85,
                published_date="2026-02-20",
            )
        ]


class _FakeFetcher:
    def __init__(self) -> None:
        self.fetched_urls: list[str] = []

    def fetch_many(
        self,
        urls: list[str],
        timeout_seconds: int | None = None,
    ) -> dict[str, FetchedPage]:
        self.fetched_urls.extend(urls)
        out: dict[str, FetchedPage] = {}
        for u in urls:
            if "docs.vllm.ai" in u:
                out[u] = FetchedPage(
                    url=u,
                    success=True,
                    content=(
                        "Intro boilerplate.\n\n"
                        "Measured on 8xH100 FP8: vLLM v0.8 reaches 3850 tokens/s with 42ms p99 TTFT."
                    ),
                    published_date="2026-03-10",
                    extractor="trafilatura",
                )
            else:
                out[u] = FetchedPage(
                    url=u,
                    success=True,
                    content=(
                        "Industry report: Open-source serving adoption surged across cloud providers in 2026, "
                        "led by vLLM and SGLang, though exact throughput figures require vendor benchmarks."
                    ),
                    published_date="2026-02-20",
                    extractor="trafilatura",
                )
        return out

    def extract_relevant_passages(
        self,
        query: str,
        page_text: str,
        max_passages: int = 2,
        chunk_size: int = 650,
    ) -> list[str]:
        return select_relevant_passages(query, page_text, max_passages=max_passages, chunk_size=chunk_size)


class _MultiHopWebLLM:
    def __init__(self, *, always_insufficient: bool = False) -> None:
        self.eval_calls = 0
        self.always_insufficient = always_insufficient

    def invoke(self, input: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        parent = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                user_msg = messages[-1][1] if isinstance(messages, list) and messages else ""

                if schema is WebQueryPlanOutput:
                    return WebQueryPlanOutput(
                        sub_queries=[
                            WebSubQuery(
                                query="open source LLM serving engines 2026",
                                time_range="year",
                                topic="news",
                                intent="overview",
                            )
                        ],
                        reasoning="First survey major open-source serving engines.",
                    )

                if schema is WebEvidenceCheckOutput:
                    parent.eval_calls += 1
                    if parent.always_insufficient or parent.eval_calls == 1:
                        return WebEvidenceCheckOutput(
                            is_sufficient=False,
                            missing_aspects=["缺少 H100 定量吞吐量与 TTFT 基准数据"],
                            contradictions=[],
                            followup_queries=[
                                WebSubQuery(
                                    query=f"vLLM H100 FP8 throughput benchmark hop{parent.eval_calls}",
                                    time_range="year",
                                    topic="general",
                                    intent="metrics",
                                )
                            ],
                        )
                    return WebEvidenceCheckOutput(is_sufficient=True)

                if schema is WebDistillOutput:
                    # Find real doc_id for docs.vllm.ai, plus intentionally emit a hallucinated W99!
                    vllm_match = re.search(
                        r"\[doc_id=(W\d+)[^\n]*docs\.vllm\.ai",
                        user_msg,
                    )
                    valid_id = vllm_match.group(1) if vllm_match else "W1"
                    return WebDistillOutput(
                        claims=[
                            WebClaimDraft(
                                claim="vLLM v0.8 在 8xH100 FP8 上达到 3850 tokens/s 吞吐与 42ms p99 TTFT。",
                                evidence_text="Measured on 8xH100 FP8: vLLM v0.8 reaches 3850 tokens/s with 42ms p99 TTFT.",
                                doc_id=valid_id,
                            ),
                            WebClaimDraft(
                                claim="编造的虚假结论（应被代码防幻觉拦截）。",
                                evidence_text="不存在的原文",
                                doc_id="W99",
                            ),
                        ],
                        key_findings="经两轮深度检索与全文抓取验证，vLLM v0.8 在 H100 FP8 上实现 3850 tokens/s。",
                        status="found",
                    )

                if schema is WebClaimVerificationOutput:
                    return WebClaimVerificationOutput(
                        reviews=[
                            WebClaimReview(
                                claim_index=0,
                                verdict="supported",
                                source_role="primary",
                            )
                        ]
                    )

                raise AssertionError(f"Unexpected schema: {schema}")

        return _Runner()


def test_deep_web_subgraph_multi_hop_deep_fetch_and_hallucination_guard() -> None:
    settings = AppSettings()
    settings.search.max_search_hops = 2
    settings.search.enable_deep_fetch = True

    fake_search = _MultiHopFakeSearch()
    fake_fetcher = _FakeFetcher()
    fake_llm = _MultiHopWebLLM()

    services = ServiceContainer(
        settings=settings,
        strong_llm=fake_llm,
        fast_llm=fake_llm,
        search=fake_search,
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
        web_fetcher=fake_fetcher,
    )
    subgraph = build_web_researcher_subgraph(services)
    result = subgraph.invoke(
        {
            "task": SubTask(
                task_id="T1",
                section_title="推理框架性能对比",
                query="对比 2026 年主流开源推理框架的 H100 定量吞吐与延迟指标",
                agent_type="web",
            )
        }
    )

    # Executed 2 hops (initial survey + targeted metrics follow-up)
    assert len(fake_search.calls) == 2
    assert fake_search.calls[0][1] == "year"
    assert fake_search.calls[0][2] == "news"
    # Fetched each unique URL at most once across hops
    assert len(fake_fetcher.fetched_urls) == len(set(fake_fetcher.fetched_urls))
    assert "https://docs.vllm.ai/benchmarks/2026-h100" in fake_fetcher.fetched_urls

    notes = result["research_notes"]
    assert len(notes) == 1
    note = notes[0]
    assert note.source_id == "web_T1"
    assert note.status == "partial"  # 伪造 W99 被丢弃
    # Hallucinated W99 must be dropped; only 1 verified claim remains
    assert len(note.grounded_claims) == 1
    claim = note.grounded_claims[0]
    assert claim.url == "https://docs.vllm.ai/benchmarks/2026-h100"
    assert claim.title == "Official vLLM 2026 Benchmark Report"
    assert claim.published_date == "2026-03-10"
    assert claim.credibility_tier == "authoritative"
    assert "https://docs.vllm.ai/benchmarks/2026-h100" in note.source_ref


def test_deep_web_subgraph_enforces_max_hops_bound() -> None:
    settings = AppSettings()
    settings.search.max_search_hops = 2
    fake_search = _MultiHopFakeSearch()
    fake_fetcher = _FakeFetcher()
    fake_llm = _MultiHopWebLLM(always_insufficient=True)

    services = ServiceContainer(
        settings=settings,
        strong_llm=fake_llm,
        fast_llm=fake_llm,
        search=fake_search,
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
        web_fetcher=fake_fetcher,
    )
    subgraph = build_web_researcher_subgraph(services)
    result = subgraph.invoke(
        {
            "task": SubTask(
                task_id="T_BOUND",
                section_title="边界测试",
                query="持续追查边界验证",
                agent_type="web",
            )
        }
    )
    # Hard loop bound: exactly 2 search hops, never infinite
    assert len(fake_search.calls) == 2
    assert len(result["research_notes"]) == 1
