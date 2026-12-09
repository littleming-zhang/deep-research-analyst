"""Unit tests covering the 6 Deep Web Search & Fetch upgrades (100% offline / zero API cost):
1. Concurrent multi-query execution in `search_and_rank_step`
2. Remote PDF fetching & PyMuPDF text/metadata extraction
3. Near-duplicate syndicated content deduplication (SimHash + shingle containment/Jaccard)
4. Exponential time-decay recency weighting
5. Multi-source concurrent search & vertical academic routing (arXiv / Exa)
6. Markdown table preservation, Jina Reader fallback, and primary-source outbound link following
"""

from __future__ import annotations

import re
import threading
import time
from datetime import date
from typing import Any

import httpx
import pymupdf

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
from deep_research.services.search import (
    ArxivSearchService,
    ExaSearchService,
    MultiSourceSearchService,
    compute_recency_multiplier,
    deduplicate_near_duplicate_results,
    fuse_and_rank_web_results,
    is_academic_query,
    parse_published_date,
)
from deep_research.services.stubs import StubCodeSandboxService, StubRAGService
from deep_research.services.web_fetcher import (
    FallbackWebFetcher,
    JinaReaderFetcher,
    TrafilaturaWebFetcher,
    extract_main_content_from_html,
    extract_primary_source_links,
    select_relevant_passages,
)


def _make_sample_pdf_bytes(text: str, title: str = "FY2026 Financial Report") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    doc.set_metadata({"title": title, "creationDate": "D:20260318100000Z"})
    raw = doc.tobytes()
    doc.close()
    return raw


# ---------------------------------------------------------------------------
# 1. Time Decay Recency Weighting Tests
# ---------------------------------------------------------------------------


def test_parse_published_date_and_exponential_time_decay() -> None:
    assert parse_published_date("2026-11-18T08:30:00Z") == date(2026, 11, 18)
    assert parse_published_date("2026年3月5日") == date(2026, 3, 5)
    assert parse_published_date("Tue, 18 Nov 2026 09:00:00 GMT") == date(2026, 11, 18)
    assert parse_published_date("Nov 18, 2026") == date(2026, 11, 18)
    assert parse_published_date("") is None

    ref = date(2026, 12, 1)
    fresh = compute_recency_multiplier("2026-11-25", reference_date=ref, time_sensitive=True)
    stale = compute_recency_multiplier("2022-01-10", reference_date=ref, time_sensitive=True)
    unknown = compute_recency_multiplier("", reference_date=ref, time_sensitive=True)

    assert fresh > 1.10
    assert stale < 0.80
    assert unknown == 1.0

    # Time-sensitive fusion must rank a fresh report above an identical-score 2021 article
    hits = [
        SearchResult(
            title="Old 2021 Chip Forecast",
            url="https://example.org/old-chip-report",
            snippet="Old forecast content for 2021 semiconductor outlook.",
            content="Old forecast content for 2021 semiconductor outlook.",
            score=0.90,
            published_date="2021-05-01",
        ),
        SearchResult(
            title="Fresh 2026 Chip Forecast",
            url="https://example.net/fresh-chip-report",
            snippet="Fresh 2026 Q4 semiconductor shipment report showing 38% YoY growth.",
            content="Fresh 2026 Q4 semiconductor shipment report showing 38% YoY growth.",
            score=0.88,
            published_date="2026-11-20",
        ),
    ]
    ranked = fuse_and_rank_web_results(
        [("chip forecast 2026", hits)],
        top_k=4,
        enable_time_decay=True,
        time_sensitive=True,
        reference_date=ref,
    )
    assert ranked[0].url == "https://example.net/fresh-chip-report"


# ---------------------------------------------------------------------------
# 2. Content-Level Near-Duplicate Deduplication (Syndicated Reposts)
# ---------------------------------------------------------------------------


def test_content_dedup_collapses_syndicated_reposts_and_keeps_higher_credibility() -> None:
    core_article = (
        "2026年第三季度全球人工智能加速卡出货量达到245万片，同比增长47.2%，"
        "其中数据中心推理集群占比首次超过训练集群达到54.8%。"
        "分析机构指出，FP8低精度量化与高带宽显存升级是推动单位推理成本下降的核心驱动力。"
    )
    repost_low = SearchResult(
        title="转载：2026年Q3 AI芯片出货大涨",
        url="https://baijiahao.baidu.com/s?id=999",
        snippet=core_article,
        content=f"【免责声明：本文转载自网络】{core_article} 点击关注查看更多资讯。",
        score=0.92,
        domain="baijiahao.baidu.com",
        credibility_tier="low",
        published_date="2026-11-02",
    )
    original_reputable = SearchResult(
        title="2026年Q3全球AI加速卡出货量突破245万片",
        url="https://www.caixin.com/2026-11-01/ai-chips.html",
        snippet=core_article,
        content=core_article,
        score=0.89,
        domain="caixin.com",
        credibility_tier="reputable",
        published_date="2026-11-01",
    )
    distinct_article = SearchResult(
        title="云厂商2026资本开支指引分析",
        url="https://www.reuters.com/tech/cloud-capex-2026",
        snippet="Hyperscale cloud capex reached $280B across North America in FY2026.",
        content=(
            "Hyperscale cloud providers raised FY2026 capital expenditure guidance to $280 billion, "
            "allocating 68% toward custom ASIC silicon, liquid-cooled racks, and optical interconnects."
        ),
        score=0.85,
        domain="reuters.com",
        credibility_tier="reputable",
        published_date="2026-11-03",
    )

    deduped = deduplicate_near_duplicate_results(
        [repost_low, original_reputable, distinct_article],
        similarity_threshold=0.75,
    )
    assert len(deduped) == 2
    assert deduped[0].domain == "caixin.com"
    assert deduped[1].domain == "reuters.com"


# ---------------------------------------------------------------------------
# 3. Multi-Source Search & Vertical Academic Routing (arXiv + Exa)
# ---------------------------------------------------------------------------


def test_arxiv_exa_and_multisource_vertical_routing() -> None:
    assert is_academic_query("FlashAttention-3 transformer paper benchmark")
    assert is_academic_query("大模型量化算法原理 论文 综述")
    assert not is_academic_query("比亚迪 2026 销量")

    sample_atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2601.12345v1</id>
        <published>2026-01-15T12:00:00Z</published>
        <title>Fast Speculative Decoding for Long-Context LLMs</title>
        <summary>We propose tree-structured speculative decoding achieving 3.1x speedup on 128k contexts.</summary>
        <author><name>Alice Zhang</name></author>
        <link title="pdf" href="https://arxiv.org/pdf/2601.12345v1.pdf" type="application/pdf"/>
      </entry>
    </feed>"""

    arxiv_client = httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=sample_atom))
    )
    arxiv = ArxivSearchService(http_client=arxiv_client)

    exa_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Exa Semantic Hit on Speculative Decoding",
                            "url": "https://docs.vllm.ai/speculative-decoding",
                            "highlights": ["vLLM supports Medusa and Eagle speculative decoding."],
                            "publishedDate": "2026-02-10T00:00:00Z",
                            "score": 0.91,
                        }
                    ]
                },
            )
        )
    )
    exa = ExaSearchService(api_key="test-exa-key", http_client=exa_client)

    class _Primary:
        def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            return [
                SearchResult(
                    title="Primary Hit",
                    url="https://www.reuters.com/tech/spec-decoding",
                    snippet="Overview of speculative decoding adoption.",
                    content="Overview of speculative decoding adoption.",
                    score=0.84,
                    domain="reuters.com",
                )
            ]

    multi = MultiSourceSearchService(
        primary=_Primary(),
        supplemental=[("exa", exa, None), ("arxiv", arxiv, is_academic_query)],
    )
    hits = multi.search("speculative decoding LLM paper benchmark", max_results=4)
    domains = {h.domain for h in hits}
    assert "reuters.com" in domains
    assert "vllm.ai" in domains or "docs.vllm.ai" in domains
    assert "arxiv.org" in domains
    arxiv_hit = next(h for h in hits if h.domain == "arxiv.org")
    assert arxiv_hit.url.endswith(".pdf")
    assert arxiv_hit.published_date == "2026-01-15"


# ---------------------------------------------------------------------------
# 4. Remote PDF Fetching, Markdown Extraction, Jina Fallback & Primary Links
# ---------------------------------------------------------------------------


def test_remote_pdf_fetch_markdown_tables_primary_links_and_jina_fallback() -> None:
    pdf_bytes = _make_sample_pdf_bytes(
        "Annual Financial Report FY2026. Total revenue reached $48.5 billion, up 34.2% YoY. "
        "Data center segment generated $39.1 billion with operating margin of 62.4% across enterprise clusters."
    )

    html_with_table_and_links = """
    <html>
      <head><title>Media Coverage of Q4 Report</title><meta name="date" content="2026-03-20"/></head>
      <body>
        <nav><a href="https://twitter.com/share">Tweet</a></nav>
        <article>
          <h1>Media Coverage of Q4 Report</h1>
          <p>According to the official filing released today, enterprise AI demand accelerated sharply across all regions.</p>
          <table>
            <tr><th>Metric</th><th>FY2025</th><th>FY2026</th></tr>
            <tr><td>Revenue</td><td>$36.1B</td><td>$48.5B</td></tr>
          </table>
          <p>Read the <a href="https://ir.example.com/reports/fy2026.pdf">official PDF report</a>
             and the <a href="https://arxiv.org/abs/2603.00001">technical paper</a> for complete details.</p>
        </article>
      </body>
    </html>
    """

    md_text, _title, _date = extract_main_content_from_html(
        html_with_table_and_links, url="https://news.example.org/q4"
    )
    assert "$48.5B" in md_text

    links = extract_primary_source_links(html_with_table_and_links, "https://news.example.org/q4")
    assert "https://ir.example.com/reports/fy2026.pdf" in links
    assert "https://arxiv.org/abs/2603.00001" in links
    assert all("twitter.com" not in u for u in links)

    def primary_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith(".pdf"):
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf_bytes)
        if "spa-wall" in u:
            return httpx.Response(403, text="JS Challenge")
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=html_with_table_and_links,
        )

    def jina_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("https://r.jina.ai/")
        return httpx.Response(
            200,
            text=(
                "Title: SPA Rendered Benchmark\n"
                "Markdown Content:\n"
                "## Benchmark Results\n"
                "Jina Reader extracted full SPA markdown content showing 99.4% accuracy and 18ms latency."
            ),
        )

    primary = TrafilaturaWebFetcher(
        http_client=httpx.Client(transport=httpx.MockTransport(primary_handler)),
        min_valid_chars=60,
        enable_pdf_fetch=True,
    )
    jina = JinaReaderFetcher(
        http_client=httpx.Client(transport=httpx.MockTransport(jina_handler)),
        min_valid_chars=50,
    )
    fetcher = FallbackWebFetcher(primary=primary, fallbacks=[jina])

    pages = fetcher.fetch_many(
        [
            "https://ir.example.com/reports/fy2026.pdf",
            "https://news.example.org/q4",
            "https://app.example.org/spa-wall",
        ]
    )

    pdf_page = pages["https://ir.example.com/reports/fy2026.pdf"]
    assert pdf_page.success is True
    assert pdf_page.extractor == "pdf"
    assert "$48.5 billion" in pdf_page.content
    assert pdf_page.title == "FY2026 Financial Report"
    assert pdf_page.published_date == "2026-03-18"

    html_page = pages["https://news.example.org/q4"]
    assert html_page.success is True
    assert "https://ir.example.com/reports/fy2026.pdf" in html_page.outbound_links

    jina_page = pages["https://app.example.org/spa-wall"]
    assert jina_page.success is True
    assert jina_page.extractor == "jina_reader"
    assert "99.4% accuracy" in jina_page.content


# ---------------------------------------------------------------------------
# 5. End-to-End Subgraph: Concurrent Queries + Primary Link Following
# ---------------------------------------------------------------------------


def test_web_researcher_runs_queries_concurrently_and_follows_primary_links() -> None:
    active_threads = {"current": 0, "peak": 0}
    lock = threading.Lock()

    class _SlowConcurrentSearch:
        def search(
            self,
            query: str,
            max_results: int = 5,
            time_range: str | None = None,
            topic: str = "general",
        ) -> list[SearchResult]:
            with lock:
                active_threads["current"] += 1
                active_threads["peak"] = max(active_threads["peak"], active_threads["current"])
            time.sleep(0.08)
            with lock:
                active_threads["current"] -= 1

            return [
                SearchResult(
                    title=f"Media Summary for {query}",
                    url=f"https://www.reuters.com/article/{abs(hash(query)) % 10000}",
                    snippet=f"Secondary summary referencing the official report for {query}.",
                    content=f"Secondary summary referencing the official report for {query}.",
                    score=0.85,
                    published_date="2026-10-01",
                )
            ]

    class _LinkFollowingFetcher:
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
                if u.endswith(".pdf"):
                    out[u] = FetchedPage(
                        url=u,
                        success=True,
                        title="Official FY2026 Whitepaper PDF",
                        content="Primary official PDF metric: verified throughput is 5120 tok/s at $0.12/1M tokens.",
                        published_date="2026-10-15",
                        extractor="pdf",
                    )
                else:
                    out[u] = FetchedPage(
                        url=u,
                        success=True,
                        content="Secondary media coverage mentioning that full numbers are in the official PDF.",
                        published_date="2026-10-01",
                        extractor="trafilatura",
                        outbound_links=("https://ir.example.com/official-fy2026.pdf",),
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

    class _FakeLLM:
        def __init__(self) -> None:
            self.eval_calls = 0

        def invoke(self, input: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
            parent = self

            class _Runner:
                def invoke(self, messages: Any) -> Any:
                    if schema is WebQueryPlanOutput:
                        return WebQueryPlanOutput(
                            sub_queries=[
                                WebSubQuery(query="query alpha", time_range="month", topic="news"),
                                WebSubQuery(query="query beta", time_range="month", topic="news"),
                                WebSubQuery(query="query gamma", time_range="month", topic="news"),
                            ],
                            reasoning="3 parallel queries",
                        )
                    if schema is WebEvidenceCheckOutput:
                        parent.eval_calls += 1
                        if parent.eval_calls == 1:
                            return WebEvidenceCheckOutput(
                                is_sufficient=False,
                                missing_aspects=["Need primary PDF figures"],
                                contradictions=[],
                                followup_queries=[WebSubQuery(query="official fy2026 pdf numbers")],
                            )
                        return WebEvidenceCheckOutput(is_sufficient=True)
                    if schema is WebDistillOutput:
                        user_msg = messages[-1][1]
                        official_match = re.search(
                            r"\[doc_id=(W\d+)[^\n]*域名=ir\.example\.com", user_msg
                        )
                        assert official_match is not None
                        return WebDistillOutput(
                            key_findings="Verified throughput is 5120 tok/s.",
                            claims=[
                                WebClaimDraft(
                                    doc_id=official_match.group(1),
                                    claim="Verified throughput is 5120 tok/s.",
                                    evidence_text="verified throughput is 5120 tok/s",
                                )
                            ],
                            status="found",
                        )
                    if schema is WebClaimVerificationOutput:
                        return WebClaimVerificationOutput(
                            reviews=[
                                WebClaimReview(
                                    claim_index=0, verdict="supported", source_role="primary"
                                )
                            ]
                        )
                    raise AssertionError(f"Unexpected schema {schema}")

            return _Runner()

    settings = AppSettings()
    settings.search.max_search_hops = 2
    settings.search.search_max_workers = 3
    settings.search.fetch_top_k = 4
    settings.search.enable_primary_link_following = True

    fetcher = _LinkFollowingFetcher()
    services = ServiceContainer(
        settings=settings,
        strong_llm=_FakeLLM(),
        fast_llm=_FakeLLM(),
        search=_SlowConcurrentSearch(),
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
        web_fetcher=fetcher,
    )
    graph = build_web_researcher_subgraph(services)
    result = graph.invoke(
        {
            "task": SubTask(
                task_id="T_OPT",
                agent_type="web",
                query="Official FY2026 throughput metrics",
                section_title="Performance",
            )
        }
    )

    # Confirm queries executed concurrently (peak > 1 thread)
    assert active_threads["peak"] >= 2
    # Confirm hop-2 automatically injected and fetched the primary PDF link discovered in hop-1
    assert "https://ir.example.com/official-fy2026.pdf" in fetcher.fetched_urls
    assert result["research_notes"][0].status == "found"
