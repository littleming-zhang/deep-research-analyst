"""Unit & integration tests for built-in observability, metering, and cost estimation."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from deep_research.core.config import AppSettings, ModelPricing, ObservabilitySettings, ToolPricing
from deep_research.core.observability import (
    ObservabilityCallbackHandler,
    RunMetricsTracker,
    activate_tracker,
    build_run_callbacks,
    extract_token_usage,
    record_fallback,
    record_tool_call,
)
from deep_research.services.interfaces import SearchResult
from deep_research.services.rag import DashScopeEmbeddingProvider, DashScopeReranker
from deep_research.services.search import FallbackSearchService
from deep_research.web.services.run_repository import RunRepository


def test_extract_token_usage_handles_usage_metadata_and_deepseek_cache() -> None:
    msg_v3 = AIMessage(
        content="hello",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 250,
            "total_tokens": 1250,
            "input_token_details": {"cache_read": 600},
        },
        response_metadata={"model_name": "deepseek-chat"},
    )
    res_v3 = LLMResult(generations=[[ChatGeneration(message=msg_v3)]])
    assert extract_token_usage(res_v3) == (1000, 250, 600, "deepseek-chat")

    msg_ds = AIMessage(
        content="world",
        response_metadata={
            "model_name": "deepseek-reasoner",
            "token_usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 500,
                "prompt_cache_hit_tokens": 1500,
            },
        },
    )
    res_ds = LLMResult(generations=[[ChatGeneration(message=msg_ds)]])
    assert extract_token_usage(res_ds) == (2000, 500, 1500, "deepseek-reasoner")


def test_tracker_cost_estimation_and_multi_segment_persistence() -> None:
    obs = ObservabilitySettings(
        currency="CNY",
        model_pricing={
            "deepseek-chat": ModelPricing(
                input_per_1m=2.0, cache_hit_per_1m=0.2, output_per_1m=3.0
            ),
            "default": ModelPricing(input_per_1m=2.0, cache_hit_per_1m=0.2, output_per_1m=3.0),
        },
        tool_pricing=ToolPricing(
            tavily_search=0.04,
            dashscope_embedding_per_1m=0.5,
            dashscope_rerank=0.002,
        ),
    )

    tracker1 = RunMetricsTracker("run_cost", observability=obs)
    with tracker1.track_segment():
        tracker1.record_llm_call(
            node_name="planner",
            model_name="deepseek-chat",
            input_tokens=1_000_000,
            output_tokens=100_000,
            cache_hit_tokens=500_000,
            latency_ms=1200.0,
        )
        tracker1.record_tool_call("search.tavily", duration_ms=350.0, units=1)
        tracker1.record_tool_call("rag.embedding", duration_ms=200.0, units=200_000)
        tracker1.record_tool_call("rag.rerank", duration_ms=100.0, units=10)

    snap1 = tracker1.to_dict()
    # LLM: 0.5M * 2.0 + 0.5M * 0.2 + 0.1M * 3.0 = 1.0 + 0.1 + 0.3 = 1.4
    assert snap1["llm_cost"] == pytest.approx(1.4, rel=1e-6)
    # Tools: tavily 0.04 + embedding (0.2M * 0.5 = 0.1) + rerank 0.002 = 0.142
    assert snap1["tools_cost"] == pytest.approx(0.142, rel=1e-6)
    assert snap1["total_cost"] == pytest.approx(1.542, rel=1e-6)
    assert snap1["cache_hit_rate"] == pytest.approx(0.5, rel=1e-6)
    assert snap1["segments"] == 1

    # Simulate resuming after HITL interrupt by loading from persisted dict
    tracker2 = RunMetricsTracker.from_dict("run_cost", snap1, observability=obs)
    with tracker2.track_segment():
        tracker2.record_llm_call(
            node_name="writer",
            model_name="deepseek-chat",
            input_tokens=500_000,
            output_tokens=100_000,
            cache_hit_tokens=0,
            latency_ms=800.0,
        )

    snap2 = tracker2.to_dict()
    assert snap2["segments"] == 2
    assert snap2["llm"]["calls"] == 2
    assert snap2["llm"]["total_tokens"] == 1_700_000
    assert set(snap2["nodes"].keys()) == {"planner", "writer"}
    # Added LLM cost: 0.5M * 2.0 + 0.1M * 3.0 = 1.3 -> total llm_cost = 2.7
    assert snap2["llm_cost"] == pytest.approx(2.7, rel=1e-6)
    assert snap2["total_cost"] == pytest.approx(2.842, rel=1e-6)


def test_callback_handler_attributes_tokens_and_errors_to_nodes() -> None:
    tracker = RunMetricsTracker("run_cb")
    cb = ObservabilityCallbackHandler(tracker)

    cid1 = uuid4()
    cb.on_chat_model_start(
        serialized={"kwargs": {"model_name": "deepseek-chat"}},
        messages=[[]],
        run_id=cid1,
        metadata={"langgraph_node": "critic"},
    )
    msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 500, "output_tokens": 120, "total_tokens": 620},
        response_metadata={"model_name": "deepseek-chat"},
    )
    cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=cid1)

    cid2 = uuid4()
    cb.on_chat_model_start(
        serialized={"kwargs": {"model_name": "deepseek-chat"}},
        messages=[[]],
        run_id=cid2,
        metadata={"langgraph_node": "writer"},
    )
    cb.on_llm_error(RuntimeError("timeout"), run_id=cid2)

    snap = tracker.to_dict()
    assert snap["llm"]["calls"] == 2
    assert snap["llm"]["errors"] == 1
    assert snap["nodes"]["critic"]["llm_calls"] == 1
    assert snap["nodes"]["critic"]["total_tokens"] == 620
    assert snap["nodes"]["writer"]["llm_calls"] == 1


def test_activate_tracker_propagates_to_worker_threads_and_records_fallbacks() -> None:
    tracker = RunMetricsTracker("run_threads")

    def _worker() -> None:
        record_tool_call("search.ddg", duration_ms=42.0)
        record_fallback("search", from_provider="tavily", to_provider="ddg", reason="quota")

    with activate_tracker(tracker), ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_worker)
        f2 = pool.submit(_worker)
        f1.result()
        f2.result()

    snap = tracker.to_dict()
    assert snap["tools"]["search.ddg"]["calls"] == 2
    assert len(snap["fallbacks"]) == 2
    assert snap["fallbacks"][0]["from_provider"] == "tavily"


def test_service_instrumentation_records_search_fallback_and_dashscope_calls() -> None:
    class _BrokenSearch:
        def search(self, query: str, max_results: int = 5, **kwargs):
            raise RuntimeError("429 Too Many Requests")

    class _BackupSearch:
        def search(self, query: str, max_results: int = 5, **kwargs):
            return [SearchResult(title="ok", url="https://example.com", snippet="s", content="c")]

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [{"index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"total_tokens": 321},
                },
            )
        return httpx.Response(
            200,
            json={"output": {"results": [{"index": 0, "relevance_score": 0.91}]}},
        )

    client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    emb = DashScopeEmbeddingProvider(api_key="k", http_client=client)
    rerank = DashScopeReranker(api_key="k", http_client=client)
    fallback_search = FallbackSearchService(
        [("tavily", _BrokenSearch()), ("ddg", _BackupSearch())]
    )

    tracker = RunMetricsTracker("run_services")
    with activate_tracker(tracker):
        assert len(fallback_search.search("test")) == 1
        assert emb.embed_documents(["hello world"]) == [[0.1, 0.2]]
        assert rerank.rerank("hello", ["doc1"], top_n=1) == [(0, 0.91)]

    snap = tracker.to_dict()
    assert snap["tools"]["rag.embedding"]["calls"] == 1
    assert snap["tools"]["rag.embedding"]["units"] == 321
    assert snap["tools"]["rag.rerank"]["calls"] == 1
    assert len(snap["fallbacks"]) == 1
    assert snap["fallbacks"][0]["service"] == "search"
    assert snap["fallbacks"][0]["to_provider"] == "ddg"


def test_run_repository_migrates_legacy_db_and_persists_metrics(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_runs.db"
    # Create legacy table without metrics_json
    with sqlite3.connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE runs (
                id TEXT PRIMARY KEY, query TEXT NOT NULL, status TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT
            )
            """
        )
        db.execute(
            "INSERT INTO runs VALUES ('run_old', 'legacy q', 'completed', '2026-01-01', '2026-01-01', NULL)"
        )

    repo = RunRepository(db_path)
    assert repo.get("run_old") is not None
    assert repo.get_metrics("run_old") is None

    sample = RunMetricsTracker("run_old").to_dict()
    repo.save_metrics("run_old", sample)
    loaded = repo.get_metrics("run_old")
    assert loaded is not None
    assert loaded["run_id"] == "run_old"


def test_build_run_callbacks_respects_enabled_flag() -> None:
    tracker = RunMetricsTracker("run_flag")
    settings = AppSettings()
    assert len(build_run_callbacks(tracker, settings)) == 1

    settings.observability.enabled = False
    assert build_run_callbacks(tracker, settings) == []
