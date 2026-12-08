"""Lightweight built-in observability, token metering, and cost estimation.

Zero required third-party dependencies beyond LangChain Core:
- `RunMetricsTracker`: thread-safe per-run accumulator supporting multi-segment HITL persistence.
- `ObservabilityCallbackHandler`: LangChain callback capturing per-node LLM calls, tokens,
  DeepSeek prompt cache hits, latency, and estimated cost.
- Context-local helpers (`activate_tracker`, `record_tool_call`, `record_fallback`) for
  non-invasive instrumentation of Search, Web Fetcher, RAG Embedding/Rerank/Vision, and Sandbox.
- Optional Langfuse callback hook when explicitly enabled in settings + `.env`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import monotonic
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from deep_research.core.config import (
    AppSettings,
    ModelPricing,
    ObservabilitySettings,
    ToolPricing,
)

logger = logging.getLogger(__name__)

_MAX_FALLBACK_RECORDS = 50
_CURRENT_TRACKER: ContextVar[RunMetricsTracker | None] = ContextVar(
    "deep_research_active_tracker", default=None
)
_ACTIVE_TRACKERS_LOCK = threading.Lock()
_ACTIVE_TRACKERS: list[RunMetricsTracker] = []


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _round_cost(value: float) -> float:
    return round(float(value), 6)


def _round_ms(value: float) -> float:
    return round(float(value), 1)


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _empty_model_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "errors": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 0,
        "total_tokens": 0,
        "latency_ms": 0.0,
        "cost": 0.0,
    }


def _empty_node_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "errors": 0,
        "duration_ms": 0.0,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_hit_tokens": 0,
        "total_tokens": 0,
        "cost": 0.0,
    }


def _empty_tool_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "errors": 0,
        "units": 0,
        "duration_ms": 0.0,
        "cost": 0.0,
    }


def extract_token_usage(response: LLMResult) -> tuple[int, int, int, str]:
    """Extract `(input_tokens, output_tokens, cache_hit_tokens, model_name)` from LLMResult.

    Supports LangChain v0.3+ `usage_metadata`, OpenAI/DeepSeek `token_usage`, and
    DeepSeek `prompt_cache_hit_tokens` / OpenAI `prompt_tokens_details.cached_tokens`.
    """
    input_tokens = 0
    output_tokens = 0
    cache_hit_tokens = 0
    model_name = ""

    # 1. Inspect message-level usage_metadata & response_metadata (preferred in ChatOpenAI)
    if response.generations:
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                if msg is None:
                    continue
                usage_meta = getattr(msg, "usage_metadata", None)
                if isinstance(usage_meta, dict):
                    input_tokens += _as_int(usage_meta.get("input_tokens"))
                    output_tokens += _as_int(usage_meta.get("output_tokens"))
                    details = usage_meta.get("input_token_details")
                    if isinstance(details, dict):
                        cache_hit_tokens += _as_int(
                            details.get("cache_read") or details.get("cached_tokens")
                        )

                resp_meta = getattr(msg, "response_metadata", None)
                if isinstance(resp_meta, dict):
                    if not model_name:
                        model_name = str(
                            resp_meta.get("model_name") or resp_meta.get("model") or ""
                        ).strip()
                    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
                    if isinstance(token_usage, dict):
                        if input_tokens == 0 and output_tokens == 0:
                            input_tokens += _as_int(
                                token_usage.get("prompt_tokens")
                                or token_usage.get("input_tokens")
                            )
                            output_tokens += _as_int(
                                token_usage.get("completion_tokens")
                                or token_usage.get("output_tokens")
                            )
                        if cache_hit_tokens == 0:
                            prompt_details = token_usage.get("prompt_tokens_details")
                            cached = token_usage.get("prompt_cache_hit_tokens")
                            if cached is None and isinstance(prompt_details, dict):
                                cached = prompt_details.get("cached_tokens")
                            cache_hit_tokens += _as_int(cached)

    # 2. Fallback to llm_output
    llm_output = response.llm_output if isinstance(response.llm_output, dict) else {}
    if not model_name:
        model_name = str(
            llm_output.get("model_name") or llm_output.get("model") or ""
        ).strip()
    if input_tokens == 0 and output_tokens == 0:
        token_usage = llm_output.get("token_usage") or llm_output.get("usage")
        if isinstance(token_usage, dict):
            input_tokens = _as_int(
                token_usage.get("prompt_tokens") or token_usage.get("input_tokens")
            )
            output_tokens = _as_int(
                token_usage.get("completion_tokens") or token_usage.get("output_tokens")
            )
            if cache_hit_tokens == 0:
                prompt_details = token_usage.get("prompt_tokens_details")
                cached = token_usage.get("prompt_cache_hit_tokens")
                if cached is None and isinstance(prompt_details, dict):
                    cached = prompt_details.get("cached_tokens")
                cache_hit_tokens = _as_int(cached)

    cache_hit_tokens = min(cache_hit_tokens, input_tokens)
    return input_tokens, output_tokens, cache_hit_tokens, model_name


class RunMetricsTracker:
    """Thread-safe observability & cost accumulator for a single research run."""

    def __init__(
        self,
        run_id: str,
        observability: ObservabilitySettings | None = None,
        initial: dict[str, Any] | None = None,
    ) -> None:
        self.run_id = run_id
        self.observability = observability or ObservabilitySettings()
        self._lock = threading.Lock()
        self._node_starts: dict[str, tuple[str, float]] = {}

        self.currency: str = self.observability.currency
        self.total_duration_ms: float = 0.0
        self.segments: int = 0
        self.llm_summary: dict[str, Any] = _empty_model_bucket()
        self.by_model: dict[str, dict[str, Any]] = {}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.tools: dict[str, dict[str, Any]] = {}
        self.fallbacks: list[dict[str, Any]] = []
        self.updated_at: str = _utc_now_iso()

        if initial:
            self._load_initial(initial)

    @classmethod
    def from_dict(
        cls,
        run_id: str,
        data: dict[str, Any] | None,
        observability: ObservabilitySettings | None = None,
    ) -> RunMetricsTracker:
        return cls(run_id=run_id, observability=observability, initial=data)

    def _load_initial(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.currency = str(data.get("currency") or self.currency)
        self.total_duration_ms = float(data.get("total_duration_ms") or 0.0)
        self.segments = _as_int(data.get("segments"))

        llm = data.get("llm")
        if isinstance(llm, dict):
            for key in self.llm_summary:
                if key in llm:
                    self.llm_summary[key] = (
                        float(llm[key]) if key in {"latency_ms", "cost"} else _as_int(llm[key])
                    )
            by_model = llm.get("by_model")
            if isinstance(by_model, dict):
                for model, stats in by_model.items():
                    if isinstance(stats, dict):
                        bucket = _empty_model_bucket()
                        for key in bucket:
                            if key in stats:
                                bucket[key] = (
                                    float(stats[key])
                                    if key in {"latency_ms", "cost"}
                                    else _as_int(stats[key])
                                )
                        self.by_model[str(model)] = bucket

        nodes = data.get("nodes")
        if isinstance(nodes, dict):
            for node, stats in nodes.items():
                if isinstance(stats, dict):
                    bucket = _empty_node_bucket()
                    for key in bucket:
                        if key in stats:
                            bucket[key] = (
                                float(stats[key])
                                if key in {"duration_ms", "cost"}
                                else _as_int(stats[key])
                            )
                    self.nodes[str(node)] = bucket

        tools = data.get("tools")
        if isinstance(tools, dict):
            for tool, stats in tools.items():
                if isinstance(stats, dict):
                    bucket = _empty_tool_bucket()
                    for key in bucket:
                        if key in stats:
                            bucket[key] = (
                                float(stats[key])
                                if key in {"duration_ms", "cost"}
                                else _as_int(stats[key])
                            )
                    self.tools[str(tool)] = bucket

        fallbacks = data.get("fallbacks")
        if isinstance(fallbacks, list):
            self.fallbacks = [dict(item) for item in fallbacks[:_MAX_FALLBACK_RECORDS] if isinstance(item, dict)]

    def _resolve_model_pricing(self, model_name: str) -> ModelPricing:
        pricing_map = self.observability.model_pricing
        if model_name in pricing_map:
            return pricing_map[model_name]
        lowered = model_name.lower()
        for key, pricing in pricing_map.items():
            if key != "default" and lowered.startswith(key.lower()):
                return pricing
        return pricing_map.get("default", ModelPricing())

    def _compute_llm_cost(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        cache_hit_tokens: int,
    ) -> float:
        pricing = self._resolve_model_pricing(model_name)
        cache_miss_tokens = max(0, input_tokens - cache_hit_tokens)
        return (
            cache_miss_tokens * pricing.input_per_1m
            + cache_hit_tokens * pricing.cache_hit_per_1m
            + output_tokens * pricing.output_per_1m
        ) / 1_000_000.0

    def _compute_tool_cost(self, tool_name: str, units: int) -> float:
        tp: ToolPricing = self.observability.tool_pricing
        if tool_name == "search.tavily":
            return tp.tavily_search * max(1, units)
        if tool_name == "fetch.tavily_extract":
            return tp.tavily_extract * max(1, units)
        if tool_name == "search.exa":
            return tp.exa_search * max(1, units)
        if tool_name == "fetch.jina":
            return tp.jina_reader * max(1, units)
        if tool_name == "rag.embedding":
            return (tp.dashscope_embedding_per_1m * max(0, units)) / 1_000_000.0
        if tool_name == "rag.rerank":
            return tp.dashscope_rerank
        if tool_name == "rag.vision":
            return tp.dashscope_vision * max(1, units)
        return 0.0

    @contextmanager
    def track_segment(self) -> Iterator[None]:
        """Measure active execution time of one graph run/resume segment."""
        started = monotonic()
        try:
            yield
        finally:
            elapsed_ms = (monotonic() - started) * 1000.0
            with self._lock:
                self.total_duration_ms += elapsed_ms
                self.segments += 1
                self.updated_at = _utc_now_iso()

    def start_node(self, task_id: str, node_name: str) -> None:
        with self._lock:
            self._node_starts[task_id] = (node_name, monotonic())

    def finish_node(
        self, task_id: str, *, node_name: str = "", error: bool = False
    ) -> float | None:
        with self._lock:
            started = self._node_starts.pop(task_id, None)
            if started is None:
                if not node_name:
                    return None
                resolved_name = node_name
                elapsed_ms = 0.0
            else:
                resolved_name = node_name or started[0]
                elapsed_ms = (monotonic() - started[1]) * 1000.0

            bucket = self.nodes.setdefault(resolved_name, _empty_node_bucket())
            bucket["calls"] += 1
            if error:
                bucket["errors"] += 1
            bucket["duration_ms"] += elapsed_ms
            self.updated_at = _utc_now_iso()
            return _round_ms(elapsed_ms)

    def record_node_execution(
        self, node_name: str, duration_ms: float, *, error: bool = False
    ) -> None:
        with self._lock:
            bucket = self.nodes.setdefault(node_name, _empty_node_bucket())
            bucket["calls"] += 1
            if error:
                bucket["errors"] += 1
            bucket["duration_ms"] += max(0.0, duration_ms)
            self.updated_at = _utc_now_iso()

    def record_llm_call(
        self,
        *,
        node_name: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        cache_hit_tokens: int = 0,
        latency_ms: float = 0.0,
        error: bool = False,
    ) -> None:
        clean_node = (node_name or "unknown").strip() or "unknown"
        clean_model = (model_name or "unknown").strip() or "unknown"
        in_tok = max(0, input_tokens)
        out_tok = max(0, output_tokens)
        hit_tok = min(max(0, cache_hit_tokens), in_tok)
        miss_tok = max(0, in_tok - hit_tok)
        total_tok = in_tok + out_tok
        cost = self._compute_llm_cost(clean_model, in_tok, out_tok, hit_tok)

        with self._lock:
            for target in (
                self.llm_summary,
                self.by_model.setdefault(clean_model, _empty_model_bucket()),
            ):
                target["calls"] += 1
                if error:
                    target["errors"] += 1
                target["input_tokens"] += in_tok
                target["output_tokens"] += out_tok
                target["cache_hit_tokens"] += hit_tok
                target["cache_miss_tokens"] += miss_tok
                target["total_tokens"] += total_tok
                target["latency_ms"] += max(0.0, latency_ms)
                target["cost"] += cost

            node_bucket = self.nodes.setdefault(clean_node, _empty_node_bucket())
            node_bucket["llm_calls"] += 1
            node_bucket["input_tokens"] += in_tok
            node_bucket["output_tokens"] += out_tok
            node_bucket["cache_hit_tokens"] += hit_tok
            node_bucket["total_tokens"] += total_tok
            node_bucket["cost"] += cost
            self.updated_at = _utc_now_iso()

    def record_tool_call(
        self,
        tool_name: str,
        *,
        duration_ms: float = 0.0,
        units: int = 1,
        error: bool = False,
    ) -> None:
        cost = 0.0 if error else self._compute_tool_cost(tool_name, units)
        with self._lock:
            bucket = self.tools.setdefault(tool_name, _empty_tool_bucket())
            bucket["calls"] += 1
            if error:
                bucket["errors"] += 1
            bucket["units"] += max(0, units)
            bucket["duration_ms"] += max(0.0, duration_ms)
            bucket["cost"] += cost
            self.updated_at = _utc_now_iso()

    def record_fallback(
        self,
        service: str,
        *,
        from_provider: str,
        to_provider: str,
        reason: str = "",
    ) -> None:
        with self._lock:
            if len(self.fallbacks) < _MAX_FALLBACK_RECORDS:
                self.fallbacks.append(
                    {
                        "service": service,
                        "from_provider": from_provider,
                        "to_provider": to_provider,
                        "reason": reason[:200],
                        "timestamp": _utc_now_iso(),
                    }
                )
            self.updated_at = _utc_now_iso()

    @property
    def callback_handler(self) -> ObservabilityCallbackHandler:
        return ObservabilityCallbackHandler(self)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            llm_cost = float(self.llm_summary["cost"])
            tools_cost = sum(float(item["cost"]) for item in self.tools.values())
            total_cost = llm_cost + tools_cost

            input_tok = int(self.llm_summary["input_tokens"])
            hit_tok = int(self.llm_summary["cache_hit_tokens"])
            cache_hit_rate = round(hit_tok / input_tok, 4) if input_tok > 0 else 0.0

            by_model_out = {
                model: {
                    **stats,
                    "latency_ms": _round_ms(stats["latency_ms"]),
                    "cost": _round_cost(stats["cost"]),
                }
                for model, stats in sorted(self.by_model.items())
            }
            nodes_out = {
                node: {
                    **stats,
                    "duration_ms": _round_ms(stats["duration_ms"]),
                    "cost": _round_cost(stats["cost"]),
                }
                for node, stats in sorted(
                    self.nodes.items(),
                    key=lambda pair: (-float(pair[1]["duration_ms"]), pair[0]),
                )
            }
            tools_out = {
                tool: {
                    **stats,
                    "duration_ms": _round_ms(stats["duration_ms"]),
                    "cost": _round_cost(stats["cost"]),
                }
                for tool, stats in sorted(self.tools.items())
            }
            tool_calls_total = sum(int(item["calls"]) for item in self.tools.values())

            return {
                "run_id": self.run_id,
                "currency": self.currency,
                "segments": self.segments,
                "total_duration_ms": _round_ms(self.total_duration_ms),
                "total_cost": _round_cost(total_cost),
                "llm_cost": _round_cost(llm_cost),
                "tools_cost": _round_cost(tools_cost),
                "tool_calls_total": tool_calls_total,
                "cache_hit_rate": cache_hit_rate,
                "llm": {
                    **self.llm_summary,
                    "latency_ms": _round_ms(self.llm_summary["latency_ms"]),
                    "cost": _round_cost(llm_cost),
                    "by_model": by_model_out,
                },
                "nodes": nodes_out,
                "tools": tools_out,
                "fallbacks": list(self.fallbacks),
                "updated_at": self.updated_at,
            }


class ObservabilityCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler feeding LLM token/cost/latency metrics into RunMetricsTracker."""

    def __init__(self, tracker: RunMetricsTracker) -> None:
        super().__init__()
        self.tracker = tracker
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[float, str, str]] = {}

    @staticmethod
    def _resolve_model(
        serialized: dict[str, Any] | None,
        invocation_params: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        for source in (invocation_params, metadata):
            if isinstance(source, dict):
                val = (
                    source.get("model_name")
                    or source.get("model")
                    or source.get("ls_model_name")
                )
                if val:
                    return str(val)
        if isinstance(serialized, dict):
            kwargs = serialized.get("kwargs")
            if isinstance(kwargs, dict):
                val = kwargs.get("model_name") or kwargs.get("model")
                if val:
                    return str(val)
            name = serialized.get("name")
            if name:
                return str(name)
        return "unknown"

    @staticmethod
    def _resolve_node(metadata: dict[str, Any] | None) -> str:
        if isinstance(metadata, dict) and metadata.get("langgraph_node"):
            return str(metadata["langgraph_node"])
        return "unknown"

    def _mark_start(
        self,
        run_id: UUID,
        serialized: dict[str, Any] | None,
        kwargs: dict[str, Any],
    ) -> None:
        metadata = kwargs.get("metadata") if isinstance(kwargs, dict) else None
        invocation_params = kwargs.get("invocation_params") if isinstance(kwargs, dict) else None
        node_name = self._resolve_node(metadata)
        model_name = self._resolve_model(serialized, invocation_params, metadata)
        with self._lock:
            self._pending[str(run_id)] = (monotonic(), node_name, model_name)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        self._mark_start(run_id, serialized, kwargs)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> Any:
        self._mark_start(run_id, serialized, kwargs)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> Any:
        with self._lock:
            started = self._pending.pop(str(run_id), None)
        latency_ms = (monotonic() - started[0]) * 1000.0 if started else 0.0
        node_name = started[1] if started else "unknown"
        fallback_model = started[2] if started else "unknown"

        in_tok, out_tok, hit_tok, detected_model = extract_token_usage(response)
        self.tracker.record_llm_call(
            node_name=node_name,
            model_name=detected_model or fallback_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_hit_tokens=hit_tok,
            latency_ms=latency_ms,
            error=False,
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> Any:
        with self._lock:
            started = self._pending.pop(str(run_id), None)
        latency_ms = (monotonic() - started[0]) * 1000.0 if started else 0.0
        node_name = started[1] if started else "unknown"
        model_name = started[2] if started else "unknown"
        self.tracker.record_llm_call(
            node_name=node_name,
            model_name=model_name,
            input_tokens=0,
            output_tokens=0,
            cache_hit_tokens=0,
            latency_ms=latency_ms,
            error=True,
        )


@contextmanager
def activate_tracker(tracker: RunMetricsTracker | None) -> Iterator[RunMetricsTracker | None]:
    """Bind `tracker` to the current context (with single-run fallback for worker threads)."""
    if tracker is None:
        yield None
        return

    token = _CURRENT_TRACKER.set(tracker)
    with _ACTIVE_TRACKERS_LOCK:
        _ACTIVE_TRACKERS.append(tracker)
    try:
        yield tracker
    finally:
        _CURRENT_TRACKER.reset(token)
        with _ACTIVE_TRACKERS_LOCK:
            try:
                _ACTIVE_TRACKERS.remove(tracker)
            except ValueError:
                pass


def get_active_tracker() -> RunMetricsTracker | None:
    """Return the active tracker for the current context or lone active worker run."""
    tracker = _CURRENT_TRACKER.get()
    if tracker is not None:
        return tracker
    with _ACTIVE_TRACKERS_LOCK:
        if len(_ACTIVE_TRACKERS) == 1:
            return _ACTIVE_TRACKERS[0]
    return None


def record_tool_call(
    tool_name: str,
    *,
    duration_ms: float = 0.0,
    units: int = 1,
    error: bool = False,
) -> None:
    """Record an external API or sandbox tool call on the active tracker (no-op if inactive)."""
    tracker = get_active_tracker()
    if tracker is not None:
        tracker.record_tool_call(tool_name, duration_ms=duration_ms, units=units, error=error)


def record_fallback(
    service: str,
    *,
    from_provider: str,
    to_provider: str,
    reason: str = "",
) -> None:
    """Record a silent provider fallback/degradation event on the active tracker."""
    tracker = get_active_tracker()
    if tracker is not None:
        tracker.record_fallback(
            service,
            from_provider=from_provider,
            to_provider=to_provider,
            reason=reason,
        )


def build_run_callbacks(
    tracker: RunMetricsTracker | None,
    settings: AppSettings | None = None,
) -> list[Any]:
    """Assemble LangChain callbacks: built-in metering + optional Langfuse export."""
    callbacks: list[Any] = []
    obs = settings.observability if settings is not None else ObservabilitySettings()
    if tracker is not None and obs.enabled:
        callbacks.append(tracker.callback_handler)

    if settings is not None and obs.enable_langfuse:
        pub = settings.env.langfuse_public_key.strip()
        sec = settings.env.langfuse_secret_key.strip()
        if pub and sec:
            try:
                from langfuse.callback import CallbackHandler as LangfuseCallbackHandler

                callbacks.append(
                    LangfuseCallbackHandler(
                        public_key=pub,
                        secret_key=sec,
                        host=settings.env.langfuse_host,
                        session_id=tracker.run_id if tracker else None,
                    )
                )
            except ImportError:
                logger.warning(
                    "已开启 observability.enable_langfuse，但未安装 langfuse 包，已自动跳过外部导出。"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("初始化 Langfuse CallbackHandler 失败，已跳过外部导出: %s", exc)
    return callbacks
