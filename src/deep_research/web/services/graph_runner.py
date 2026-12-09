"""Translate LangGraph execution into small, stable UI events."""

from __future__ import annotations

from collections.abc import Callable
from time import monotonic
from typing import Any

from langgraph.types import Command

from deep_research.core.config import AppSettings
from deep_research.core.observability import (
    RunMetricsTracker,
    activate_tracker,
    build_run_callbacks,
)

Emit = Callable[[str, dict], None]


class RunCancelledError(RuntimeError):
    """Raised when a running research task is cooperatively cancelled by the user."""


class GraphRunner:
    def __init__(self, graph: Any, settings: AppSettings | None = None) -> None:
        self.graph = graph
        self.settings = settings

    @staticmethod
    def config(run_id: str) -> dict:
        return {"configurable": {"thread_id": run_id}}

    def snapshot(self, run_id: str) -> Any:
        return self.graph.get_state(self.config(run_id))

    @staticmethod
    def interrupt_payload(snapshot: Any) -> dict | None:
        for task in snapshot.tasks:
            if task.interrupts:
                value = task.interrupts[0].value
                return (
                    value if isinstance(value, dict) else {"type": "unknown", "message": str(value)}
                )
        return None

    @staticmethod
    def _summary(update: dict) -> str:
        if update.get("ops_snapshot"):
            anoms = len(update["ops_snapshot"].get("anomalies", []))
            kpis = len(update["ops_snapshot"].get("executive_kpis", []))
            return f"确定性经分算账完成：{kpis} 项指标与 {anoms} 条异常穿透"
        if "uploaded_files" in update:
            return f"已检查 {len(update['uploaded_files'])} 个文件"
        if "report_outline" in update:
            return f"生成 {len(update['report_outline'])} 个报告章节"
        if "research_notes" in update:
            return f"整理 {len(update['research_notes'])} 条证据"
        if "critic_review" in update:
            review = update["critic_review"]
            return "证据审查通过" if review and review.passed else "发现待补查内容"
        if "draft_report" in update:
            return "报告草稿已生成"
        if update.get("needs_rewrite"):
            count = len(update.get("citation_errors", []))
            return f"发现 {count} 处引用或图表问题，已给出审稿意见打回修订"
        if "final_report" in update:
            errors = update.get("citation_errors", [])
            return "引用与图表校验通过" if not errors else f"校验完成（仍有 {len(errors)} 条提示）"
        if "run_errors" in update:
            return "执行中有一项需要留意"
        return "已完成"

    def execute(
        self,
        run_id: str,
        value: dict | Command,
        emit: Emit,
        *,
        initial_metrics: dict[str, Any] | None = None,
        on_metrics: Callable[[dict[str, Any]], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[dict | None, dict]:
        observability = self.settings.observability if self.settings is not None else None
        tracker = RunMetricsTracker.from_dict(run_id, initial_metrics, observability=observability)
        callbacks = build_run_callbacks(tracker, self.settings)
        run_config: dict[str, Any] = dict(self.config(run_id))
        if callbacks:
            run_config["callbacks"] = callbacks

        pending_text = ""
        last_text_event = monotonic()
        try:
            if should_cancel and should_cancel():
                raise RunCancelledError("用户已取消本次研究")
            with activate_tracker(tracker), tracker.track_segment():
                for part in self.graph.stream(
                    value,
                    config=run_config,
                    stream_mode=["tasks", "updates", "messages"],
                    subgraphs=True,
                    version="v2",
                ):
                    if should_cancel and should_cancel():
                        raise RunCancelledError("用户已取消本次研究")
                    kind = part["type"]
                    data = part["data"]
                    namespace = [str(item).split(":", 1)[0] for item in part.get("ns", ())]
                    if kind == "tasks":
                        event: dict[str, Any] = {
                            "task_id": data["id"],
                            "node": data["name"],
                            "namespace": namespace,
                        }
                        if "result" in data or "error" in data:
                            if data["name"] == "writer" and pending_text:
                                emit("report.delta", {"text": pending_text})
                                pending_text = ""
                            has_error = bool(data.get("error"))
                            duration_ms = tracker.finish_node(
                                str(data["id"]), node_name=str(data["name"]), error=has_error
                            )
                            if duration_ms is not None:
                                event["duration_ms"] = duration_ms
                            event["error"] = str(data["error"]) if has_error else None
                            emit("node.failed" if has_error else "node.completed", event)
                        else:
                            tracker.start_node(str(data["id"]), str(data["name"]))
                            emit("node.started", event)
                    elif kind == "updates":
                        for name, update in data.items():
                            if name != "__interrupt__" and isinstance(update, dict):
                                emit(
                                    "node.output",
                                    {
                                        "node": name,
                                        "namespace": namespace,
                                        "summary": self._summary(update),
                                    },
                                )
                    elif kind == "messages":
                        chunk, metadata = data
                        if metadata.get("langgraph_node") != "writer":
                            continue
                        content = getattr(chunk, "content", "")
                        if isinstance(content, str) and content:
                            pending_text += content
                            if len(pending_text) >= 80 or monotonic() - last_text_event >= 0.15:
                                emit("report.delta", {"text": pending_text})
                                pending_text = ""
                                last_text_event = monotonic()

                if pending_text:
                    emit("report.delta", {"text": pending_text})
        finally:
            if on_metrics is not None:
                on_metrics(tracker.to_dict())

        snapshot = self.snapshot(run_id)
        return self.interrupt_payload(snapshot), snapshot.values
