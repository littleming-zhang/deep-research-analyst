"""Run lifecycle, global file library, and HITL coordination; HTTP routes never touch LangGraph."""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.types import Command

from deep_research.core.observability import RunMetricsTracker
from deep_research.graph.nodes.planner import validate_edited_plan
from deep_research.services.interfaces import RAGService
from deep_research.web.contracts import ResumeRequest, RunOptions
from deep_research.web.services.event_log import EventLog
from deep_research.web.services.graph_runner import GraphRunner, RunCancelledError
from deep_research.web.services.run_repository import ACTIVE_RUN_STATUSES, RunRepository
from deep_research.web.services.upload_store import UploadStore

_INDEXABLE_FILE_TYPES = frozenset({"pdf", "markdown", "text"})


class FileConflictError(ValueError):
    """Raised when a library file cannot be deleted without force confirmation or while active."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        requires_force: bool,
        references: list[dict[str, Any]],
        active_run_count: int,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.requires_force = requires_force
        self.references = references
        self.active_run_count = active_run_count

    def to_payload(self) -> dict[str, Any]:
        return {
            "detail": str(self),
            "code": self.code,
            "requires_force": self.requires_force,
            "run_count": len(self.references),
            "active_run_count": self.active_run_count,
            "runs": [
                {
                    "run_id": ref["run_id"],
                    "query": ref["query"],
                    "status": ref["status"],
                }
                for ref in self.references
            ],
        }


class RunService:
    def __init__(
        self,
        repository: RunRepository,
        events: EventLog,
        uploads: UploadStore,
        runner: GraphRunner,
        rag: RAGService | None = None,
    ) -> None:
        self.repository = repository
        self.events = events
        self.uploads = uploads
        self.runner = runner
        self.rag = rag
        # Existing RAG service is shared; execute one graph segment at a time.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="research")
        self._lock = threading.Lock()
        self._uploading: set[str] = set()
        self._cancel_events: dict[str, threading.Event] = {}
        self._cancelled_runs: set[str] = set()

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _clean_options(options: RunOptions | dict[str, Any] | None) -> dict[str, Any]:
        if options is None:
            return {}
        raw = options.model_dump(exclude_none=True) if isinstance(options, RunOptions) else options
        return {k: v for k, v in raw.items() if v is not None}

    def create(self, query: str, options: RunOptions | dict[str, Any] | None = None) -> dict:
        run_id = f"run_{uuid4().hex[:12]}"
        clean_options = self._clean_options(options)
        self.repository.create(run_id, query.strip(), options=clean_options or None)
        self._emit(run_id, "run.created", {"status": "draft"})
        return self.snapshot(run_id)

    def require(self, run_id: str) -> dict:
        row = self.repository.get(run_id)
        if row is None:
            raise KeyError("任务不存在")
        return row

    def _emit(self, run_id: str, name: str, payload: dict) -> None:
        self.events.append(run_id, name, payload)

    def _is_indexed(self, item: dict) -> bool:
        if item.get("file_type") not in _INDEXABLE_FILE_TYPES:
            return False
        checker = getattr(self.rag, "is_file_indexed", None)
        if not callable(checker):
            return False
        return bool(checker(item["file_id"]))

    def _public_library_file(self, item: dict, *, deduplicated: bool | None = None) -> dict:
        payload: dict[str, Any] = {
            "file_id": item["file_id"],
            "content_hash": item["content_hash"],
            "filename": item["filename"],
            "file_type": item["file_type"],
            "size": item["size"],
            "created_at": item["created_at"],
            "run_count": int(item.get("run_count", 0)),
            "active_run_count": int(item.get("active_run_count", 0)),
            "indexed": self._is_indexed(item),
        }
        if deduplicated is not None:
            payload["deduplicated"] = deduplicated
        return payload

    def snapshot(self, run_id: str) -> dict:
        row = self.require(run_id)
        result: dict[str, Any] = {
            **row,
            "files": [
                {key: item[key] for key in ("file_id", "filename", "file_type", "size")}
                for item in self.repository.files(run_id)
            ],
            "metrics": self.repository.get_metrics(run_id),
        }
        if row["status"] != "draft":
            state = self.runner.snapshot(run_id)
            values = state.values
            report_override = self.repository.get_report_override(run_id)
            outline_sections = [
                sec.model_dump() if hasattr(sec, "model_dump") else sec
                for sec in values.get("outline_sections", [])
            ]
            result.update(
                {
                    "interrupt": self.runner.interrupt_payload(state),
                    "report_outline": values.get("report_outline", []),
                    "outline_sections": outline_sections,
                    "plan_tasks": [task.model_dump() for task in values.get("plan_tasks", [])],
                    "research_notes": [
                        note.model_dump() for note in values.get("research_notes", [])
                    ],
                    "report": report_override or values.get("final_report", ""),
                    "citation_errors": values.get("citation_errors", []),
                    "verification_findings": values.get("verification_findings", []),
                    "ops_snapshot": values.get("ops_snapshot"),
                    "bp_offline_notes": values.get("bp_offline_notes") or "",
                }
            )
        else:
            result.update(
                {
                    "interrupt": None,
                    "report_outline": [],
                    "outline_sections": [],
                    "plan_tasks": [],
                    "research_notes": [],
                    "report": "",
                    "citation_errors": [],
                    "verification_findings": [],
                    "ops_snapshot": None,
                    "bp_offline_notes": "",
                }
            )
        return result

    def list(self) -> list[dict]:
        return self.repository.list()

    def metrics(self, run_id: str) -> dict:
        self.require(run_id)
        stored = self.repository.get_metrics(run_id)
        if stored is not None:
            return stored
        observability = (
            self.runner.settings.observability if self.runner.settings is not None else None
        )
        return RunMetricsTracker(run_id, observability=observability).to_dict()

    def update_query(
        self,
        run_id: str,
        query: str,
        options: RunOptions | dict[str, Any] | None = None,
    ) -> dict:
        with self._lock:
            if self.require(run_id)["status"] != "draft":
                raise ValueError("只能在开始研究前修改问题")
            clean_options = self._clean_options(options) if options is not None else None
            self.repository.set_query(run_id, query.strip(), options=clean_options)
        return self.snapshot(run_id)

    def delete(self, run_id: str) -> None:
        """Delete a run record and its UI event log without removing shared library files."""
        with self._lock:
            row = self.require(run_id)
            if row["status"] in {"queued", "running"}:
                raise ValueError("运行中的任务无法删除，请先取消任务")
            self.repository.delete(run_id)
            self._cancelled_runs.discard(run_id)
            self._cancel_events.pop(run_id, None)
        self.events.delete(run_id)

    def cancel(self, run_id: str) -> dict:
        """Cancel a queued, running, or HITL-waiting research run."""
        emit_cancelled = False
        message = "用户已取消本次研究"
        with self._lock:
            row = self.require(run_id)
            status = row["status"]
            if status in {"completed", "failed", "cancelled"}:
                raise ValueError("该任务已结束，无需取消")
            if status == "draft":
                raise ValueError("草稿任务尚未开始，可直接删除")
            self._cancelled_runs.add(run_id)
            cancel_event = self._cancel_events.get(run_id)
            if cancel_event is not None:
                cancel_event.set()
            if status in {"queued", "waiting_clarification", "waiting_plan"}:
                self.repository.set_status(run_id, "cancelled", message)
                emit_cancelled = True
            else:
                # Cooperative cancellation for actively executing graph segments
                self.repository.set_status(run_id, "cancelled", message)
                emit_cancelled = True
        if emit_cancelled:
            self._emit(run_id, "run.cancelled", {"status": "cancelled", "message": message})
        return self.snapshot(run_id)

    def retry(self, run_id: str, *, auto_start: bool = True) -> dict:
        """Clone an existing run (query, options, and still-existing files) into a fresh run."""
        with self._lock:
            source = self.require(run_id)
            source_files = self.repository.files(run_id)
            valid_file_ids = [
                item["file_id"] for item in source_files if Path(item["path"]).is_file()
            ]
        created = self.create(source["query"], options=source.get("options") or None)
        new_id = created["id"]
        if valid_file_ids:
            self.attach_files(new_id, valid_file_ids)
        if auto_start:
            self.start(new_id)
        return self.snapshot(new_id)

    # ------------------------------------------------------------------
    # Global File Library & Cross-Run Reuse
    # ------------------------------------------------------------------

    def list_library_files(self) -> list[dict]:
        return [self._public_library_file(item) for item in self.repository.list_files()]

    async def upload_library_file(
        self, filename: str, read: Callable[[int], Awaitable[bytes]]
    ) -> dict:
        saved = await self.uploads.save_library_file(filename, read)
        with self._lock:
            stored, created = self.repository.upsert_file(saved)
            refs = self.repository.file_references(stored["file_id"])
            active_count = sum(1 for r in refs if r["status"] in ACTIVE_RUN_STATUSES)
            stored_with_counts = {
                **stored,
                "run_count": len(refs),
                "active_run_count": active_count,
            }
        return self._public_library_file(stored_with_counts, deduplicated=not created)

    async def add_file(
        self, run_id: str, filename: str, read: Callable[[int], Awaitable[bytes]]
    ) -> dict:
        with self._lock:
            if self.require(run_id)["status"] != "draft":
                raise ValueError("只能在开始研究前修改文件")
            if run_id in self._uploading:
                raise ValueError("当前有文件正在上传，请稍后重试")
            self._uploading.add(run_id)
        try:
            saved = await self.uploads.save_library_file(filename, read)
            with self._lock:
                stored, created = self.repository.upsert_file(saved)
                self.repository.attach_file(run_id, stored["file_id"])
        finally:
            with self._lock:
                self._uploading.discard(run_id)
        self._emit(
            run_id,
            "file.added",
            {
                "file_id": stored["file_id"],
                "filename": stored["filename"],
                "deduplicated": not created,
            },
        )
        return {
            "file_id": stored["file_id"],
            "filename": stored["filename"],
            "file_type": stored["file_type"],
            "size": stored["size"],
            "deduplicated": not created,
        }

    def attach_files(self, run_id: str, file_ids: list[str]) -> list[dict]:
        unique_ids = list(dict.fromkeys(fid.strip() for fid in file_ids if fid and fid.strip()))
        if not unique_ids:
            raise ValueError("请至少选择一份资料")
        attached: list[dict] = []
        with self._lock:
            if self.require(run_id)["status"] != "draft":
                raise ValueError("只能在开始研究前修改文件")
            for fid in unique_ids:
                item = self.repository.get_file(fid)
                if item is None:
                    raise KeyError(f"文件不存在：{fid}")
                if not Path(item["path"]).is_file():
                    raise ValueError(f"文件已从磁盘丢失，请重新上传：{item['filename']}")
            for fid in unique_ids:
                attached.append(self.repository.attach_file(run_id, fid))
        for item in attached:
            self._emit(
                run_id,
                "file.added",
                {"file_id": item["file_id"], "filename": item["filename"], "reused": True},
            )
        return [
            {key: item[key] for key in ("file_id", "filename", "file_type", "size")}
            for item in self.repository.files(run_id)
        ]

    def remove_file(self, run_id: str, file_id: str) -> None:
        """Detach a file from a draft run without deleting the shared library file or vectors."""
        with self._lock:
            if self.require(run_id)["status"] != "draft":
                raise ValueError("只能在开始研究前修改文件")
            item = self.repository.detach_file(run_id, file_id)
        if item is None:
            raise KeyError("文件不存在")
        self._emit(run_id, "file.removed", {"file_id": file_id})

    def delete_library_file(self, file_id: str, *, force: bool = False) -> dict:
        """Permanently delete a file from the library, disk, and RAG index."""
        with self._lock:
            item = self.repository.get_file(file_id)
            if item is None:
                raise KeyError("文件不存在")
            refs = self.repository.file_references(file_id)
            active_refs = [r for r in refs if r["status"] in ACTIVE_RUN_STATUSES]
            if active_refs:
                raise FileConflictError(
                    f"该资料正被 {len(active_refs)} 个进行中的研究任务使用，无法删除。",
                    code="file_in_active_run",
                    requires_force=False,
                    references=active_refs,
                    active_run_count=len(active_refs),
                )
            if refs and not force:
                raise FileConflictError(
                    f"该资料正被 {len(refs)} 个研究记录引用，删除将清理本地文件与向量索引（已生成报告不受影响）。请确认后强制删除。",
                    code="file_referenced",
                    requires_force=True,
                    references=refs,
                    active_run_count=0,
                )
            self.repository.delete_library_file(file_id)

        deleted_chunks = 0
        delete_fn = getattr(self.rag, "delete_files", None)
        if callable(delete_fn):
            deleted_chunks = int(delete_fn([file_id]))
        Path(item["path"]).unlink(missing_ok=True)
        return {
            "file_id": file_id,
            "deleted_chunks": deleted_chunks,
            "detached_runs": len(refs),
        }

    # ------------------------------------------------------------------
    # Run Execution & HITL Resume
    # ------------------------------------------------------------------

    def start(self, run_id: str) -> None:
        with self._lock:
            row = self.require(run_id)
            if row["status"] != "draft":
                raise ValueError("任务已经开始")
            if run_id in self._uploading:
                raise ValueError("请等待文件上传完成")
            attached_items = self.repository.files(run_id)
            for item in attached_items:
                if not Path(item["path"]).is_file():
                    raise ValueError(f"关联资料已不存在，请重新上传：{item['filename']}")
            files = [self.uploads.to_file_meta(item) for item in attached_items]
            options = row.get("options") or {}
            initial_state: dict[str, Any] = {
                "user_query": row["query"],
                "raw_file_paths": [file.file_path for file in files],
                "uploaded_files": files,
            }
            for key in (
                "enable_clarifier",
                "enable_plan_approval",
                "max_revisions",
                "report_language",
                "workflow_mode",
                "biz_playbook",
                "domain_id",
                "analysis_quarter",
            ):
                if options.get(key) is not None:
                    initial_state[key] = options[key]
            self._cancelled_runs.discard(run_id)
            self._cancel_events[run_id] = threading.Event()
            self.repository.set_status(run_id, "queued")
            self._emit(run_id, "run.queued", {"status": "queued"})
            self._executor.submit(self._execute, run_id, initial_state)

    def resume(self, run_id: str, request: ResumeRequest) -> None:
        with self._lock:
            row = self.require(run_id)
            expected = {
                "waiting_clarification": "clarification",
                "waiting_plan": "plan_approval",
            }.get(row["status"])
            if expected != request.kind:
                raise ValueError("当前任务没有等待这一步确认")
            value = request.graph_value()
            if (
                request.kind == "plan_approval"
                and isinstance(value, dict)
                and value["approved"]
                and (
                    value.get("outline_sections") is not None
                    or value.get("report_outline") is not None
                    or value.get("plan_tasks") is not None
                )
            ):
                validate_edited_plan(self.runner.snapshot(run_id).values, value)
            self._cancelled_runs.discard(run_id)
            self._cancel_events[run_id] = threading.Event()
            self.repository.set_status(run_id, "queued")
            self._emit(run_id, "run.queued", {"status": "queued"})
            self._executor.submit(self._execute, run_id, Command(resume=value))

    def _execute(self, run_id: str, value: dict | Command) -> None:
        with self._lock:
            if run_id in self._cancelled_runs:
                self._cancel_events.pop(run_id, None)
                return
            cancel_event = self._cancel_events.setdefault(run_id, threading.Event())
        self.repository.set_status(run_id, "running")
        self._emit(run_id, "run.started", {"status": "running"})
        initial_metrics = self.repository.get_metrics(run_id)
        latest_metrics: dict[str, Any] | None = None

        def _save_metrics(snapshot_metrics: dict[str, Any]) -> None:
            nonlocal latest_metrics
            latest_metrics = snapshot_metrics
            self.repository.save_metrics(run_id, snapshot_metrics)

        try:
            interrupt, state = self.runner.execute(
                run_id,
                value,
                lambda name, data: self._emit(run_id, name, data),
                initial_metrics=initial_metrics,
                on_metrics=_save_metrics,
                should_cancel=cancel_event.is_set,
            )
            with self._lock:
                if run_id in self._cancelled_runs or cancel_event.is_set():
                    return
            if latest_metrics is not None:
                self._emit(
                    run_id,
                    "metrics.updated",
                    {
                        "total_duration_ms": latest_metrics.get("total_duration_ms", 0.0),
                        "total_cost": latest_metrics.get("total_cost", 0.0),
                        "total_tokens": (latest_metrics.get("llm") or {}).get("total_tokens", 0),
                    },
                )
            if interrupt:
                status = (
                    "waiting_clarification"
                    if interrupt.get("type") == "clarification"
                    else "waiting_plan"
                )
                self.repository.set_status(run_id, status)
                self._emit(run_id, "hitl.requested", {"status": status, "interrupt": interrupt})
            else:
                self.repository.set_status(run_id, "completed")
                self._emit(
                    run_id,
                    "run.completed",
                    {
                        "status": "completed",
                        "has_report": bool(state.get("final_report")),
                    },
                )
        except RunCancelledError as exc:
            message = str(exc) or "用户已取消本次研究"
            current = self.repository.get(run_id)
            if current is not None and current["status"] != "cancelled":
                self.repository.set_status(run_id, "cancelled", message)
                self._emit(run_id, "run.cancelled", {"status": "cancelled", "message": message})
        except Exception as exc:  # noqa: BLE001 - persist any graph failure for the UI.
            with self._lock:
                if run_id in self._cancelled_runs or cancel_event.is_set():
                    return
            message = str(exc)[:1000]
            self.repository.set_status(run_id, "failed", message)
            self._emit(run_id, "run.failed", {"status": "failed", "message": message})
        finally:
            with self._lock:
                self._cancel_events.pop(run_id, None)
