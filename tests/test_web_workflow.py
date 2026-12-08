"""The web runner must preserve HITL edits and export a portable report."""

from __future__ import annotations

import time
import zipfile
from io import BytesIO

import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from deep_research.core.schemas import EvidenceNote, SubTask
from deep_research.graph.nodes.clarifier import clarification_hitl_node
from deep_research.graph.nodes.planner import plan_approval_hitl_node
from deep_research.graph.state import ResearchState
from deep_research.web.contracts import ClarificationAnswer, ResumeRequest
from deep_research.web.routes import files as file_routes
from deep_research.web.routes import reports as report_routes
from deep_research.web.routes import runs as run_routes
from deep_research.web.routes import uploads as upload_routes
from deep_research.web.services.event_log import EventLog
from deep_research.web.services.graph_runner import GraphRunner
from deep_research.web.services.report_service import ReportService
from deep_research.web.services.run_repository import RunRepository
from deep_research.web.services.run_service import RunService
from deep_research.web.services.upload_store import UploadStore


def _wait_for(service: RunService, run_id: str, status: str) -> dict:
    for _ in range(150):
        snapshot = service.snapshot(run_id)
        if snapshot["status"] == status:
            return snapshot
        time.sleep(0.02)
    raise AssertionError(f"任务未进入 {status}，当前状态为 {snapshot['status']}")


def test_web_run_honors_edited_plan_and_exports_charts(tmp_path) -> None:
    chart_dir = tmp_path / "outputs" / "charts" / "case"
    chart_dir.mkdir(parents=True)
    chart = chart_dir / "trend.png"
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 70), False)
    pixmap.clear_with(0xDCE9F5)
    pixmap.save(chart)

    def prepare(_state: ResearchState) -> dict:
        return {"needs_clarification": True, "clarification_questions": ["研究哪个市场？"]}

    original = SubTask(task_id="T1", section_title="原章节", query="原任务", agent_type="web")

    def plan(_state: ResearchState) -> dict:
        return {"report_outline": ["原章节"], "plan_tasks": [original], "pending_tasks": [original]}

    def finish(_state: ResearchState) -> dict:
        note = EvidenceNote(
            source_id="data_T1",
            task_id="T1",
            agent_type="data_analysis",
            source_ref="trend.png",
            key_findings="趋势",
            chart_paths=["outputs/charts/case/trend.png"],
        )
        return {
            "research_notes": [note],
            "final_report": "# 研究结果\n\n市场结论。\n\n![趋势图](outputs/charts/case/trend.png)",
        }

    builder = StateGraph(ResearchState)
    builder.add_node("prepare", prepare)
    builder.add_node("clarification_hitl", clarification_hitl_node)
    builder.add_node("planner", plan)
    builder.add_node("plan_approval_hitl", plan_approval_hitl_node)
    builder.add_node("finish", finish)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "clarification_hitl")
    builder.add_edge("clarification_hitl", "planner")
    builder.add_edge("planner", "plan_approval_hitl")
    builder.add_edge("plan_approval_hitl", "finish")
    builder.add_edge("finish", END)
    runner = GraphRunner(builder.compile(checkpointer=InMemorySaver()))
    db = tmp_path / "runs.db"
    service = RunService(RunRepository(db), EventLog(db), UploadStore(tmp_path / "uploads"), runner)
    try:
        run_id = service.create("分析市场")["id"]
        reports = ReportService(tmp_path, runner)
        app = FastAPI()
        app.include_router(run_routes.router)
        app.include_router(upload_routes.router)
        app.include_router(report_routes.router)
        app.state.runs = service
        app.state.reports = reports
        client = TestClient(app)
        upload = client.post(
            f"/api/runs/{run_id}/files",
            files={"file": ("sample.csv", b"year,value\n2024,42\n", "text/csv")},
        )
        assert upload.status_code == 201
        assert upload.json()["file_id"].startswith("csv_")
        service.start(run_id)
        first = _wait_for(service, run_id, "waiting_clarification")
        assert first["interrupt"]["questions"] == ["研究哪个市场？"]

        service.resume(
            run_id,
            ResumeRequest(
                kind="clarification",
                answers=[ClarificationAnswer(question="研究哪个市场？", answer="中国市场")],
            ),
        )
        _wait_for(service, run_id, "waiting_plan")

        edited = SubTask(task_id="T9", section_title="新章节", query="新任务", agent_type="web")
        with pytest.raises(ValueError, match="章节不在报告大纲中"):
            service.resume(
                run_id,
                ResumeRequest(
                    kind="plan_approval",
                    approved=True,
                    report_outline=["其他章节"],
                    plan_tasks=[edited],
                ),
            )
        assert service.snapshot(run_id)["status"] == "waiting_plan"
        service.resume(
            run_id,
            ResumeRequest(
                kind="plan_approval",
                approved=True,
                report_outline=["新章节"],
                plan_tasks=[edited],
            ),
        )
        finished = _wait_for(service, run_id, "completed")
        assert finished["report_outline"] == ["新章节"]
        assert finished["plan_tasks"][0]["task_id"] == "T9"
        assert finished["metrics"] is not None
        assert finished["metrics"]["segments"] == 3
        assert "finish" in finished["metrics"]["nodes"]
        metrics_resp = client.get(f"/api/runs/{run_id}/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["segments"] == 3
        assert metrics_resp.json()["total_duration_ms"] >= 0
        values = runner.snapshot(run_id).values
        assert values["pending_tasks"][0].query == "新任务"
        assert "中国市场" in values["clarified_query"]

        events = service.events.after(run_id, 0)
        assert [item["seq"] for item in events] == list(range(1, len(events) + 1))
        assert {item["event"] for item in events} >= {
            "node.started",
            "node.completed",
            "metrics.updated",
            "hitl.requested",
            "run.completed",
        }
        completed_nodes = [item for item in events if item["event"] == "node.completed"]
        assert any("duration_ms" in item["payload"] for item in completed_nodes)

        assert "/assets/" in reports.markdown_for_view(run_id)
        with zipfile.ZipFile(BytesIO(reports.markdown_bundle(run_id))) as bundle:
            assert "report.md" in bundle.namelist()
            assert any(name.endswith("trend.png") for name in bundle.namelist())
        with pymupdf.open(stream=reports.pdf(run_id), filetype="pdf") as pdf:
            assert "研究结果" in pdf[0].get_text()
            assert pdf[0].get_images()

        response = client.get(f"/api/runs/{run_id}/report")
        assert response.status_code == 200
        assert "/assets/" in response.json()["markdown"]
        assert (
            client.get(f"/api/runs/{run_id}/export/pdf").headers["content-type"]
            == "application/pdf"
        )
        assert (
            client.get(f"/api/runs/{run_id}/export/markdown").headers["content-type"]
            == "application/zip"
        )
        assert "run.completed" in client.get(f"/api/runs/{run_id}/events").text
    finally:
        service.close()


def _make_sample_pdf_bytes(text: str = "Annual Report 2024: SaaS revenue grew 35%.") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_library_dedup_cross_run_reuse_and_force_delete(tmp_path) -> None:
    from pathlib import Path

    from qdrant_client import QdrantClient

    from deep_research.services.rag import HybridRAGService

    def prepare(_state: ResearchState) -> dict:
        return {"needs_clarification": True, "clarification_questions": ["确认范围？"]}

    def finish(_state: ResearchState) -> dict:
        return {"final_report": "# 完成报告\n\n已保留正文。"}

    builder = StateGraph(ResearchState)
    builder.add_node("prepare", prepare)
    builder.add_node("clarification_hitl", clarification_hitl_node)
    builder.add_node("finish", finish)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "clarification_hitl")
    builder.add_edge("clarification_hitl", "finish")
    builder.add_edge("finish", END)
    runner = GraphRunner(builder.compile(checkpointer=InMemorySaver()))

    rag = HybridRAGService(qdrant_client=QdrantClient(":memory:"), enable_rerank=False)
    db = tmp_path / "runs.db"
    service = RunService(
        RunRepository(db), EventLog(db), UploadStore(tmp_path / "uploads"), runner, rag=rag
    )
    try:
        app = FastAPI()
        app.include_router(run_routes.router)
        app.include_router(upload_routes.router)
        app.include_router(file_routes.router)
        app.state.runs = service
        client = TestClient(app)

        run1 = service.create("财报营收分析")["id"]
        run2 = service.create("财报风险分析")["id"]
        run3 = service.create("财报现金流分析")["id"]
        pdf_bytes = _make_sample_pdf_bytes()

        # 1. Uploading identical content across runs deduplicates to the exact same file_id
        up1 = client.post(
            f"/api/runs/{run1}/files",
            files={"file": ("apple_2024.pdf", pdf_bytes, "application/pdf")},
        )
        assert up1.status_code == 201
        fid = up1.json()["file_id"]
        assert fid.startswith("doc_")
        assert up1.json()["deduplicated"] is False

        up2 = client.post(
            f"/api/runs/{run2}/files",
            files={"file": ("apple_copy.pdf", pdf_bytes, "application/pdf")},
        )
        assert up2.status_code == 201
        assert up2.json()["file_id"] == fid
        assert up2.json()["deduplicated"] is True

        # 2. Cross-run attachment without re-uploading
        attach = client.post(f"/api/runs/{run3}/files/attach", json={"file_ids": [fid]})
        assert attach.status_code == 200
        assert [f["file_id"] for f in attach.json()] == [fid]

        listing = client.get("/api/files")
        assert listing.status_code == 200
        assert len(listing.json()) == 1
        assert listing.json()[0]["run_count"] == 3
        assert listing.json()[0]["indexed"] is False

        # 3. Detaching from draft run only removes the association, keeping disk & library intact
        detach = client.delete(f"/api/runs/{run3}/files/{fid}")
        assert detach.status_code == 204
        stored = service.repository.get_file(fid)
        assert stored is not None and Path(stored["path"]).is_file()
        assert client.get("/api/files").json()[0]["run_count"] == 2

        # Index into RAG so we can verify delete_library_file cleans vectors too
        meta = service.uploads.to_file_meta(stored)
        assert meta.filename == "apple_2024.pdf"
        assert rag.index_files([meta]) >= 1
        assert client.get("/api/files").json()[0]["indexed"] is True

        # 4. Default delete is blocked (409 + requires_force=True) when referenced by runs
        blocked = client.delete(f"/api/files/{fid}")
        assert blocked.status_code == 409
        body = blocked.json()
        assert body["requires_force"] is True
        assert body["run_count"] == 2
        assert rag.is_file_indexed(fid)

        # 5. Active run hard-blocks even force=True
        service.start(run1)
        _wait_for(service, run1, "waiting_clarification")
        active_blocked = client.delete(f"/api/files/{fid}?force=true")
        assert active_blocked.status_code == 409
        assert active_blocked.json()["requires_force"] is False
        assert active_blocked.json()["active_run_count"] == 1

        # Complete run1 so no active runs remain
        service.resume(
            run1,
            ResumeRequest(
                kind="clarification",
                answers=[ClarificationAnswer(question="确认范围？", answer="全量")],
            ),
        )
        _wait_for(service, run1, "completed")

        # Still blocked without force=True because completed + draft runs reference it
        still_blocked = client.delete(f"/api/files/{fid}")
        assert still_blocked.status_code == 409
        assert still_blocked.json()["requires_force"] is True

        # 6. Explicit force=True removes disk file, SQLite records, and RAG index
        forced = client.delete(f"/api/files/{fid}?force=true")
        assert forced.status_code == 200
        assert forced.json()["deleted_chunks"] >= 1
        assert forced.json()["detached_runs"] == 2
        assert not Path(stored["path"]).is_file()
        assert client.get("/api/files").json() == []
        assert not rag.is_file_indexed(fid)
    finally:
        service.close()
        rag.close()


def test_legacy_uploads_table_migrates_automatically(tmp_path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.db"
    sample = tmp_path / "legacy.csv"
    sample.write_text("k,v\na,1\n", encoding="utf-8")

    with sqlite3.connect(db_path) as db:
        db.executescript(
            """
            CREATE TABLE runs (
                id TEXT PRIMARY KEY, query TEXT NOT NULL, status TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT
            );
            CREATE TABLE uploads (
                run_id TEXT NOT NULL, file_id TEXT NOT NULL, filename TEXT NOT NULL,
                file_type TEXT NOT NULL, path TEXT NOT NULL, size INTEGER NOT NULL,
                PRIMARY KEY (run_id, file_id)
            );
            """
        )
        db.execute(
            "INSERT INTO runs VALUES ('run_old', '历史研究', 'completed', '2026-01-01', '2026-01-01', NULL)"
        )
        db.execute(
            "INSERT INTO uploads VALUES ('run_old', 'csv_run_old_abc123', 'legacy.csv', 'csv', ?, 8)",
            (str(sample),),
        )

    repo = RunRepository(db_path)
    run_files = repo.files("run_old")
    assert len(run_files) == 1
    assert run_files[0]["file_id"] == "csv_run_old_abc123"
    assert run_files[0]["filename"] == "legacy.csv"
    all_files = repo.list_files()
    assert len(all_files) == 1
    assert all_files[0]["run_count"] == 1


def test_markdown_upload_options_cancel_retry_delete_and_custom_chart_root(tmp_path) -> None:
    custom_chart_root = tmp_path / "custom_charts"
    chart_dir = custom_chart_root / "run_x"
    chart_dir.mkdir(parents=True)
    chart = chart_dir / "fig.png"
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 60), False)
    pixmap.clear_with(0xDCE9F5)
    pixmap.save(chart)

    captured_states: list[dict] = []

    def prepare(state: ResearchState) -> dict:
        captured_states.append(dict(state))
        if state.get("enable_clarifier") is False:
            return {"needs_clarification": False}
        return {"needs_clarification": True, "clarification_questions": ["需要澄清？"]}

    def route_prepare(state: ResearchState) -> str:
        return "clarification_hitl" if state.get("needs_clarification") else "finish"

    def finish(_state: ResearchState) -> dict:
        note = EvidenceNote(
            source_id="data_T1",
            task_id="T1",
            agent_type="data_analysis",
            source_ref="sales.csv",
            key_findings="同比增长 24.5%",
            raw_quotes=["growth=24.5%"],
            chart_paths=[str(chart)],
            generated_code="print('growth=24.5%')",
        )
        return {
            "research_notes": [note],
            "final_report": f"# 中文研报\n\n核心结论 [data_T1]。\n\n![增长图]({chart.as_posix()})",
        }

    builder = StateGraph(ResearchState)
    builder.add_node("prepare", prepare)
    builder.add_node("clarification_hitl", clarification_hitl_node)
    builder.add_node("finish", finish)
    builder.add_edge(START, "prepare")
    builder.add_conditional_edges(
        "prepare",
        route_prepare,
        {"clarification_hitl": "clarification_hitl", "finish": "finish"},
    )
    builder.add_edge("clarification_hitl", "finish")
    builder.add_edge("finish", END)

    runner = GraphRunner(builder.compile(checkpointer=InMemorySaver()))
    db = tmp_path / "runs.db"
    service = RunService(RunRepository(db), EventLog(db), UploadStore(tmp_path / "uploads"), runner)
    reports = ReportService(tmp_path, runner, chart_root=custom_chart_root)
    app = FastAPI()
    app.include_router(run_routes.router)
    app.include_router(upload_routes.router)
    app.include_router(file_routes.router)
    app.include_router(report_routes.router)
    app.state.runs = service
    app.state.reports = reports
    client = TestClient(app)

    try:
        # 1. Upload .md and .txt files into global library
        md_up = client.post(
            "/api/files",
            files={"file": ("notes.md", b"# Industry Note\nGrowth is strong.\n", "text/markdown")},
        )
        assert md_up.status_code == 201
        assert md_up.json()["file_type"] == "markdown"
        md_fid = md_up.json()["file_id"]

        txt_up = client.post(
            "/api/files",
            files={"file": ("memo.txt", b"Plain text memo content.", "text/plain")},
        )
        assert txt_up.status_code == 201
        assert txt_up.json()["file_type"] == "text"

        # 2. Create run with per-run options (skip clarifier) and attach .md file
        created = client.post(
            "/api/runs",
            json={
                "query": "测试单次参数与证据面板",
                "options": {
                    "enable_clarifier": False,
                    "enable_plan_approval": False,
                    "max_revisions": 1,
                    "report_language": "en-US",
                },
            },
        )
        assert created.status_code == 201
        run1 = created.json()["id"]
        assert created.json()["options"]["enable_clarifier"] is False
        assert client.post(f"/api/runs/{run1}/files/attach", json={"file_ids": [md_fid]}).status_code == 200
        assert client.post(f"/api/runs/{run1}/start").status_code == 202

        done1 = _wait_for(service, run1, "completed")
        assert captured_states[-1]["enable_clarifier"] is False
        assert captured_states[-1]["max_revisions"] == 1
        assert captured_states[-1]["report_language"] == "en-US"
        assert len(done1["research_notes"]) == 1
        assert done1["research_notes"][0]["source_id"] == "data_T1"
        assert done1["research_notes"][0]["generated_code"] == "print('growth=24.5%')"

        # 3. Verify custom chart_root works for view, markdown zip, and Chinese PDF export
        view_md = client.get(f"/api/runs/{run1}/report").json()["markdown"]
        assert f"/api/runs/{run1}/assets/" in view_md

        pdf_resp = client.get(f"/api/runs/{run1}/export/pdf")
        assert pdf_resp.status_code == 200
        pdf_doc = pymupdf.open(stream=pdf_resp.content, filetype="pdf")
        assert "中文研报" in pdf_doc[0].get_text()
        pdf_doc.close()

        zip_resp = client.get(f"/api/runs/{run1}/export/markdown")
        assert zip_resp.status_code == 200
        with zipfile.ZipFile(BytesIO(zip_resp.content)) as zf:
            names = zf.namelist()
            assert "report.md" in names
            assert any(name.startswith("assets/") and name.endswith("_fig.png") for name in names)

        # 4. Create a run that pauses for clarification -> cancel it -> retry it -> delete cancelled run
        waiting_run = client.post("/api/runs", json={"query": "需要取消再重试的任务"}).json()["id"]
        assert client.post(f"/api/runs/{waiting_run}/files/attach", json={"file_ids": [md_fid]}).status_code == 200
        assert client.post(f"/api/runs/{waiting_run}/start").status_code == 202
        _wait_for(service, waiting_run, "waiting_clarification")

        cancel_resp = client.post(f"/api/runs/{waiting_run}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        retry_resp = client.post(f"/api/runs/{waiting_run}/retry", json={"auto_start": False})
        assert retry_resp.status_code == 201
        cloned = retry_resp.json()
        assert cloned["id"] != waiting_run
        assert cloned["query"] == "需要取消再重试的任务"
        assert [f["file_id"] for f in cloned["files"]] == [md_fid]

        # Delete cancelled run; shared library file must remain intact
        assert client.delete(f"/api/runs/{waiting_run}").status_code == 204
        assert client.get(f"/api/runs/{waiting_run}").status_code == 404
        assert any(f["file_id"] == md_fid for f in client.get("/api/files").json())
    finally:
        service.close()
