"""Phase 4 FastAPI integration tests for Enterprise Operations Workbench endpoints."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_biz_ops_workflow import _make_services, _ScriptedBizLLM

from deep_research.graph.builder import build_research_graph
from deep_research.memory.checkpointer import memory_checkpointer
from deep_research.web.routes import domain as domain_routes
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

REPO_ROOT = Path(__file__).resolve().parents[1]


def _wait_for(service: RunService, run_id: str, status: str) -> dict:
    for _ in range(250):
        snap = service.snapshot(run_id)
        if snap["status"] == status:
            return snap
        if snap["status"] == "failed":
            raise AssertionError(f"Run failed unexpectedly: {snap.get('error')}")
        time.sleep(0.02)
    raise AssertionError(f"Run did not reach {status}, current={snap['status']}")


def _build_test_app(tmp_path: Path) -> tuple[FastAPI, RunService]:
    llm = _ScriptedBizLLM(playbook="mbr_qbr", bad_first_writer=False)
    services = _make_services(tmp_path, llm)
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    runner = GraphRunner(graph, settings=services.settings)
    db_path = tmp_path / "web_runs.db"
    repo = RunRepository(db_path)
    events = EventLog(db_path)
    uploads = UploadStore(tmp_path / "uploads")
    run_service = RunService(repo, events, uploads, runner, rag=services.rag)

    app = FastAPI()
    app.state.project_root = REPO_ROOT
    app.state.services = services
    app.state.runs = run_service
    app.state.reports = ReportService(
        REPO_ROOT,
        runner,
        chart_root=services.settings.sandbox.chart_output_root,
        repository=repo,
    )
    app.include_router(domain_routes.router)
    app.include_router(run_routes.router)
    app.include_router(upload_routes.router)
    app.include_router(file_routes.router)
    app.include_router(report_routes.router)
    return app, run_service


def test_domain_metrics_demo_pack_and_audit_preview(tmp_path: Path) -> None:
    app, run_service = _build_test_app(tmp_path)
    try:
        client = TestClient(app)

        # 1. Fetch Semantic Metric Dictionary
        res_metrics = client.get("/api/domain/metrics?domain_id=saas_ops")
        assert res_metrics.status_code == 200
        md = res_metrics.json()
        assert md["domain_id"] == "saas_ops"
        assert len(md["metrics"]) == 18

        # 2. Load Demo Pack in SQLite mode (1 DB + 12 docs = 13 files)
        res_sqlite = client.post(
            "/api/domain/load-demo-pack",
            json={"domain_id": "saas_ops", "source_mode": "sqlite", "include_docs": True},
        )
        assert res_sqlite.status_code == 200
        pack_db = res_sqlite.json()
        assert pack_db["source_mode"] == "sqlite"
        assert len(pack_db["file_ids"]) == 13
        assert pack_db["audit"]["overall_status"] == "passed"
        assert pack_db["audit"]["total_rows"] >= 13000

        # Repeating load deduplicates cleanly
        res_sqlite_again = client.post(
            "/api/domain/load-demo-pack",
            json={"domain_id": "saas_ops", "source_mode": "sqlite", "include_docs": True},
        )
        assert res_sqlite_again.status_code == 200
        assert res_sqlite_again.json()["file_ids"] == pack_db["file_ids"]

        # 3. Load Demo Pack in Multi-CSV mode (9 CSV + 12 docs = 21 files)
        res_csv = client.post(
            "/api/domain/load-demo-pack",
            json={"domain_id": "saas_ops", "source_mode": "csv", "include_docs": True},
        )
        assert res_csv.status_code == 200
        pack_csv = res_csv.json()
        assert len(pack_csv["file_ids"]) == 21
        assert pack_csv["audit"]["overall_status"] == "passed"

        # 4. Audit Preview on selected library IDs
        res_audit = client.post(
            "/api/domain/audit-preview",
            json={"domain_id": "saas_ops", "file_ids": pack_db["file_ids"]},
        )
        assert res_audit.status_code == 200
        assert res_audit.json()["tables_loaded"] == 9
    finally:
        run_service.close()


def test_web_biz_ops_end_to_end_what_if_and_section_drilldown(tmp_path: Path) -> None:
    app, run_service = _build_test_app(tmp_path)
    try:
        client = TestClient(app)

        # Load SQLite demo pack
        pack = client.post(
            "/api/domain/load-demo-pack",
            json={"domain_id": "saas_ops", "source_mode": "sqlite", "include_docs": True},
        ).json()

        # Create & start biz_ops MBR/QBR run
        created = client.post(
            "/api/runs",
            json={
                "query": "生成星云数科 2024Q3 季度经营复盘报告",
                "options": {
                    "workflow_mode": "biz_ops",
                    "biz_playbook": "mbr_qbr",
                    "domain_id": "saas_ops",
                    "analysis_quarter": "2024Q3",
                    "enable_plan_approval": True,
                    "enable_clarifier": False,
                },
            },
        )
        assert created.status_code == 201
        run_id = created.json()["id"]

        attach = client.post(f"/api/runs/{run_id}/files/attach", json={"file_ids": pack["file_ids"]})
        assert attach.status_code == 200

        started = client.post(f"/api/runs/{run_id}/start")
        assert started.status_code == 202

        # Wait for HITL #2 pause with Stage 1 anomalies already exposed
        paused = _wait_for(run_service, run_id, "waiting_plan")
        assert paused["interrupt"]["type"] == "plan_approval"
        assert len(paused["interrupt"]["ops_anomalies"]) == 6

        # Resume with Finance BP offline note
        resumed = client.post(
            f"/api/runs/{run_id}/resume",
            json={
                "kind": "plan_approval",
                "approved": True,
                "bp_offline_notes": "已向华南财务核实，GL-202409-S9901/S9902 38万为预付 Q4 峰会赞助费",
            },
        )
        assert resumed.status_code == 202

        completed = _wait_for(run_service, run_id, "completed")
        assert completed["ops_snapshot"] is not None
        assert len(completed["ops_snapshot"]["executive_kpis"]) == 18
        assert "预付 Q4 峰会赞助费" in completed["report"]

        # Live What-If recalculation endpoint
        res_whatif = client.post(
            f"/api/runs/{run_id}/what-if",
            json={
                "outsource_region": "华北",
                "target_outsource_ratio": 0.10,
                "retain_ka_count": 5,
                "discount_region": "华北",
                "target_discount_rate": 0.88,
            },
        )
        assert res_whatif.status_code == 200
        whatif = res_whatif.json()
        assert len(whatif["scenarios"]) == 3
        assert whatif["combined"]["total_incremental_gp_wan"] > 100.0
        assert whatif["combined"]["total_incremental_arr_wan"] > 585.0

        # Section-level drilldown + in-place section rewrite persistence!
        res_drill = client.post(
            f"/api/runs/{run_id}/drilldown",
            json={
                "section_title": "三、核心异常破案与旧账追踪",
                "section_content": "华南 2024-09 销售费用突刺。",
                "question": "穿透华南 2024-09 销售费用突刺对应的总账凭证编号与金额",
                "offline_note": "已确认 38 万元为预付 Q4 峰会赞助费",
                "rewrite_section": True,
            },
        )
        assert res_drill.status_code == 200
        drill = res_drill.json()
        assert drill["drilldown_category"] == "gl_financial_entries"
        assert {"GL-202409-S9901", "GL-202409-S9902"}.issubset(
            {r["entry_id"] for r in drill["supporting_rows"]}
        )
        assert drill["updated_report_markdown"] is not None
        assert "局部修订版" in drill["updated_report_markdown"]

        # Verify persisted report override is returned by GET /api/runs/{id}/report
        persisted = client.get(f"/api/runs/{run_id}/report").json()
        assert "局部修订版" in persisted["markdown"]
    finally:
        run_service.close()
