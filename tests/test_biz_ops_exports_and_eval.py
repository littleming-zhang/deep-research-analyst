"""Phase 5 tests: Excel formula workpaper, Word executive report, HTTP export routes & 4D Benchmark."""

from __future__ import annotations

import io
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_web_biz_ops import _build_test_app, _wait_for

from deep_research.domain import (
    EnterpriseDataStore,
    SaasOpsAnalyzer,
    export_ops_excel_workbook,
    export_ops_word_report,
    render_executive_chart_suite_svg,
)
from deep_research.eval.biz_ops_eval import run_biz_ops_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_DIR = REPO_ROOT / "data" / "domains" / "saas_ops"
DB_PATH = DOMAIN_DIR / "nebula_cloud.db"


def test_excel_workpaper_and_word_report_direct_ooxml(tmp_path: Path) -> None:
    store = EnterpriseDataStore.from_sqlite(DB_PATH)
    snap = SaasOpsAnalyzer(store).analyze("2024Q3")

    # 1. Excel workpaper: 5 sheets, valid XML, real SUM & weighted ratio formulas
    xlsx = export_ops_excel_workbook(snap)
    with zipfile.ZipFile(io.BytesIO(xlsx), "r") as zf:
        names = set(zf.namelist())
        assert "xl/workbook.xml" in names
        assert "xl/styles.xml" in names
        for idx in range(1, 6):
            sheet_xml = zf.read(f"xl/worksheets/sheet{idx}.xml").decode("utf-8")
            ET.fromstring(sheet_xml)
        s2 = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "<f>C2-D2</f>" in s2
        assert "<f>SUM(C2:C13)</f>" in s2
        assert "<f>IF(C14=0,0,G14/C14)</f>" in s2

    # 2. Word executive report: cover + KPI table + Markdown table + 4 embedded PNG charts
    svg_map = render_executive_chart_suite_svg(snap, tmp_path)
    md = (
        "# 星云数科 2024Q3 经营分析报告\n\n"
        "## 一、大盘总览\n\n"
        "2024Q3 营收 **4,604.00 万元**，毛利率 `69.20%` [biz_scorecard]。\n\n"
        "| 大区 | 营收 | 达成率 |\n"
        "| --- | --- | --- |\n"
        "| 华东 | 2132万 | 114.62% |\n"
        "| 华北 | 1217万 | 79.80% |\n\n"
        f"![毛利率瀑布图]({svg_map['gm_waterfall'].as_posix()})\n"
    )
    docx = export_ops_word_report(
        title="星云数科 2024Q3 经营分析报告",
        markdown=md,
        snapshot=snap,
        evidence_notes=[{"source_id": "biz_scorecard", "agent_type": "data_analysis", "source_ref": "nebula_cloud.db", "status": "found"}],
        chart_lookup=svg_map,
    )
    with zipfile.ZipFile(io.BytesIO(docx), "r") as zf:
        d_names = set(zf.namelist())
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        ET.fromstring(doc_xml)
        pngs = [n for n in d_names if n.startswith("word/media/chart_") and n.endswith(".png")]
        assert len(pngs) == 4
        assert "4,604.00 万元" in doc_xml
        assert "<w:tbl>" in doc_xml
        assert "<w:drawing>" in doc_xml


def test_http_export_excel_and_docx_honors_drilldown_override(tmp_path: Path) -> None:
    app, run_service = _build_test_app(tmp_path)
    try:
        client = TestClient(app)
        pack = client.post(
            "/api/domain/load-demo-pack",
            json={"domain_id": "saas_ops", "source_mode": "sqlite", "include_docs": True},
        ).json()
        run_id = client.post(
            "/api/runs",
            json={
                "query": "生成星云数科 2024Q3 季度经营复盘报告",
                "options": {
                    "workflow_mode": "biz_ops",
                    "biz_playbook": "mbr_qbr",
                    "domain_id": "saas_ops",
                    "analysis_quarter": "2024Q3",
                    "enable_plan_approval": False,
                    "enable_clarifier": False,
                },
            },
        ).json()["id"]
        client.post(f"/api/runs/{run_id}/files/attach", json={"file_ids": pack["file_ids"]})
        client.post(f"/api/runs/{run_id}/start")
        _wait_for(run_service, run_id, "completed")

        # Rewrite one section in-place via drilldown
        client.post(
            f"/api/runs/{run_id}/drilldown",
            json={
                "section_title": "三、核心异常破案与旧账追踪",
                "section_content": "华南 9 月异常",
                "question": "穿透华南 9 月总账凭证并重写本节",
                "offline_note": "已确认 38 万为预付 Q4 峰会赞助费",
                "rewrite_section": True,
            },
        )

        # Export Excel workpaper via HTTP
        res_xlsx = client.get(f"/api/runs/{run_id}/export/excel")
        assert res_xlsx.status_code == 200
        assert "spreadsheetml" in res_xlsx.headers["content-type"]
        with zipfile.ZipFile(io.BytesIO(res_xlsx.content), "r") as zf:
            assert "<f>SUM(C2:C13)</f>" in zf.read("xl/worksheets/sheet2.xml").decode("utf-8")

        # Export Word report via HTTP and confirm it reflects the persisted localized rewrite!
        res_docx = client.get(f"/api/runs/{run_id}/export/docx")
        assert res_docx.status_code == 200
        assert "wordprocessingml" in res_docx.headers["content-type"]
        with zipfile.ZipFile(io.BytesIO(res_docx.content), "r") as zf:
            doc_xml = zf.read("word/document.xml").decode("utf-8")
            assert "局部修订版" in doc_xml
            pngs = [n for n in zf.namelist() if n.startswith("word/media/chart_") and n.endswith(".png")]
            assert len(pngs) == 4
    finally:
        run_service.close()


def test_four_dimension_biz_ops_benchmark_passes_100_percent() -> None:
    report = run_biz_ops_benchmark(DOMAIN_DIR, domain_id="saas_ops", quarter="2024Q3")
    assert report.overall_score == 1.0
    for dim, score in report.scores.items():
        assert score == 1.0, f"Dimension {dim} did not reach 1.0: {score}"
    md = report.to_markdown()
    assert "100.0%" in md
    assert "GL-202409-S9901" in md
