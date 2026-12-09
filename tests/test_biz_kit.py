"""Unit and parity tests for Phase 2: data_source, data_audit, biz_kit & biz_charts."""

from __future__ import annotations

import ast
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from deep_research.core.schemas import FileMeta
from deep_research.domain import (
    EnterpriseDataStore,
    SaasOpsAnalyzer,
    WhatIfSimulator,
    build_docker_matplotlib_script,
    render_executive_chart_suite_svg,
    run_data_audit,
)
from deep_research.graph.nodes.biz_stage1 import _build_stage1_notes, make_biz_stage1_node

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_DIR = REPO_ROOT / "data" / "domains" / "saas_ops"
TABLES_DIR = DOMAIN_DIR / "tables"
DB_PATH = DOMAIN_DIR / "nebula_cloud.db"
GROUND_TRUTH_PATH = DOMAIN_DIR / "ground_truth.json"


def test_data_source_sqlite_csv_parity_and_readonly_sql_guard() -> None:
    store_db = EnterpriseDataStore.from_sqlite(DB_PATH)
    store_csv = EnterpriseDataStore.from_csv_dir(TABLES_DIR)
    store_files = EnterpriseDataStore.from_file_paths(list(TABLES_DIR.glob("*.csv")))

    snap_db = SaasOpsAnalyzer(store_db).analyze("2024Q3")
    snap_csv = SaasOpsAnalyzer(store_csv).analyze("2024Q3")
    snap_files = SaasOpsAnalyzer(store_files).analyze("2024Q3")

    def normalized(snap) -> dict:
        d = snap.model_dump()
        d.pop("source_label")
        d["audit"].pop("source_kind")
        d["audit"].pop("source_label")
        return d

    assert normalized(snap_db) == normalized(snap_csv)
    assert normalized(snap_db) == normalized(snap_files)

    # Read-only SQL works for SELECT / WITH
    res = store_db.execute_readonly_sql(
        "SELECT entry_id, amount_wan FROM gl_financial_entries WHERE entry_id IN ('GL-202409-S9901', 'GL-202409-S9902') ORDER BY entry_id"
    )
    assert len(res) == 2
    assert sum(r["amount_wan"] for r in res) == pytest.approx(38.0, abs=1e-2)

    cte_res = store_db.execute_readonly_sql(
        "WITH t AS (SELECT COUNT(*) AS cnt FROM dim_customers) SELECT cnt FROM t"
    )
    assert cte_res[0]["cnt"] == 420

    # Read-only SQL blocks all write / DDL / PRAGMA / multi-statement attempts
    for bad_sql in [
        "DELETE FROM dim_customers",
        "UPDATE financial_monthly SET revenue_wan = 0",
        "DROP TABLE budget_targets",
        "PRAGMA writable_schema = ON",
        "SELECT 1; DELETE FROM dim_customers",
        "ATTACH DATABASE ':memory:' AS x",
    ]:
        with pytest.raises(ValueError):
            store_db.execute_readonly_sql(bad_sql)


def test_data_audit_passes_full_and_degrades_gracefully_on_partial() -> None:
    store = EnterpriseDataStore.from_sqlite(DB_PATH)
    audit = run_data_audit(store)
    assert audit.overall_status == "passed"
    assert audit.tables_loaded == 9
    assert audit.tables_expected == 9
    assert audit.total_rows >= 13000
    assert audit.latest_actual_quarter == "2024Q3"
    assert audit.has_yoy_baseline is True
    assert audit.has_qoq_baseline is True
    assert audit.has_budget_targets is True
    assert audit.has_upcoming_renewals is True
    assert all(c.status == "passed" for c in audit.checks)
    assert "ERP 总账凭证" in audit.format_markdown_summary()

    # Partial table upload gracefully degrades to warning rather than crashing
    partial_store = EnterpriseDataStore.from_file_paths([TABLES_DIR / "financial_monthly.csv"])
    partial_audit = run_data_audit(partial_store)
    assert partial_audit.overall_status == "warning"
    assert partial_audit.tables_loaded == 1


def test_financial_only_upload_skips_unsupported_metrics_and_charts(tmp_path: Path) -> None:
    # Web uploads use content-addressed filenames, so CSV recognition must use columns.
    uploaded = tmp_path / "csv_uploaded.csv"
    uploaded.write_bytes((TABLES_DIR / "financial_monthly.csv").read_bytes())
    store = EnterpriseDataStore.from_file_paths([uploaded])
    snap = SaasOpsAnalyzer(store).analyze("2024Q3")

    assert snap.get_kpi("revenue").actual == 4604.0
    assert snap.get_kpi("revenue").budget is None
    assert snap.get_kpi("revenue").traffic_light is None
    for metric_id in ("budget_attainment_rev", "ndr", "avg_discount_rate", "overdue_ar_60d_ratio", "revenue_per_hc"):
        assert metric_id in snap.unavailable_metrics
        with pytest.raises(KeyError):
            snap.get_kpi(metric_id)

    assert all(r.ndr is None and r.avg_discount_rate is None and r.overdue_ar_60d_ratio is None for r in snap.regions)
    assert not {"mean_masking", "retention_discount_collapse", "ar_overdue_risk", "q4_at_risk_ka"} & {
        a.category for a in snap.anomalies
    }
    assert set(snap.bridges) == {"gm_qoq_cost_bridge"}
    assert "未计算的指标" in snap.format_stage1_brief()
    chart_map = render_executive_chart_suite_svg(snap, tmp_path / "charts")
    assert set(chart_map) == {"regional_outsource_redline"}
    notes = _build_stage1_notes(snap, {key: str(path) for key, path in chart_map.items()})
    assert "未计算指标" in notes[0].key_findings
    assert any("NDR=未计算" in line for line in notes[0].raw_quotes)

    services = SimpleNamespace(
        settings=SimpleNamespace(sandbox=SimpleNamespace(mode="stub", chart_output_root=str(tmp_path / "node_charts")))
    )
    node_result = make_biz_stage1_node(services)({
        "uploaded_files": [FileMeta(
            file_id="csv_1", filename="财务数据.csv", file_type="csv", file_path=str(uploaded), schema_preview=""
        )],
        "analysis_quarter": "2024Q3",
    })
    assert "run_errors" not in node_result
    assert node_result["ops_snapshot"]["unavailable_metrics"]["ndr"]
    assert set(node_result["ops_snapshot"]["chart_paths"]) == {"regional_outsource_redline"}
    assert any("NDR=未计算" in line for line in node_result["research_notes"][0].raw_quotes)

    with pytest.raises(ValueError, match="没有 2099Q1 的财务记录"):
        SaasOpsAnalyzer(store).analyze("2099Q1")


def test_financial_and_budget_upload_keeps_budget_analysis_without_contract_claims(tmp_path: Path) -> None:
    store = EnterpriseDataStore.from_file_paths([
        TABLES_DIR / "financial_monthly.csv",
        TABLES_DIR / "budget_targets.csv",
    ])
    snap = SaasOpsAnalyzer(store).analyze("2024Q3")

    assert snap.get_kpi("budget_attainment_rev").actual == pytest.approx(0.9933)
    assert "ndr" in snap.unavailable_metrics
    assert all(r.ndr is None for r in snap.regions)
    assert "arr_bridge" not in snap.bridges
    assert {"revenue_budget_bridge", "gm_vs_budget_bridge"}.issubset(snap.bridges)
    assert "retention_discount_collapse" not in {a.category for a in snap.anomalies}
    assert set(render_executive_chart_suite_svg(snap, tmp_path)) == {
        "gm_waterfall", "revenue_budget_heatmap", "regional_outsource_redline"
    }


def test_scorecard_bridges_anomalies_and_what_if_match_ground_truth() -> None:
    truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    store = EnterpriseDataStore.from_sqlite(DB_PATH)
    snap = SaasOpsAnalyzer(store).analyze("2024Q3")

    # 1. All 18 KPIs computed and match ground truth
    assert len(snap.executive_kpis) == 18
    assert snap.get_kpi("revenue").actual == pytest.approx(truth["company_q3_financial"]["revenue_wan"], abs=1e-2)
    assert snap.get_kpi("revenue").traffic_light == "green"
    assert snap.get_kpi("gross_margin").actual == pytest.approx(truth["company_q3_financial"]["gross_margin"], abs=1e-4)
    assert snap.get_kpi("gross_margin").traffic_light == "red"
    assert snap.get_kpi("delivery_manday_overrun_ratio").traffic_light == "red"
    assert snap.get_kpi("overdue_ar_60d_ratio").traffic_light == "yellow"

    # 2. All 4 bridges are zero-residual (strict accounting closure)
    assert set(snap.bridges.keys()) == {
        "revenue_budget_bridge",
        "gm_vs_budget_bridge",
        "gm_qoq_cost_bridge",
        "arr_bridge",
    }
    for bid, bridge in snap.bridges.items():
        assert abs(bridge.residual) <= 0.02, f"Non-zero residual in {bid}: {bridge.residual}"

    # 3. All 6 anomaly categories detected with precise drilldown artifacts
    cats = {a.category for a in snap.anomalies}
    assert cats == {
        "mean_masking",
        "outsource_overrun",
        "retention_discount_collapse",
        "ar_overdue_risk",
        "monthly_gl_spike",
        "q4_at_risk_ka",
    }

    # Verify South 2024-09 spike drills straight down to GL-202409-S9901 / S9902
    spike_anom = next(a for a in snap.anomalies if a.category == "monthly_gl_spike")
    voucher_ids = {ev["entry_id"] for ev in spike_anom.drilldown_evidence}
    assert {"GL-202409-S9901", "GL-202409-S9902"}.issubset(voucher_ids)
    assert spike_anom.requires_verification_if_unexplained is True

    # Verify outsource anomaly drills down to PRJ-2024Q3-N01..N03
    out_anom = next(a for a in snap.anomalies if a.category == "outsource_overrun")
    prj_ids = {ev["project_id"] for ev in out_anom.drilldown_evidence}
    assert {"PRJ-2024Q3-N01", "PRJ-2024Q3-N02", "PRJ-2024Q3-N03"}.issubset(prj_ids)

    # Verify Stage 1 Markdown brief renders cleanly
    brief = snap.format_stage1_brief()
    assert "大盘均值陷阱" in brief
    assert "华南 2024-09" in brief

    # 4. What-If Simulator exact math checks
    sim = WhatIfSimulator(snap)
    res_out = sim.simulate_outsource_cap("华北", target_outsource_ratio=0.12)
    assert res_out.incremental_gp_wan == pytest.approx(225.76 - 1217.0 * 0.12, abs=0.05)
    assert res_out.company_gm_uplift_pct > 0.015

    res_ka = sim.simulate_ka_retention(retain_count=4)
    assert res_ka.incremental_arr_wan == pytest.approx(135.0 + 120.0 + 115.0 + 110.0, abs=0.01)

    res_disc = sim.simulate_discount_floor("华北", target_discount_rate=0.85)
    assert res_disc.incremental_arr_wan > 80.0
    assert res_disc.incremental_gp_wan > 65.0


def test_consulting_grade_charts_svg_and_docker_script(tmp_path: Path) -> None:
    store = EnterpriseDataStore.from_sqlite(DB_PATH)
    snap = SaasOpsAnalyzer(store).analyze("2024Q3")

    chart_map = render_executive_chart_suite_svg(snap, tmp_path)
    assert set(chart_map.keys()) == {
        "gm_waterfall",
        "revenue_budget_heatmap",
        "arr_bridge",
        "regional_outsource_redline",
    }
    for name, svg_path in chart_map.items():
        assert svg_path.is_file(), f"Missing SVG chart: {name}"
        content = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(content)  # Must be valid well-formed XML SVG!
        assert root.tag.endswith("svg")
        assert len(content) > 1000

    # Verify Docker matplotlib PNG generator script is syntactically valid Python
    script = build_docker_matplotlib_script(snap)
    ast.parse(script)
    assert "gm_waterfall.png" in script
    assert "regional_outsource_redline.png" in script
