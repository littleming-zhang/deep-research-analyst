"""Phase 1 integrity & cross-table reconciliation tests for the NebulaCloud 9-table dataset."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import pytest

from deep_research.domain.metrics import load_metric_dictionary

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_DIR = REPO_ROOT / "data" / "domains" / "saas_ops"
TABLES_DIR = DOMAIN_DIR / "tables"
DOCS_DIR = DOMAIN_DIR / "docs"
DB_PATH = DOMAIN_DIR / "nebula_cloud.db"
GROUND_TRUTH_PATH = DOMAIN_DIR / "ground_truth.json"


def _read_csv(name: str) -> list[dict[str, str]]:
    path = TABLES_DIR / name
    assert path.is_file(), f"Missing CSV table: {path}"
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_metric_dictionary_v2_loads_and_evaluates_thresholds() -> None:
    mdict = load_metric_dictionary("saas_ops")
    assert mdict.domain_id == "saas_ops"
    assert mdict.version == "2.0.0"
    assert len(mdict.metrics) == 18
    assert set(mdict.tables.keys()) == {
        "dim_customers",
        "budget_targets",
        "gl_financial_entries",
        "financial_monthly",
        "customer_contracts",
        "ar_invoices",
        "delivery_projects",
        "product_usage_tickets_monthly",
        "org_headcount",
    }

    gm = mdict.get_metric("gross_margin")
    assert gm.thresholds.evaluate(-0.04) == "red"
    assert gm.thresholds.evaluate(-0.02) == "yellow"
    assert gm.thresholds.evaluate(0.01) == "green"

    outsource = mdict.get_metric("outsource_cost_ratio")
    assert outsource.thresholds.evaluate(0.19) == "red"
    assert outsource.thresholds.evaluate(0.15) == "yellow"
    assert outsource.thresholds.evaluate(0.08) == "green"

    overrun = mdict.get_metric("delivery_manday_overrun_ratio")
    assert overrun.thresholds.evaluate(0.35) == "red"
    assert overrun.thresholds.evaluate(0.20) == "yellow"
    assert overrun.thresholds.evaluate(0.10) == "green"

    summary = mdict.format_prompt_summary()
    assert "外包实施成本率" in summary
    assert "逾期60天以上应收占比" in summary


def test_all_9_csv_tables_schema_volume_and_identities() -> None:
    mdict = load_metric_dictionary("saas_ops")

    loaded: dict[str, list[dict[str, str]]] = {}
    total_rows = 0
    for table_name, spec in mdict.tables.items():
        rows = _read_csv(spec.filename)
        assert rows, f"Empty table: {table_name}"
        total_rows += len(rows)
        assert set(spec.required_columns).issubset(rows[0].keys())
        seen_pks: set[tuple[str, ...]] = set()
        for row in rows:
            for col in spec.required_columns:
                if table_name == "ar_invoices" and col == "paid_date":
                    continue  # Unpaid/overdue invoices legitimately have blank paid_date
                assert row[col] != "", f"Blank cell in {table_name}.{col}"
            pk = tuple(row[k] for k in spec.primary_keys)
            assert pk not in seen_pks, f"Duplicate PK {pk} in {table_name}"
            seen_pks.add(pk)
        loaded[table_name] = rows

    # Enterprise-scale volume verification (~13k+ rows across 9 tables)
    assert total_rows >= 12000
    assert len(loaded["dim_customers"]) >= 400
    assert len(loaded["gl_financial_entries"]) >= 2500
    assert len(loaded["product_usage_tickets_monthly"]) >= 6000

    # 1. Budget gross margin identity
    for row in loaded["budget_targets"]:
        rev = float(row["budget_revenue_wan"])
        gp = float(row["budget_gross_profit_wan"])
        gm = float(row["budget_gross_margin"])
        assert gm == pytest.approx(gp / rev, abs=1e-4)

    # 2. Strict GL -> financial_monthly reconciliation across ALL 252 month x region x product slices!
    gl_by_slice: dict[tuple[str, str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for entry in loaded["gl_financial_entries"]:
        key = (entry["month"], entry["region"], entry["product_line"])
        gl_by_slice[key][entry["account_code"]] += float(entry["amount_wan"])

    for fin in loaded["financial_monthly"]:
        key = (fin["month"], fin["region"], fin["product_line"])
        g = gl_by_slice[key]
        assert float(fin["revenue_wan"]) == pytest.approx(g["4001"] + g["4002"], abs=1e-2)
        assert float(fin["cloud_cost_wan"]) == pytest.approx(g["5001"], abs=1e-2)
        assert float(fin["delivery_labor_cost_wan"]) == pytest.approx(g["5002"], abs=1e-2)
        assert float(fin["outsource_cost_wan"]) == pytest.approx(g["5003"], abs=1e-2)
        assert float(fin["sales_expense_wan"]) == pytest.approx(g["6001"] + g["6002"] + g["6003"], abs=1e-2)
        assert float(fin["rd_expense_wan"]) == pytest.approx(g["6101"], abs=1e-2)
        assert float(fin["ga_expense_wan"]) == pytest.approx(g["6201"], abs=1e-2)

    # 3. Strict delivery_projects -> financial_monthly outsource reconciliation per quarter x region x product!
    proj_out_by_q: dict[tuple[str, str, str], float] = defaultdict(float)
    for prj in loaded["delivery_projects"]:
        proj_out_by_q[(prj["quarter"], prj["region"], prj["product_line"])] += float(prj["outsource_cost_wan"])
    fin_out_by_q: dict[tuple[str, str, str], float] = defaultdict(float)
    for fin in loaded["financial_monthly"]:
        fin_out_by_q[(fin["quarter"], fin["region"], fin["product_line"])] += float(fin["outsource_cost_wan"])

    for k, fin_val in fin_out_by_q.items():
        assert fin_val == pytest.approx(proj_out_by_q[k], abs=0.05), f"Outsource mismatch at {k}"

    # 4. Contract ARR delta & event_type invariants + foreign key to dim_customers
    valid_cids = {c["customer_id"] for c in loaded["dim_customers"]}
    for row in loaded["customer_contracts"]:
        assert row["customer_id"] in valid_cids
        s_arr = float(row["start_arr_wan"])
        e_arr = float(row["end_arr_wan"])
        assert float(row["arr_delta_wan"]) == pytest.approx(e_arr - s_arr, abs=1e-2)
        if row["event_type"] == "new":
            assert s_arr == 0.0 and e_arr > 0.0
        elif row["event_type"] == "churn":
            assert s_arr > 0.0 and e_arr == 0.0

    # 5. AR invoice outstanding identity
    for inv in loaded["ar_invoices"]:
        assert float(inv["outstanding_wan"]) == pytest.approx(
            float(inv["invoice_amount_wan"]) - float(inv["paid_amount_wan"]), abs=1e-2
        )

    # 6. Headcount sum identity
    for row in loaded["org_headcount"]:
        total = int(row["total_hc"])
        parts = int(row["sales_hc"]) + int(row["presales_hc"]) + int(row["delivery_hc"]) + int(row["cs_hc"])
        assert total == parts


def test_sqlite_readonly_parity_and_views() -> None:
    assert DB_PATH.is_file(), f"Missing SQLite DB: {DB_PATH}"
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.execute("PRAGMA query_only = ON;")

        # Must block any write attempt
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM budget_targets;")

        mdict = load_metric_dictionary("saas_ops")
        for table_name, spec in mdict.tables.items():
            csv_rows = _read_csv(spec.filename)
            (db_count,) = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
            assert db_count == len(csv_rows)

        truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
        (db_q3_rev,) = conn.execute(
            "SELECT ROUND(SUM(revenue_wan), 2) FROM financial_monthly WHERE quarter = '2024Q3'"
        ).fetchone()
        (view_q3_rev,) = conn.execute(
            "SELECT ROUND(SUM(revenue_wan), 2) FROM v_quarterly_pnl WHERE quarter = '2024Q3'"
        ).fetchone()
        assert db_q3_rev == pytest.approx(truth["company_q3_financial"]["revenue_wan"], abs=1e-2)
        assert view_q3_rev == pytest.approx(db_q3_rev, abs=1e-2)

        # Verify v_q4_at_risk_ka view returns exact 5 at-risk KAs totaling 585.0 wan
        risk_rows = conn.execute("SELECT customer_id, arr_at_risk_wan FROM v_q4_at_risk_ka").fetchall()
        assert len(risk_rows) == 5
        assert sum(r[1] for r in risk_rows) == pytest.approx(585.0, abs=1e-2)

        # Verify v_unapproved_custom_projects returns the 3 named North projects
        unapproved = {
            r[0] for r in conn.execute("SELECT project_id FROM v_unapproved_custom_projects").fetchall()
        }
        assert {"PRJ-2024Q3-N01", "PRJ-2024Q3-N02", "PRJ-2024Q3-N03"}.issubset(unapproved)

        # Verify v_ar_aging_summary works
        aging_rows = conn.execute("SELECT * FROM v_ar_aging_summary").fetchall()
        assert len(aging_rows) > 0
    finally:
        conn.close()


def test_all_plotlines_and_12_corporate_docs_anti_hallucination() -> None:
    truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    checks = truth["plotline_checks"]
    assert all(checks.values()), f"Plotline check failed: {checks}"

    # Plotline 2: exact 2 North churned KAs totaling 325.0 wan
    churned = truth["q3_north_churned_kas"]
    assert len(churned) == 2
    assert sum(c["lost_arr_wan"] for c in churned) == pytest.approx(325.0, abs=1e-2)

    expected_docs = [
        "01_company_policy_pricing_and_delivery_redlines.md",
        "02_2024Q1_qbr_minutes.md",
        "03_2024Q2_qbr_minutes_action_items.md",
        "04_2024Q3_east_region_review.md",
        "05_2024Q3_north_region_review.md",
        "06_2024Q3_south_west_region_review.md",
        "07_2024Q3_rd_release_and_incident_postmortem.md",
        "08_2024Q3_delivery_operations_report.md",
        "09_2024Q3_cs_churn_and_q4_risk_watch.md",
        "10_2024Q3_competitor_intelligence_brief.md",
        "11_2024Q3_hr_org_efficiency_report.md",
        "12_2024Q3_admin_it_compliance_notice.md",
    ]
    combined = ""
    for fname in expected_docs:
        doc_path = DOCS_DIR / fname
        assert doc_path.is_file(), f"Missing corporate doc: {doc_path}"
        text = doc_path.read_text(encoding="utf-8")
        # Anti-hallucination invariant: South Sept sales expense spike MUST NOT be explained in any doc!
        assert "GL-202409-S9901" not in text
        assert "GL-202409-S9902" not in text
        assert "126.34" not in text
        assert "46.39" not in text
        assert "38 万" not in text and "38万" not in text
        assert "华南区域会展合作商" not in text
        combined += "\n" + text

    for required_entity in [
        "POL-FIN-OPS-2024-V2",
        "AI-2024Q2-02",
        "华北钢铁数联",
        "PRJ-2024Q3-N01",
        "华智外包科技",
        "中辰物流集团",
        "京华智造科技",
        "宏远冷链物流",
        "V3.2",
        "云帆数据",
    ]:
        assert required_entity in combined
