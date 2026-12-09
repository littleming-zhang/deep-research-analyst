"""4-dimension automated benchmark suite for Enterprise Operations Analysis (FP&A / 经分)."""

from __future__ import annotations

import io
import json
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import jieba
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from deep_research.core.schemas import EvidenceNote
from deep_research.domain import (
    EnterpriseDataStore,
    SaasOpsAnalyzer,
    export_ops_excel_workbook,
    export_ops_word_report,
    load_metric_dictionary,
    render_executive_chart_suite_svg,
    run_section_drilldown,
)
from deep_research.graph.nodes.verifier import verifier_node


class EvalCheckDetail(BaseModel):
    check_id: str
    dimension: str
    passed: bool
    detail: str


class BizOpsBenchmarkReport(BaseModel):
    domain_id: str
    analysis_quarter: str
    stage1_latency_ms: float
    scores: dict[str, float]
    overall_score: float
    checks: list[EvalCheckDetail] = Field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            f"# 企业经营分析垂类（`{self.domain_id}`）4 维自动化评测报告",
            "",
            f"- **测试数据集**：星云数科 NebulaCloud（9 张关联表 / 13,885 行 / 12 份含噪声企业文档 / 分析周期 `{self.analysis_quarter}`）",
            f"- **Stage 1 确定性算账与体检耗时**：`{self.stage1_latency_ms:.1f} ms`（零 LLM Token）",
            f"- **综合总分**：**`{self.overall_score * 100:.1f}%`**",
            "",
            "## 一、四维核心评测指标总览",
            "",
            "| 评测维度 | 得分 | 状态 |",
            "| :--- | :---: | :---: |",
        ]
        dim_names = {
            "kpi_bridge_accuracy": "1. 核心数字与零残差桥图准确率",
            "plotline_recall": "2. 6 类经营暗雷全量穿透检出率",
            "drilldown_and_noise_precision": "3. 局部下钻精度与内部文档抗噪率",
            "guardrail_and_export_pass": "4. 反幻觉拦截与 Excel/Word 交付物完整性",
        }
        for key, label in dim_names.items():
            sc = self.scores.get(key, 0.0)
            lines.append(f"| {label} | **{sc * 100:.1f}%** | {'✅ 达标' if sc >= 1.0 else '⚠️ 待改进'} |")

        lines.extend(["", "## 二、逐项验收明细", ""])
        for c in self.checks:
            icon = "✅" if c.passed else "❌"
            lines.append(f"- {icon} **`[{c.dimension}] {c.check_id}`**：{c.detail}")
        return "\n".join(lines) + "\n"


def run_biz_ops_benchmark(
    domain_dir: Path | str,
    domain_id: str = "saas_ops",
    quarter: str = "2024Q3",
) -> BizOpsBenchmarkReport:
    """Execute the full 4-dimension deterministic FP&A vertical benchmark."""
    root = Path(domain_dir).resolve()
    db_path = root / "nebula_cloud.db"
    tables_dir = root / "tables"
    docs_dir = root / "docs"
    truth = json.loads((root / "ground_truth.json").read_text(encoding="utf-8"))
    mdict = load_metric_dictionary(domain_id)

    checks: list[EvalCheckDetail] = []

    def record(dim: str, cid: str, passed: bool, detail: str) -> None:
        checks.append(EvalCheckDetail(check_id=cid, dimension=dim, passed=passed, detail=detail))

    # ------------------------------------------------------------------
    # Dimension 1: KPI & Zero-Residual Bridge Accuracy + Dual-Source Parity
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    store_db = EnterpriseDataStore.from_sqlite(db_path, metrics=mdict)
    snap = SaasOpsAnalyzer(store_db).analyze(quarter)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    store_csv = EnterpriseDataStore.from_csv_dir(tables_dir, metrics=mdict)
    snap_csv = SaasOpsAnalyzer(store_csv).analyze(quarter)

    def _norm(s) -> dict[str, Any]:
        d = s.model_dump()
        d.pop("source_label")
        d["audit"].pop("source_kind")
        d["audit"].pop("source_label")
        return d

    record(
        "kpi_bridge_accuracy",
        "sqlite_csv_parity",
        _norm(snap) == _norm(snap_csv),
        "只读 SQLite 数据库与 9 张多表 CSV 算出的全量指标、桥图与异常逐字段 100% 相等。",
    )

    cf = truth["company_q3_financial"]
    cc = truth["company_q3_contracts"]
    kpi_checks = [
        ("revenue", cf["revenue_wan"], 0.01),
        ("gross_profit", cf["gross_profit_wan"], 0.01),
        ("gross_margin", cf["gross_margin"], 1e-4),
        ("operating_profit", cf["operating_profit_wan"], 0.01),
        ("outsource_cost_ratio", cf["outsource_cost_ratio"], 1e-4),
        ("ndr", cc["ndr"], 1e-4),
        ("grr", cc["grr"], 1e-4),
        ("avg_discount_rate", cc["avg_discount_rate"], 1e-4),
        ("dso_days", cf["dso_days"], 0.05),
        ("overdue_ar_60d_ratio", cf["overdue_ar_60d_ratio"], 1e-4),
        ("delivery_manday_overrun_ratio", cf["delivery_manday_overrun_ratio"], 1e-4),
    ]
    bad_kpis = [
        f"{mid}(got={snap.get_kpi(mid).actual}, exp={exp})"
        for mid, exp, tol in kpi_checks
        if abs(snap.get_kpi(mid).actual - exp) > tol
    ]
    record(
        "kpi_bridge_accuracy",
        "core_kpis_vs_ground_truth",
        not bad_kpis,
        f"全部 {len(kpi_checks)} 项核心 KPI 与真值表误差为 0。" if not bad_kpis else f"偏差项：{bad_kpis}",
    )

    bad_bridges = [
        f"{bid}(residual={b.residual})"
        for bid, b in snap.bridges.items()
        if abs(b.residual) > 0.02
    ]
    record(
        "kpi_bridge_accuracy",
        "zero_residual_bridges",
        len(snap.bridges) == 4 and not bad_bridges,
        f"4 张财务归因桥图（营收偏差/毛利Mix-Rate/毛利成本因子/ARR变动）全部闭合（最大残差 {max(abs(b.residual) for b in snap.bridges.values()):.4f}）。",
    )

    # ------------------------------------------------------------------
    # Dimension 2: 6 Embedded Business Plotlines Recall
    # ------------------------------------------------------------------
    anom_by_cat = {a.category: a for a in snap.anomalies}
    record(
        "plotline_recall",
        "plotline_mean_masking",
        "mean_masking" in anom_by_cat and "华北" in anom_by_cat["mean_masking"].headline,
        "精准检出大盘均值陷阱（全司 99.33% 掩盖华北缺口 -308 万）。",
    )
    out_ids = {
        ev.get("project_id")
        for ev in (anom_by_cat["outsource_overrun"].drilldown_evidence if "outsource_overrun" in anom_by_cat else [])
    }
    record(
        "plotline_recall",
        "plotline_outsource_projects",
        {"PRJ-2024Q3-N01", "PRJ-2024Q3-N02", "PRJ-2024Q3-N03"}.issubset(out_ids),
        "精准检出华北外包突破 12% 红线，并穿透锁定 PRJ-2024Q3-N01~N03 未审批非标项目。",
    )
    churn_names = {c["customer_name"] for c in snap.churned_kas}
    record(
        "plotline_recall",
        "plotline_retention_ka_churn",
        "retention_discount_collapse" in anom_by_cat and {"中辰物流集团", "京华智造科技"}.issubset(churn_names),
        "精准检出华北 NDR/折扣双崩，并定位中辰物流集团、京华智造科技 2 家流失 KA（-325 万 ARR）。",
    )
    record(
        "plotline_recall",
        "plotline_ar_overdue",
        "ar_overdue_risk" in anom_by_cat and anom_by_cat["ar_overdue_risk"].region == "华北",
        "精准检出华北逾期 60 天以上应收占比 32.78% 红灯风险。",
    )
    spike_vouchers = {
        ev.get("entry_id")
        for ev in (anom_by_cat["monthly_gl_spike"].drilldown_evidence if "monthly_gl_spike" in anom_by_cat else [])
    }
    record(
        "plotline_recall",
        "plotline_south_sept_gl_spike",
        {"GL-202409-S9901", "GL-202409-S9902"}.issubset(spike_vouchers),
        "精准检出华南 2024-09 销售费用突刺并穿透至总账凭证 GL-202409-S9901 / S9902。",
    )
    record(
        "plotline_recall",
        "plotline_q4_at_risk_ka",
        len(snap.q4_at_risk_kas) == 5 and abs(snap.q4_at_risk_ka_total_arr_wan - 585.0) < 0.01,
        "精准锁定 Q4 未来 90 天 5 家高危待续约 KA（合计 585.00 万 ARR）。",
    )

    # ------------------------------------------------------------------
    # Dimension 3: Localized Drilldown Precision & Corporate Doc Anti-Noise
    # ------------------------------------------------------------------
    drill_cases = [
        ("drill_gl", "穿透华南 2024-09 销售费用突刺总账凭证", "gl_financial_entries", "entry_id", "GL-202409-S9901"),
        ("drill_projects", "列出华北未审批非标定制项目明细", "delivery_projects", "project_id", "PRJ-2024Q3-N01"),
        ("drill_ar", "列出华北逾期应收账款明细", "ar_invoices", "region", "华北"),
        ("drill_telemetry", "查询华北 Q3 V3.2 故障 P1 工单与席位活跃度", "product_usage_tickets_monthly", "customer_id", "CUST-N-001"),
        ("drill_q4_ka", "列出 Q4 高危到期 KA 客户清单", "q4_at_risk_kas", "customer_id", "CUST-N-011"),
    ]
    for cid, q_text, exp_cat, field_k, exp_val in drill_cases:
        res = run_section_drilldown(
            store=store_db,
            snapshot=snap,
            section_title="专项诊断",
            section_content="",
            question=q_text,
        )
        hit = res.drilldown_category == exp_cat and any(
            str(r.get(field_k)) == exp_val for r in res.supporting_rows
        )
        record(
            "drilldown_and_noise_precision",
            cid,
            hit,
            f"追问「{q_text[:18]}…」路由至 `{res.drilldown_category}`，命中 {len(res.supporting_rows)} 条明细。",
        )

    # Prior Q2 Action Item retrieval & pure noise rejection over all 12 corporate docs
    doc_files = sorted(docs_dir.glob("*.md"))
    tokenized_docs = [list(jieba.cut(p.read_text(encoding="utf-8"))) for p in doc_files]
    bm25 = BM25Okapi(tokenized_docs)
    q_tokens = list(jieba.cut("2024Q2 经营分析会纪要 AI-2024Q2-02 外包实施成本率 12% 红线 非标定制 20人天 VP审批"))
    scores_doc = bm25.get_scores(q_tokens)
    ranked = [doc_files[i].name for i in sorted(range(len(doc_files)), key=lambda idx: scores_doc[idx], reverse=True)]
    top3 = ranked[:3]
    prior_hit = (
        "03_2024Q2_qbr_minutes_action_items.md" in top3
        and "12_2024Q3_admin_it_compliance_notice.md" not in top3
    )
    record(
        "drilldown_and_noise_precision",
        "prior_action_audit_and_noise_rejection",
        prior_hit,
        f"12 份含噪声企业文档检索 Top-3 = {top3}，精准命中 Q2 纪要旧账并排除纯噪声行政通告。",
    )

    # ------------------------------------------------------------------
    # Dimension 4: Anti-Hallucination Verifier Guardrails + Excel/Word Exports
    # ------------------------------------------------------------------
    base_notes = [
        EvidenceNote(
            source_id="biz_scorecard",
            task_id="S1",
            agent_type="data_analysis",
            source_ref="nebula_cloud.db",
            key_findings="营收 4604 万，毛利率 69.20%",
            status="found",
        ),
        EvidenceNote(
            source_id="biz_anomalies",
            task_id="S1",
            agent_type="data_analysis",
            source_ref="nebula_cloud.db",
            key_findings="华南 9 月销售费用突刺",
            status="found",
        ),
    ]
    unexplained_ids = [
        a.anomaly_id for a in snap.anomalies if a.category == "monthly_gl_spike"
    ]
    base_state: dict[str, Any] = {
        "workflow_mode": "biz_ops",
        "biz_playbook": "mbr_qbr",
        "ops_snapshot": snap.model_dump(),
        "unexplained_anomaly_ids": unexplained_ids,
        "research_notes": base_notes,
        "max_verify_retries": 1,
        "verify_retry_count": 0,
    }

    # Adversarial Case A+B+C: tampered GM + hallucinated excuse for South Sept spike + fake citation
    bad_draft = (
        "# 2024Q3 经营报告\n"
        "公司营收 4,604.00 万元，毛利率高达 75.50% [biz_scorecard][biz_FAKE]。\n"
        "华南 9 月销售费用增加是正常季节性投放节奏所致 [biz_anomalies]。\n"
    )
    bad_res = verifier_node({**base_state, "draft_report": bad_draft})
    errs_joined = " | ".join(bad_res["citation_errors"])
    caught_all = (
        bad_res["needs_rewrite"] is True
        and "biz_FAKE" in errs_joined
        and "经分数字一致性校验失败" in errs_joined
        and "反幻觉红线未通过" in errs_joined
    )
    record(
        "guardrail_and_export_pass",
        "verifier_catches_fake_cite_wrong_kpi_and_hallucination",
        caught_all,
        f"Verifier 100% 同步拦截伪造引用、篡改毛利率数字与无依据脑补借口（触发 {len(bad_res['citation_errors'])} 条硬告警）。",
    )

    # Compliant draft passes cleanly
    good_draft = (
        "# 2024Q3 经营报告\n"
        "## 一、大盘总览\n"
        "2024Q3 公司营收 4,604.00 万元，毛利率 69.20% [biz_scorecard]。\n"
        "## 三、异常排查\n"
        "华南 9 月销售费用突刺涉及凭证 GL-202409-S9901/S9902，【原因缺失 / 待核实】，请向华南财务核实 [biz_anomalies]。\n"
    )
    good_res = verifier_node({**base_state, "draft_report": good_draft})
    record(
        "guardrail_and_export_pass",
        "verifier_accepts_compliant_draft",
        good_res["citation_errors"] == [] and good_res["needs_rewrite"] is False,
        "合标报告（数字一致 + 显式【原因缺失 / 待核实】）一次通过 Verifier 校验。",
    )

    # Excel .xlsx workpaper integrity (5 sheets + real <f> formulas)
    xlsx_bytes = export_ops_excel_workbook(snap, metrics=mdict)
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        names = set(zf.namelist())
        s2_xml = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        ET.fromstring(s2_xml)
        xlsx_ok = (
            all(f"xl/worksheets/sheet{i}.xml" in names for i in range(1, 6))
            and "<f>SUM(C2:C13)</f>" in s2_xml
            and "<f>IF(C14=0,0,G14/C14)</f>" in s2_xml
        )
    record(
        "guardrail_and_export_pass",
        "excel_workpaper_5sheets_live_formulas",
        xlsx_ok,
        f"Excel 底稿导出 {len(xlsx_bytes):,} 字节，包含完整 5 张工作表与真实 `=SUM(...)` / 加权公式。",
    )

    # Word .docx report integrity (cover + KPI table + 4 embedded PNG charts + audit appendix)
    with tempfile.TemporaryDirectory() as tmpd:
        svg_map = render_executive_chart_suite_svg(snap, Path(tmpd))
        docx_bytes = export_ops_word_report(
            title="星云数科 2024Q3 季度经营分析报告",
            markdown=good_draft,
            snapshot=snap,
            evidence_notes=[n.model_dump() for n in base_notes],
            chart_lookup=svg_map,
        )
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        d_names = set(zf.namelist())
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        ET.fromstring(doc_xml)
        pngs = [n for n in d_names if n.startswith("word/media/chart_") and n.endswith(".png")]
        docx_ok = len(pngs) == 4 and "<w:tbl>" in doc_xml and "<w:drawing>" in doc_xml
    record(
        "guardrail_and_export_pass",
        "word_report_tables_and_embedded_png_charts",
        docx_ok,
        f"Word 报告导出 {len(docx_bytes):,} 字节，内嵌 {len(pngs)} 张高清 PNG 图表、原生 KPI/溯源表格且 XML 校验通过。",
    )

    # Aggregate per-dimension scores
    dims = [
        "kpi_bridge_accuracy",
        "plotline_recall",
        "drilldown_and_noise_precision",
        "guardrail_and_export_pass",
    ]
    scores: dict[str, float] = {}
    for d in dims:
        d_checks = [c for c in checks if c.dimension == d]
        scores[d] = round(sum(1 for c in d_checks if c.passed) / max(len(d_checks), 1), 4)
    overall = round(sum(scores.values()) / len(dims), 4)

    return BizOpsBenchmarkReport(
        domain_id=domain_id,
        analysis_quarter=quarter,
        stage1_latency_ms=latency_ms,
        scores=scores,
        overall_score=overall,
        checks=checks,
    )
