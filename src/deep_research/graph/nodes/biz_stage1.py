"""Deterministic Stage 1 node for Enterprise Business Operations Analysis (biz_ops).

Runs in ~100ms with zero LLM tokens:
1. Loads uploaded CSVs or read-only SQLite DB via EnterpriseDataStore.
2. Executes pre-run accounting audit + 18-metric scorecard + 4 zero-residual bridges
   + 6 anomaly detectors (drilling down to GL vouchers / projects / telemetry / KAs)
   + default What-If simulations via SaasOpsAnalyzer.
3. Renders 4 consulting-grade executive charts (Docker matplotlib PNG if available,
   else crisp zero-dependency vector SVG fallback).
4. Emits grounded deterministic EvidenceNotes (`biz_scorecard`, `biz_bridges`,
   `biz_anomalies`, `biz_whatif`) and stores serialized `ops_snapshot` in ResearchState.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from deep_research.core.schemas import EvidenceNote, GroundedClaim
from deep_research.domain import (
    EnterpriseDataStore,
    OpsAnalysisSnapshot,
    SaasOpsAnalyzer,
    build_docker_matplotlib_script,
    load_metric_dictionary,
    render_executive_chart_suite_svg,
)
from deep_research.graph.state import ResearchState
from deep_research.services.interfaces import ServiceContainer

logger = logging.getLogger(__name__)


def _render_charts(
    snapshot: OpsAnalysisSnapshot,
    services: ServiceContainer,
) -> dict[str, str]:
    """Render 4 consulting-grade charts; prefer Docker 300-DPI PNG, fall back cleanly to SVG."""
    chart_root = Path(services.settings.sandbox.chart_output_root)
    run_tag = f"biz_{uuid.uuid4().hex[:8]}"
    out_dir = chart_root / run_tag

    # Prefer Docker PNG rendering when Docker mode is active (best for Word/PDF embedding)
    # The Docker script assumes a complete four-chart dataset. Partial uploads use
    # the SVG renderer below, which emits only charts backed by available inputs.
    if services.settings.sandbox.mode == "docker" and {
        "gm_vs_budget_bridge", "arr_bridge"
    }.issubset(snapshot.bridges) and "budget_attainment_rev" not in snapshot.unavailable_metrics:
        try:
            script = build_docker_matplotlib_script(snapshot)
            exec_res = services.sandbox.execute(script, input_files=[])
            if exec_res.success and exec_res.chart_paths:
                mapped: dict[str, str] = {}
                for raw_path in exec_res.chart_paths:
                    stem = Path(raw_path).stem
                    mapped[stem] = raw_path.replace("\\", "/")
                if len(mapped) >= 3:
                    return mapped
        except Exception as exc:  # noqa: BLE001
            logger.warning("Docker biz_charts PNG rendering failed, falling back to SVG: %s", exc)

    # Zero-dependency high-precision vector SVG fallback (always succeeds)
    svg_map = render_executive_chart_suite_svg(snapshot, out_dir)
    return {k: str(v).replace("\\", "/") for k, v in svg_map.items()}


def _build_stage1_notes(
    snapshot: OpsAnalysisSnapshot,
    chart_map: dict[str, str],
) -> list[EvidenceNote]:
    """Package deterministic Stage 1 outputs into 4 auditable EvidenceNote cards."""
    def fmt(value: float | None, *, unit: str = "", percent: bool = False, signed: bool = False) -> str:
        if value is None:
            return "未计算"
        number = value * 100 if percent else value
        return (f"{number:+.2f}" if signed else f"{number:.2f}") + unit

    # 1. Executive Scorecard + Data Audit
    kpi_lines = []
    for k in snapshot.executive_kpis:
        val_s = f"{k.actual * 100:.2f}%" if k.unit == "%" else f"{k.actual:,.2f} {k.unit}"
        bud_s = (
            f"{k.budget * 100:.2f}%"
            if (k.budget is not None and k.unit == "%")
            else (f"{k.budget:,.2f}" if k.budget is not None else "—")
        )
        att_s = f"{k.attainment * 100:.2f}%" if k.attainment is not None else "—"
        vs_bud_s = (
            f"{k.vs_budget * 100:+.2f} pct"
            if (k.vs_budget is not None and k.unit == "%")
            else (f"{k.vs_budget:+,.2f} {k.unit}" if k.vs_budget is not None else "—")
        )
        kpi_lines.append(
            f"{k.name}({k.metric_id}): 实际={val_s} | 预算={bud_s} | 偏差={vs_bud_s} | 达成={att_s} | 灯色={k.traffic_light or '未判定'}"
        )

    reg_lines = [
        (
            f"{r.region}: 营收={r.revenue_wan:.2f}万(预算{fmt(r.budget_revenue_wan, unit='万')}, 达成{fmt(r.budget_attainment_rev, unit='%', percent=True)}, 缺口{fmt(r.revenue_gap_wan, unit='万', signed=True)}) | "
            f"毛利率={r.gross_margin*100:.2f}%(vs预算{fmt(r.gross_margin_vs_budget_pct, unit='pct', percent=True, signed=True)}) | "
            f"外包费={r.outsource_cost_wan:.2f}万(占比{r.outsource_cost_ratio*100:.2f}%) | "
            f"营业利润={r.operating_profit_wan:.2f}万 | NDR={fmt(r.ndr, unit='%', percent=True)} | GRR={fmt(r.grr, unit='%', percent=True)} | "
            f"折扣={fmt(r.avg_discount_rate)} | 逾期60天+={fmt(r.overdue_ar_60d_ratio, unit='%', percent=True)} | DSO={r.dso_days:.1f}天"
        )
        for r in snapshot.regions
    ]
    seg_lines = [
        (
            f"{s.region}-{s.product_line}: 营收={s.revenue_wan:.2f}万(达成{fmt(s.budget_attainment_rev, unit='%', percent=True)}, 缺口{fmt(s.revenue_gap_wan, unit='万', signed=True)}) | "
            f"毛利率={s.gross_margin*100:.2f}% | 外包率={s.outsource_cost_ratio*100:.2f}% | 营业利润={s.operating_profit_wan:.2f}万"
        )
        for s in snapshot.segments
    ]

    heatmap_paths = [chart_map["revenue_budget_heatmap"]] if "revenue_budget_heatmap" in chart_map else []
    scorecard_claims: list[GroundedClaim] = []
    for line in kpi_lines:
        scorecard_claims.append(
            GroundedClaim(
                claim=line,
                evidence_text=line,
                derived_reasoning=f"Stage 1 确定性指标计算引擎（{snapshot.analysis_quarter}）",
                file_id=snapshot.source_label,
                section_path="高管核心 KPI",
            )
        )
    for line in reg_lines:
        scorecard_claims.append(
            GroundedClaim(
                claim=line,
                evidence_text=line,
                derived_reasoning=f"Stage 1 大区维度汇总核算（{snapshot.analysis_quarter}）",
                file_id=snapshot.source_label,
                section_path="大区核算明细",
            )
        )
    for line in seg_lines:
        scorecard_claims.append(
            GroundedClaim(
                claim=line,
                evidence_text=line,
                derived_reasoning=f"Stage 1 区域×产品线汇总核算（{snapshot.analysis_quarter}）",
                file_id=snapshot.source_label,
                section_path="区域×产品线明细",
            )
        )
    note_scorecard = EvidenceNote(
        source_id="biz_scorecard",
        task_id="STAGE1_SCORECARD",
        agent_type="data_analysis",
        source_ref=f"{snapshot.source_label} | 口径字典 saas_ops | {snapshot.analysis_quarter}",
        key_findings=(
            f"前置数据体检状态：{snapshot.audit.overall_status}（{snapshot.audit.tables_loaded}/{snapshot.audit.tables_expected}张表，"
            f"{snapshot.audit.total_rows:,}行）。\n"
            + ("未计算指标：" + "；".join(f"{k}（{v}）" for k, v in snapshot.unavailable_metrics.items()) + "。\n" if snapshot.unavailable_metrics else "")
            + "\n".join(kpi_lines[:10])
        ),
        raw_quotes=kpi_lines + ["--- 大区明细 ---"] + reg_lines + ["--- 区域×产品线明细 ---"] + seg_lines,
        grounded_claims=scorecard_claims,
        chart_paths=heatmap_paths,
        generated_code="# Deterministic Engine: SaasOpsAnalyzer(store).analyze() using configs/domains/saas_ops/metrics.yaml",
        status="partial" if snapshot.unavailable_metrics else "found",
    )

    # 2. Zero-Residual Bridges
    bridge_lines = []
    bridge_claims: list[GroundedClaim] = []
    for b in snapshot.bridges.values():
        steps_txt = " | ".join(
            f"{st.label}: {st.delta:+.2f}{b.unit}" for st in b.steps
        )
        line = (
            f"{b.title}: {b.start_label}={b.start_value:.2f} -> [{steps_txt}] -> {b.end_label}={b.end_value:.2f} (残差={b.residual:.4f})"
        )
        bridge_lines.append(line)
        bridge_claims.append(
            GroundedClaim(
                claim=line,
                evidence_text=line,
                derived_reasoning="零残差财务归因桥图引擎确定性分解",
                file_id=snapshot.source_label,
                section_path=b.title,
            )
        )
    bridge_charts = [
        chart_map[k]
        for k in ("gm_waterfall", "arr_bridge")
        if k in chart_map
    ]
    note_bridges = EvidenceNote(
        source_id="biz_bridges",
        task_id="STAGE1_BRIDGES",
        agent_type="data_analysis",
        source_ref=f"{snapshot.source_label} | 零残差财务归因桥图引擎",
        key_findings="\n".join(bridge_lines) if bridge_lines else "缺少可计算的归因桥。",
        raw_quotes=bridge_lines,
        grounded_claims=bridge_claims,
        chart_paths=bridge_charts,
        generated_code="# Zero-residual Mix-Rate GM Bridge, Cost-Factor GM Bridge, Revenue Budget Bridge & ARR Bridge",
        status="found" if bridge_lines else "partial",
    )

    # 3. Prioritized Anomalies + Deep Operational Drilldowns
    anom_lines = []
    drill_quotes = []
    anom_claims: list[GroundedClaim] = []
    for a in snapshot.anomalies:
        summary_line = f"[{a.severity.upper()}] {a.anomaly_id} | {a.headline} | {a.quantified_impact}"
        anom_lines.append(summary_line)
        evidence_body = summary_line
        if a.drilldown_evidence:
            drill_txt = f"{a.anomaly_id} 底层穿透明细: {a.drilldown_evidence[:5]}"
            drill_quotes.append(drill_txt)
            evidence_body = f"{summary_line}\n{drill_txt}"
        anom_claims.append(
            GroundedClaim(
                claim=summary_line,
                evidence_text=evidence_body,
                derived_reasoning=f"异常规则 {a.category}（{a.region}/{a.product_line}）",
                file_id=snapshot.source_label,
                section_path=f"异常 {a.anomaly_id}",
            )
        )

    outsource_charts = [chart_map["regional_outsource_redline"]] if "regional_outsource_redline" in chart_map else []
    note_anomalies = EvidenceNote(
        source_id="biz_anomalies",
        task_id="STAGE1_ANOMALIES",
        agent_type="data_analysis",
        source_ref=f"{snapshot.source_label} | 重要性阈值异常侦测与总账/项目/高危KA穿透",
        key_findings="\n".join(anom_lines) if anom_lines else "当前可用数据未触发异常；未上传数据对应的规则未运行。",
        raw_quotes=anom_lines + drill_quotes,
        grounded_claims=anom_claims,
        chart_paths=outsource_charts,
        generated_code="# Materiality anomaly rules: mean_masking, outsource_overrun, retention_discount, ar_aging, monthly_gl_spike, at_risk_ka",
        status="found" if anom_lines else "partial",
    )

    # 4. Deterministic What-If Simulations + Q4 At-Risk KA Watchlist
    whatif_lines = [f"{w.title}: {w.summary}" for w in snapshot.default_what_if]
    ka_lines = [
        (
            f"高危KA {k.customer_id} {k.customer_name} ({k.region}/{k.product_line}): "
            f"ARR={k.arr_wan:.2f}万 | 到期={k.renewal_date} | 健康度={k.health_score} | "
            f"近90天P1工单={k.p1_tickets_90d} | 竞品={k.competitor_involved} | 销售={k.account_owner}"
        )
        for k in snapshot.q4_at_risk_kas
    ]
    whatif_claims: list[GroundedClaim] = [
        GroundedClaim(
            claim=line,
            evidence_text=line,
            derived_reasoning="确定性 What-If 敏感性测算引擎",
            file_id=snapshot.source_label,
            section_path="What-If 测算",
        )
        for line in whatif_lines
    ]
    if snapshot.q4_at_risk_ka_total_arr_wan is not None and snapshot.q4_at_risk_kas:
        total_line = f"Q4 高危 KA 合计风险 ARR: {snapshot.q4_at_risk_ka_total_arr_wan:.2f} 万元（共 {len(snapshot.q4_at_risk_kas)} 家）"
        whatif_claims.append(
            GroundedClaim(
                claim=total_line,
                evidence_text=total_line,
                derived_reasoning="CRM 合同到期风险汇总",
                file_id=snapshot.source_label,
                section_path="Q4 高危 KA 汇总",
            )
        )
    for line in ka_lines:
        whatif_claims.append(
            GroundedClaim(
                claim=line,
                evidence_text=line,
                derived_reasoning="CRM 高危到期 KA 客户明细",
                file_id=snapshot.source_label,
                section_path="Q4 高危 KA 明细",
            )
        )
    note_whatif = EvidenceNote(
        source_id="biz_whatif",
        task_id="STAGE1_WHATIF",
        agent_type="data_analysis",
        source_ref=f"{snapshot.source_label} | 确定性 What-If 敏感性测算与 Q4 保盘清单",
        key_findings="\n".join(whatif_lines) if whatif_lines else "暂无默认 What-If 测算项。",
        raw_quotes=whatif_lines + ([f"Q4 高危 KA 合计风险 ARR: {snapshot.q4_at_risk_ka_total_arr_wan:.2f} 万元"] if snapshot.q4_at_risk_ka_total_arr_wan is not None else []) + ka_lines,
        grounded_claims=whatif_claims,
        chart_paths=[],
        generated_code="# WhatIfSimulator: outsource_cap, ka_retention, discount_floor",
        status="found" if whatif_lines or ka_lines else "partial",
    )

    return [note_scorecard, note_bridges, note_anomalies, note_whatif]


def make_biz_stage1_node(services: ServiceContainer):
    """Create the deterministic Stage 1 business operations calculation node."""

    def biz_stage1_node(state: ResearchState) -> dict[str, Any]:
        uploaded_files = state.get("uploaded_files", [])
        # 取业务领域 ID；没指定或值为空时使用 "saas_ops"
        domain_id = state.get("domain_id") or "saas_ops"
        # 加载这个领域的指标口径字典，后续读取和计算数据时使用。
        mdict = load_metric_dictionary(domain_id)

        tabular_paths = [
            f.file_path
            for f in uploaded_files
            if f.file_type in {"csv", "sqlite"}
        ]
        if not tabular_paths:
            return {
                "ops_snapshot": None,
                "unexplained_anomaly_ids": [],
                "run_errors": ["[biz_stage1] 未检测到可用的结构化业财表（CSV 或 SQLite 数据库），跳过确定性 Stage 1。"],
            }

        try:
            # 根据文件路径和指标字典建立 EnterpriseDataStore，让分析器能按表读取这些数据。
            store = EnterpriseDataStore.from_file_paths(tabular_paths, metrics=mdict)
            # 检查是否存在必需的 financial_monthly 表。没有就提前返回，并记录原因。
            if not store.has_table("financial_monthly"):
                return {
                    "ops_snapshot": None,
                    "unexplained_anomaly_ids": [],
                    "run_errors": ["[biz_stage1] 上传的表格中未包含标准 financial_monthly 表，跳过确定性 Stage 1。"],
                }
            # 真正执行经营分析：`SaasOpsAnalyzer(store).analyze(...)`。
            # 分析季度来自 state["analysis_quarter"]；结果 snapshot 包含指标、异常、归因桥、情景测算等结构化数据。
            snapshot = SaasOpsAnalyzer(store).analyze(quarter=state.get("analysis_quarter"))
            # 根据结果生成图表，得到“图表名称 → 文件路径”的 chart_map
            chart_map = _render_charts(snapshot, services)
            # 把分析结果和图表路径整理成 4 张 EvidenceNote 证据卡，赋给 stage1_notes。
            stage1_notes = _build_stage1_notes(snapshot, chart_map)
            # 用 Pydantic 的 model_dump() 把 snapshot 转成普通字典，便于放进图状态。
            snapshot_dict = snapshot.model_dump()
            # 把图表路径也附加到这个快照字典里。
            snapshot_dict["chart_paths"] = chart_map

            # Flag anomalies that require explicit verification markers if Stage 2 docs are silent
            unexplained_candidates = [
                a.anomaly_id
                for a in snapshot.anomalies
                if a.category == "monthly_gl_spike" and a.requires_verification_if_unexplained
            ]

            return {
                "analysis_quarter": snapshot.analysis_quarter,
                "ops_snapshot": snapshot_dict,
                "unexplained_anomaly_ids": unexplained_candidates,
                "research_notes": stage1_notes,
            }
        except Exception as exc:
            logger.exception("Stage 1 deterministic analysis failed")
            return {
                "ops_snapshot": None,
                "unexplained_anomaly_ids": [],
                "run_errors": [f"[biz_stage1] 确定性经分引擎执行异常: {exc}"],
            }

    return biz_stage1_node
