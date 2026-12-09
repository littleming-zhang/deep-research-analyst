"""Deterministic enterprise FP&A analytics, zero-residual bridges, anomaly detection & What-If engine."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, Field

from deep_research.domain.data_audit import DataAuditReport, run_data_audit
from deep_research.domain.data_source import EnterpriseDataStore
from deep_research.domain.metrics import MetricDictionary, TrafficLight

Severity = Literal["critical", "high", "medium"]


def _r2(val: float) -> float:
    return round(float(val), 2)


def _r4(val: float) -> float:
    return round(float(val), 4)


def _display(value: float | None, *, percent: bool = False, signed: bool = False, unit: str = "") -> str:
    if value is None:
        return "未计算"
    scaled = value * 100 if percent else value
    formatted = f"{scaled:+.2f}" if signed else f"{scaled:.2f}"
    return f"{formatted}{unit}"


def _prev_quarter(quarter: str) -> str:
    year = int(quarter[:4])
    q = int(quarter[-1])
    return f"{year - 1}Q4" if q == 1 else f"{year}Q{q - 1}"


def _next_quarter(quarter: str) -> str:
    year = int(quarter[:4])
    q = int(quarter[-1])
    return f"{year + 1}Q1" if q == 4 else f"{year}Q{q + 1}"


def _yoy_quarter(quarter: str) -> str:
    year = int(quarter[:4])
    return f"{year - 1}{quarter[4:]}"


def _quarter_months(quarter: str) -> list[str]:
    year = int(quarter[:4])
    q = int(quarter[-1])
    start_m = (q - 1) * 3 + 1
    return [f"{year}-{m:02d}" for m in range(start_m, start_m + 3)]


def _trailing_months(month: str, count: int = 3) -> list[str]:
    year, m = int(month[:4]), int(month[5:7])
    out: list[str] = []
    for _ in range(count):
        m -= 1
        if m == 0:
            m = 12
            year -= 1
        out.append(f"{year}-{m:02d}")
    return list(reversed(out))


# ---------------------------------------------------------------------------
# Structured Output Schemas (shared by LangGraph, Frontend Dashboard & Exports)
# ---------------------------------------------------------------------------


class KpiCard(BaseModel):
    metric_id: str
    name: str
    layer: str
    unit: str
    actual: float
    budget: float | None = None
    forecast: float | None = None
    prev_quarter: float | None = None
    prev_year: float | None = None
    attainment: float | None = None
    vs_budget: float | None = None
    qoq_change: float | None = None
    yoy_change: float | None = None
    traffic_light: TrafficLight | None = None
    formula: str = ""
    source_tables: list[str] = Field(default_factory=list)
    anti_confusion: str = ""


class RegionSnapshot(BaseModel):
    region: str
    revenue_wan: float
    budget_revenue_wan: float | None
    revenue_gap_wan: float | None
    budget_attainment_rev: float | None
    revenue_light: TrafficLight | None
    gross_profit_wan: float
    gross_margin: float
    budget_gross_margin: float | None
    gross_margin_vs_budget_pct: float | None
    gross_margin_light: TrafficLight | None
    outsource_cost_wan: float
    outsource_cost_ratio: float
    outsource_cost_qoq: float | None = None
    outsource_light: TrafficLight
    sales_expense_wan: float
    sales_expense_ratio: float
    operating_profit_wan: float
    cash_collection_ratio: float
    dso_days: float
    overdue_ar_60d_ratio: float | None
    delivery_manday_overrun_ratio: float | None
    revenue_per_hc_wan: float | None
    ndr: float | None
    ndr_light: TrafficLight | None
    grr: float | None
    new_customers: int | None
    new_acv_wan: float | None
    avg_discount_rate: float | None
    discount_light: TrafficLight | None


class SegmentSnapshot(BaseModel):
    region: str
    product_line: str
    revenue_wan: float
    budget_revenue_wan: float | None
    revenue_gap_wan: float | None
    budget_attainment_rev: float | None
    revenue_light: TrafficLight | None
    gross_profit_wan: float
    gross_margin: float
    budget_gross_margin: float | None
    gross_margin_vs_budget_pct: float | None
    gross_margin_light: TrafficLight | None
    outsource_cost_wan: float
    outsource_cost_ratio: float
    outsource_light: TrafficLight
    operating_profit_wan: float
    cash_collection_ratio: float
    dso_days: float


class BridgeStep(BaseModel):
    label: str
    delta: float
    kind: Literal["positive", "negative", "neutral"] = "neutral"


class WaterfallBridge(BaseModel):
    bridge_id: str
    title: str
    unit: str
    start_label: str
    start_value: float
    steps: list[BridgeStep] = Field(default_factory=list)
    end_label: str
    end_value: float
    residual: float = 0.0


class AnomalyBrief(BaseModel):
    anomaly_id: str
    category: str
    severity: Severity
    region: str
    product_line: str = "全产品线"
    metric_id: str
    headline: str
    quantified_impact: str
    drilldown_evidence: list[dict[str, Any]] = Field(default_factory=list)
    suggested_rag_queries: list[str] = Field(default_factory=list)
    requires_verification_if_unexplained: bool = True


class AtRiskKACard(BaseModel):
    customer_id: str
    customer_name: str
    industry: str
    region: str
    product_line: str
    arr_wan: float
    renewal_date: str
    health_score: int
    p1_tickets_90d: int
    competitor_involved: str
    account_owner: str
    avg_seat_util_q3: float | None = None
    avg_resolve_hours_q3: float | None = None


class WhatIfResult(BaseModel):
    scenario_id: str
    title: str
    assumptions: dict[str, Any]
    incremental_gp_wan: float = 0.0
    incremental_arr_wan: float = 0.0
    new_region_gm: float | None = None
    new_company_gm: float | None = None
    company_gm_uplift_pct: float = 0.0
    summary: str


class OpsAnalysisSnapshot(BaseModel):
    company: str
    analysis_quarter: str
    source_label: str
    audit: DataAuditReport
    unavailable_metrics: dict[str, str] = Field(default_factory=dict)
    executive_kpis: list[KpiCard] = Field(default_factory=list)
    regions: list[RegionSnapshot] = Field(default_factory=list)
    segments: list[SegmentSnapshot] = Field(default_factory=list)
    bridges: dict[str, WaterfallBridge] = Field(default_factory=dict)
    anomalies: list[AnomalyBrief] = Field(default_factory=list)
    unapproved_custom_projects: list[dict[str, Any]] = Field(default_factory=list)
    churned_kas: list[dict[str, Any]] = Field(default_factory=list)
    q4_at_risk_kas: list[AtRiskKACard] = Field(default_factory=list)
    q4_at_risk_ka_total_arr_wan: float | None = None
    ar_aging_by_region: dict[str, dict[str, float]] = Field(default_factory=dict)
    default_what_if: list[WhatIfResult] = Field(default_factory=list)

    def get_kpi(self, metric_id: str) -> KpiCard:
        for k in self.executive_kpis:
            if k.metric_id == metric_id:
                return k
        raise KeyError(f"KPI not found: {metric_id}")

    def format_stage1_brief(self) -> str:
        """Compact deterministic Markdown brief fed from Stage 1 into Stage 2 RAG/Web/Writer."""
        light_icon = {"green": "🟢", "yellow": "🟡", "red": "🔴", None: "—"}
        lines = [
            f"# {self.company} {self.analysis_quarter} 确定性经营算账与异常清单（Stage 1）",
            "",
            self.audit.format_markdown_summary(),
            "",
            "## 一、全司核心 KPI 记分卡（严格按口径字典计算）",
            "| 指标 | 实际值 | 预算/基线 | 达成/偏差 | 环比 | 状态 |",
            "|---|---:|---:|---:|---:|:---:|",
        ]
        for k in self.executive_kpis:
            act_s = f"{k.actual * 100:.2f}%" if k.unit == "%" else f"{k.actual:,.2f} {k.unit}"
            bud_s = "—"
            if k.budget is not None:
                bud_s = f"{k.budget * 100:.2f}%" if k.unit == "%" else f"{k.budget:,.2f}"
            att_s = "—"
            if k.attainment is not None:
                att_s = f"{k.attainment * 100:.2f}%"
            elif k.vs_budget is not None:
                att_s = f"{k.vs_budget * 100:+.2f}pct" if k.unit == "%" else f"{k.vs_budget:+.2f}"
            qoq_s = "—"
            if k.qoq_change is not None:
                qoq_s = f"{k.qoq_change * 100:+.2f}%"
            lines.append(
                f"| {k.name} (`{k.metric_id}`) | {act_s} | {bud_s} | {att_s} | {qoq_s} | {light_icon[k.traffic_light]} |"
            )

        if self.unavailable_metrics:
            unavailable = "；".join(f"{metric_id}：{reason}" for metric_id, reason in self.unavailable_metrics.items())
            lines.extend(["", f"**未计算的指标**：{unavailable}"])

        lines.extend(["", "## 二、各大区经营快照"])
        for r in self.regions:
            lines.append(
                f"- **{r.region}**：营收 `{r.revenue_wan:.2f}万`（预算 `{_display(r.budget_revenue_wan, unit='万')}`，达成 `{_display(r.budget_attainment_rev, percent=True, unit='%')}`，缺口 `{_display(r.revenue_gap_wan, signed=True, unit='万')}`）"
                f" | 毛利率 `{r.gross_margin*100:.2f}%`（vs预算 `{_display(r.gross_margin_vs_budget_pct, percent=True, signed=True, unit='pct')}`）"
                f" | 外包率 `{r.outsource_cost_ratio*100:.2f}%`（`{r.outsource_cost_wan:.2f}万`）"
                f" | NDR `{_display(r.ndr, percent=True, unit='%')}` | 折扣 `{_display(r.avg_discount_rate)}` | 逾期60天+ `{_display(r.overdue_ar_60d_ratio, percent=True, unit='%')}`"
            )

        lines.extend(["", "## 三、系统自动侦测的高优先级异常清单（供 Stage 2 跨文档破案）"])
        for a in self.anomalies:
            lines.append(
                f"- **[{a.severity.upper()}] {a.anomaly_id} | {a.headline}**\n"
                f"  - 量化影响：{a.quantified_impact}\n"
                f"  - 建议追查方向：{'；'.join(a.suggested_rag_queries)}"
            )

        lines.extend(["", "## 四、确定性 What-If 止血测算"])
        for w in self.default_what_if:
            lines.append(f"- **{w.title}**：{w.summary}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deterministic Analyzer + What-If Simulator
# ---------------------------------------------------------------------------


class WhatIfSimulator:
    """Deterministic sensitivity simulator bound to a computed OpsAnalysisSnapshot."""

    def __init__(self, snapshot: OpsAnalysisSnapshot) -> None:
        self.snapshot = snapshot

    def simulate_outsource_cap(
        self,
        region: str = "华北",
        target_outsource_ratio: float = 0.12,
    ) -> WhatIfResult:
        reg_snap = next((r for r in self.snapshot.regions if r.region == region), None)
        if reg_snap is None:
            raise ValueError(f"Unknown region: {region}")
        comp_rev = self.snapshot.get_kpi("revenue").actual
        comp_gp = self.snapshot.get_kpi("gross_profit").actual
        comp_gm = self.snapshot.get_kpi("gross_margin").actual

        target_cost = reg_snap.revenue_wan * target_outsource_ratio
        saved = max(0.0, reg_snap.outsource_cost_wan - target_cost)
        new_reg_gp = reg_snap.gross_profit_wan + saved
        new_reg_gm = new_reg_gp / reg_snap.revenue_wan if reg_snap.revenue_wan else 0.0
        new_comp_gm = (comp_gp + saved) / comp_rev if comp_rev else 0.0
        uplift = new_comp_gm - comp_gm

        return WhatIfResult(
            scenario_id=f"whatif_outsource_{region}",
            title=f"严控{region}外包率至 {target_outsource_ratio * 100:.1f}% 红线",
            assumptions={"region": region, "target_outsource_ratio": _r4(target_outsource_ratio)},
            incremental_gp_wan=_r2(saved),
            new_region_gm=_r4(new_reg_gm),
            new_company_gm=_r4(new_comp_gm),
            company_gm_uplift_pct=_r4(uplift),
            summary=(
                f"若将{region}外包实施成本率从 {reg_snap.outsource_cost_ratio * 100:.2f}% 压降至 "
                f"{target_outsource_ratio * 100:.1f}%，按当季营收基数可节约外包费 {_r2(saved):.2f} 万元，"
                f"{region}毛利率提升至 {new_reg_gm * 100:.2f}%，拉动全司毛利率提升 {uplift * 100:+.2f} pct 至 {new_comp_gm * 100:.2f}%。"
            ),
        )

    def simulate_ka_retention(
        self,
        retain_count: int = 4,
        customer_ids: list[str] | None = None,
    ) -> WhatIfResult:
        if self.snapshot.q4_at_risk_ka_total_arr_wan is None:
            raise ValueError("缺少客户合同数据，无法计算 KA 保盘情景")
        candidates = list(self.snapshot.q4_at_risk_kas)
        if customer_ids:
            selected = [c for c in candidates if c.customer_id in set(customer_ids)]
        else:
            # Highest ARR priority first
            selected = sorted(candidates, key=lambda c: c.arr_wan, reverse=True)[: max(0, retain_count)]
        saved_arr = sum(c.arr_wan for c in selected)
        names = "、".join(c.customer_name for c in selected)
        return WhatIfResult(
            scenario_id="whatif_ka_retention",
            title=f"Q4 保盘专班挽回 {len(selected)}/{len(candidates)} 家高危 KA",
            assumptions={
                "retain_count": len(selected),
                "customers": [c.customer_id for c in selected],
            },
            incremental_arr_wan=_r2(saved_arr),
            summary=(
                f"若 Q4 保盘专班成功挽回 {len(selected)} 家高危 KA（{names}），"
                f"可直接守住存量 ARR {_r2(saved_arr):.2f} 万元（占全部高危风险池 {self.snapshot.q4_at_risk_ka_total_arr_wan:.2f} 万元的 "
                f"{(saved_arr / self.snapshot.q4_at_risk_ka_total_arr_wan * 100) if self.snapshot.q4_at_risk_ka_total_arr_wan else 0.0:.1f}%）。"
            ),
        )

    def simulate_discount_floor(
        self,
        region: str = "华北",
        target_discount_rate: float = 0.85,
    ) -> WhatIfResult:
        reg_snap = next((r for r in self.snapshot.regions if r.region == region), None)
        if reg_snap is None:
            raise ValueError(f"Unknown region: {region}")
        cur_disc = reg_snap.avg_discount_rate
        if cur_disc is None:
            raise ValueError(f"{region}缺少新签折扣数据，无法计算折扣情景")
        cur_new_arr = reg_snap.new_acv_wan * reg_snap.new_customers
        if cur_disc <= 0 or target_discount_rate <= cur_disc:
            delta_arr = 0.0
        else:
            list_price_equiv = cur_new_arr / cur_disc
            delta_arr = list_price_equiv * (target_discount_rate - cur_disc)

        # Incremental price recovery flows ~85% directly to gross profit on SaaS subscriptions
        inc_gp = delta_arr * 0.85
        comp_rev = self.snapshot.get_kpi("revenue").actual
        comp_gp = self.snapshot.get_kpi("gross_profit").actual
        comp_gm = self.snapshot.get_kpi("gross_margin").actual
        new_comp_gm = (comp_gp + inc_gp) / (comp_rev + delta_arr) if (comp_rev + delta_arr) else comp_gm
        return WhatIfResult(
            scenario_id=f"whatif_discount_{region}",
            title=f"恢复{region}新签折扣至 {target_discount_rate * 10:.1f} 折",
            assumptions={"region": region, "target_discount_rate": _r4(target_discount_rate)},
            incremental_gp_wan=_r2(inc_gp),
            incremental_arr_wan=_r2(delta_arr),
            new_company_gm=_r4(new_comp_gm),
            company_gm_uplift_pct=_r4(new_comp_gm - comp_gm),
            summary=(
                f"若将{region}新签加权折扣从 {cur_disc * 10:.2f} 折恢复至 {target_discount_rate * 10:.1f} 折（同刊例签单规模下），"
                f"单季可增厚新签 ARR {_r2(delta_arr):.2f} 万元、预计贡献毛利 {_r2(inc_gp):.2f} 万元。"
            ),
        )


class SaasOpsAnalyzer:
    """Pure-Python deterministic FP&A analyzer operating on an EnterpriseDataStore."""

    def __init__(self, store: EnterpriseDataStore) -> None:
        self.store = store
        self.metrics: MetricDictionary = store.metrics

    def analyze(self, quarter: str | None = None) -> OpsAnalysisSnapshot:
        # 检查表和字段是否齐全、主键是否重复，并核对总账与财务汇总、项目外包费与财务成本、合同 ARR 变动等是否对得上。
        audit = run_data_audit(self.store)
        # 优先用传入的 quarter，没有就用财务表中最新的实际季度，再没有才用配置默认季度
        target_q = quarter or audit.latest_actual_quarter or self.metrics.default_analysis_quarter
        # 上一季度，例如 2024Q3 → 2024Q2
        prev_q = _prev_quarter(target_q)
        # 去年同季，例如 2024Q3 → 2023Q3
        yoy_q = _yoy_quarter(target_q)
        # 下一季度，例如 2024Q3 → 2024Q4，用于续约预警。
        next_q = _next_quarter(target_q)

        financials = self.store.get_table("financial_monthly")
        budgets = self.store.get_table("budget_targets")
        contracts = self.store.get_table("customer_contracts")
        headcount = self.store.get_table("org_headcount")
        ar_invoices = self.store.get_table("ar_invoices")
        projects = self.store.get_table("delivery_projects")
        gl_entries = self.store.get_table("gl_financial_entries")
        usage_rows = self.store.get_table("product_usage_tickets_monthly")

        q_fin = [r for r in financials if r["quarter"] == target_q]
        p_fin = [r for r in financials if r["quarter"] == prev_q]
        y_fin = [r for r in financials if r["quarter"] == yoy_q]
        q_bud = [b for b in budgets if b["quarter"] == target_q]
        q_con = [c for c in contracts if c["quarter"] == target_q]
        contract_activity = any(
            c["event_type"] in {"renewal", "expansion", "contraction", "churn", "new"}
            for c in q_con
        )
        p_con = [c for c in contracts if c["quarter"] == prev_q]
        q_hc = [h for h in headcount if h["quarter"] == target_q]
        p_hc = [h for h in headcount if h["quarter"] == prev_q]
        q_proj = [p for p in projects if p["quarter"] == target_q]
        q_usage = [u for u in usage_rows if u["quarter"] == target_q]
        if not q_fin:
            raise ValueError(f"financial_monthly 中没有 {target_q} 的财务记录")

        budget_keys = {(b["month"], b["region"], b["product_line"]) for b in q_bud}
        fin_keys = {(r["month"], r["region"], r["product_line"]) for r in q_fin}
        budget_ready = budget_keys == fin_keys and all(float(b["budget_revenue_wan"]) > 0 for b in q_bud)

        # Canonical dimension ordering
        regions = self._ordered_unique([r["region"] for r in q_fin], ["华东", "华北", "华南", "西南"])
        products = self._ordered_unique([r["product_line"] for r in q_fin], ["企业SaaS", "数据中台", "AI分析插件"])

        comp_f = self._agg_fin(q_fin, q_bud)
        prev_f = self._agg_fin(p_fin, [b for b in budgets if b["quarter"] == prev_q]) if p_fin else None
        yoy_f = self._agg_fin(y_fin, []) if y_fin else None
        comp_c = self._agg_contracts(q_con)
        prev_c = self._agg_contracts(p_con) if p_con else None
        comp_hc = self._avg_hc(q_hc)
        prev_hc = self._avg_hc(p_hc) if p_hc else None
        comp_ar60 = self._overdue_60_ratio(ar_invoices)
        comp_overrun = self._manday_overrun(q_proj)

        unavailable: dict[str, str] = {}
        if not budget_ready or comp_f["budget_revenue_wan"] <= 0:
            unavailable["budget_attainment_rev"] = "目标季度预算缺失或未覆盖全部财务记录"
            budget_ready = False
        if not q_con:
            unavailable.update({mid: "目标季度合同表无记录" for mid in ("ending_arr", "ndr", "grr", "new_acv", "avg_discount_rate", "cac")})
        else:
            if not contract_activity:
                unavailable["ending_arr"] = "目标季度没有可计算 ARR 的合同事件"
            if comp_c["cohort_start_arr_wan"] <= 0:
                unavailable.update({mid: "没有可计算留存率的期初客户 ARR" for mid in ("ndr", "grr")})
            if comp_c["new_customers"] == 0:
                unavailable.update({mid: "目标季度没有新签客户" for mid in ("new_acv", "cac")})
            if sum(float(c["list_price_wan"]) for c in q_con if c["event_type"] == "new") <= 0:
                unavailable["avg_discount_rate"] = "没有可计算折扣率的新签标价"
        if comp_hc <= 0:
            unavailable["revenue_per_hc"] = "目标季度缺少有效人员编制"
        if not ar_invoices:
            unavailable["overdue_ar_60d_ratio"] = "未提供应收发票明细"
        if not q_proj or sum(int(p["planned_mandays"]) for p in q_proj) <= 0:
            unavailable["delivery_manday_overrun_ratio"] = "目标季度缺少可计算超支率的项目计划人天"

        # Build 18 executive KPI cards
        kpis = self._build_kpis(
            comp_f=comp_f,
            prev_f=prev_f,
            yoy_f=yoy_f,
            comp_c=comp_c,
            prev_c=prev_c,
            comp_hc=comp_hc,
            prev_hc=prev_hc,
            comp_ar60=comp_ar60,
            comp_overrun=comp_overrun,
            budget_ready=budget_ready,
        )
        kpis = [k for k in kpis if k.metric_id not in unavailable]

        # Build regional & segment snapshots
        region_snaps: list[RegionSnapshot] = []
        for reg in regions:
            reg_fin = [r for r in q_fin if r["region"] == reg]
            reg_bud_rows = [b for b in q_bud if b["region"] == reg]
            reg_budget = (
                bool(reg_fin)
                and {(r["month"], r["region"], r["product_line"]) for r in reg_fin}
                == {(b["month"], b["region"], b["product_line"]) for b in reg_bud_rows}
                and all(float(b["budget_revenue_wan"]) > 0 for b in reg_bud_rows)
            )
            rf = self._agg_fin(reg_fin, reg_bud_rows)
            rf_prev = self._agg_fin([r for r in p_fin if r["region"] == reg], []) if p_fin else None
            reg_contracts = [c for c in q_con if c["region"] == reg]
            rc = self._agg_contracts(reg_contracts)
            has_new_list_price = sum(
                float(c["list_price_wan"]) for c in reg_contracts if c["event_type"] == "new"
            ) > 0
            r_hc = self._avg_hc([h for h in q_hc if h["region"] == reg])
            reg_invoices = [i for i in ar_invoices if i["region"] == reg]
            reg_projects = [p for p in q_proj if p["region"] == reg]
            r_ar60 = self._overdue_60_ratio(reg_invoices) if reg_invoices else None
            r_over = self._manday_overrun(reg_projects) if reg_projects and sum(
                int(p["planned_mandays"]) for p in reg_projects
            ) > 0 else None
            out_qoq = (
                _r4((rf["outsource_cost_wan"] - rf_prev["outsource_cost_wan"]) / rf_prev["outsource_cost_wan"])
                if (rf_prev and rf_prev["outsource_cost_wan"] > 0)
                else None
            )
            region_snaps.append(
                RegionSnapshot(
                    region=reg,
                    revenue_wan=rf["revenue_wan"],
                    budget_revenue_wan=rf["budget_revenue_wan"] if reg_budget else None,
                    revenue_gap_wan=rf["revenue_gap_wan"] if reg_budget else None,
                    budget_attainment_rev=rf["budget_attainment_rev"] if reg_budget else None,
                    revenue_light=self.metrics.get_metric("budget_attainment_rev").thresholds.evaluate(
                        rf["budget_attainment_rev"]
                    ) if reg_budget else None,
                    gross_profit_wan=rf["gross_profit_wan"],
                    gross_margin=rf["gross_margin"],
                    budget_gross_margin=rf["budget_gross_margin"] if reg_budget else None,
                    gross_margin_vs_budget_pct=rf["gross_margin_vs_budget_pct"] if reg_budget else None,
                    gross_margin_light=self.metrics.get_metric("gross_margin").thresholds.evaluate(
                        rf["gross_margin_vs_budget_pct"]
                    ) if reg_budget else None,
                    outsource_cost_wan=rf["outsource_cost_wan"],
                    outsource_cost_ratio=rf["outsource_cost_ratio"],
                    outsource_cost_qoq=out_qoq,
                    outsource_light=self.metrics.get_metric("outsource_cost_ratio").thresholds.evaluate(
                        rf["outsource_cost_ratio"]
                    ),
                    sales_expense_wan=rf["sales_expense_wan"],
                    sales_expense_ratio=rf["sales_expense_ratio"],
                    operating_profit_wan=rf["operating_profit_wan"],
                    cash_collection_ratio=rf["cash_collection_ratio"],
                    dso_days=rf["dso_days"],
                    overdue_ar_60d_ratio=r_ar60,
                    delivery_manday_overrun_ratio=r_over,
                    revenue_per_hc_wan=_r2(rf["revenue_wan"] / r_hc) if r_hc else None,
                    ndr=rc["ndr"] if rc["cohort_start_arr_wan"] > 0 else None,
                    ndr_light=self.metrics.get_metric("ndr").thresholds.evaluate(rc["ndr"])
                    if rc["cohort_start_arr_wan"] > 0 else None,
                    grr=rc["grr"] if rc["cohort_start_arr_wan"] > 0 else None,
                    new_customers=rc["new_customers"] if reg_contracts else None,
                    new_acv_wan=rc["new_acv_wan"] if rc["new_customers"] else None,
                    avg_discount_rate=rc["avg_discount_rate"] if has_new_list_price else None,
                    discount_light=self.metrics.get_metric("avg_discount_rate").thresholds.evaluate(
                        rc["avg_discount_rate"]
                    ) if has_new_list_price else None,
                )
            )

        segment_snaps: list[SegmentSnapshot] = []
        for reg in regions:
            for prod in products:
                sf_rows = [r for r in q_fin if r["region"] == reg and r["product_line"] == prod]
                if not sf_rows:
                    continue
                sb_rows = [b for b in q_bud if b["region"] == reg and b["product_line"] == prod]
                sf = self._agg_fin(sf_rows, sb_rows)
                seg_budget = (
                    {(r["month"], r["region"], r["product_line"]) for r in sf_rows}
                    == {(b["month"], b["region"], b["product_line"]) for b in sb_rows}
                    and all(float(b["budget_revenue_wan"]) > 0 for b in sb_rows)
                )
                segment_snaps.append(
                    SegmentSnapshot(
                        region=reg,
                        product_line=prod,
                        revenue_wan=sf["revenue_wan"],
                        budget_revenue_wan=sf["budget_revenue_wan"] if seg_budget else None,
                        revenue_gap_wan=sf["revenue_gap_wan"] if seg_budget else None,
                        budget_attainment_rev=sf["budget_attainment_rev"] if seg_budget else None,
                        revenue_light=self.metrics.get_metric("budget_attainment_rev").thresholds.evaluate(
                            sf["budget_attainment_rev"]
                        ) if seg_budget else None,
                        gross_profit_wan=sf["gross_profit_wan"],
                        gross_margin=sf["gross_margin"],
                        budget_gross_margin=sf["budget_gross_margin"] if seg_budget else None,
                        gross_margin_vs_budget_pct=sf["gross_margin_vs_budget_pct"] if seg_budget else None,
                        gross_margin_light=self.metrics.get_metric("gross_margin").thresholds.evaluate(
                            sf["gross_margin_vs_budget_pct"]
                        ) if seg_budget else None,
                        outsource_cost_wan=sf["outsource_cost_wan"],
                        outsource_cost_ratio=sf["outsource_cost_ratio"],
                        outsource_light=self.metrics.get_metric("outsource_cost_ratio").thresholds.evaluate(
                            sf["outsource_cost_ratio"]
                        ),
                        operating_profit_wan=sf["operating_profit_wan"],
                        cash_collection_ratio=sf["cash_collection_ratio"],
                        dso_days=sf["dso_days"],
                    )
                )

        # Build 4 zero-residual bridges
        bridges = self._build_bridges(
            target_q=target_q,
            prev_q=prev_q,
            comp_f=comp_f,
            prev_f=prev_f,
            comp_c=comp_c,
            region_snaps=region_snaps,
            segment_snaps=segment_snaps,
            budget_ready=budget_ready,
            contracts_ready=contract_activity,
        )

        # Operational drilldown lists
        unapproved_projects = [
            {
                "project_id": p["project_id"],
                "contract_id": p["contract_id"],
                "customer_name": p["customer_name"],
                "region": p["region"],
                "product_line": p["product_line"],
                "planned_mandays": int(p["planned_mandays"]),
                "actual_total_mandays": int(p["actual_internal_mandays"]) + int(p["outsource_mandays"]),
                "outsource_mandays": int(p["outsource_mandays"]),
                "outsource_vendor": p["outsource_vendor"],
                "outsource_unit_cost_yuan": int(p["outsource_unit_cost_yuan"]),
                "outsource_cost_wan": _r2(p["outsource_cost_wan"]),
                "delivery_status": p["delivery_status"],
            }
            for p in sorted(q_proj, key=lambda x: float(x["outsource_cost_wan"]), reverse=True)
            if str(p.get("is_custom_heavy")) == "True" and str(p.get("vp_approved")) == "False"
        ]

        # Telemetry summary per customer in target_q
        usage_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for u in q_usage:
            usage_by_cid[u["customer_id"]].append(u)

        churned_kas = []
        for c in sorted(q_con, key=lambda x: float(x["start_arr_wan"]), reverse=True):
            if c["tier"] == "KA" and c["event_type"] == "churn":
                u_list = usage_by_cid.get(c["customer_id"], [])
                avg_util = _r4(sum(float(u["seat_utilization"]) for u in u_list) / len(u_list)) if u_list else None
                avg_res = _r2(sum(float(u["avg_resolve_hours"]) for u in u_list) / len(u_list)) if u_list else None
                churned_kas.append(
                    {
                        "customer_id": c["customer_id"],
                        "customer_name": c["customer_name"],
                        "region": c["region"],
                        "product_line": c["product_line"],
                        "lost_arr_wan": _r2(c["start_arr_wan"]),
                        "p1_tickets_90d": int(c["p1_tickets_90d"]),
                        "health_score": int(c["health_score"]),
                        "competitor_involved": c["competitor_involved"],
                        "avg_seat_util_q3": avg_util,
                        "avg_resolve_hours_q3": avg_res,
                    }
                )

        risk_rule = self.metrics.materiality_rules.at_risk_ka
        at_risk_kas: list[AtRiskKACard] = []
        for c in contracts:
            if (
                c["quarter"] == next_q
                and c["event_type"] == risk_rule.event_type
                and c["tier"] == risk_rule.tier
                and (
                    int(c["health_score"]) < risk_rule.max_health_score
                    or int(c["p1_tickets_90d"]) >= risk_rule.min_p1_tickets_90d
                )
            ):
                u_list = usage_by_cid.get(c["customer_id"], [])
                avg_util = _r4(sum(float(u["seat_utilization"]) for u in u_list) / len(u_list)) if u_list else None
                avg_res = _r2(sum(float(u["avg_resolve_hours"]) for u in u_list) / len(u_list)) if u_list else None
                at_risk_kas.append(
                    AtRiskKACard(
                        customer_id=c["customer_id"],
                        customer_name=c["customer_name"],
                        industry=c["industry"],
                        region=c["region"],
                        product_line=c["product_line"],
                        arr_wan=_r2(c["start_arr_wan"]),
                        renewal_date=str(c["renewal_date"]),
                        health_score=int(c["health_score"]),
                        p1_tickets_90d=int(c["p1_tickets_90d"]),
                        competitor_involved=str(c.get("competitor_involved", "无")),
                        account_owner=str(c["account_owner"]),
                        avg_seat_util_q3=avg_util,
                        avg_resolve_hours_q3=avg_res,
                    )
                )
        at_risk_kas.sort(key=lambda x: (x.renewal_date, -x.arr_wan))

        ar_aging_by_region: dict[str, dict[str, float]] = {}
        for reg in regions:
            buckets: dict[str, float] = defaultdict(float)
            for inv in ar_invoices:
                if inv["region"] == reg and float(inv["outstanding_wan"]) > 0:
                    buckets[str(inv["aging_bucket"])] += float(inv["outstanding_wan"])
            ar_aging_by_region[reg] = {k: _r2(v) for k, v in buckets.items()}

        # Detect prioritized anomalies (Stage 1 -> Stage 2 bridge!)
        anomalies = self._detect_anomalies(
            target_q=target_q,
            comp_f=comp_f,
            region_snaps=region_snaps,
            segment_snaps=segment_snaps,
            financials=financials,
            gl_entries=gl_entries,
            unapproved_projects=unapproved_projects,
            churned_kas=churned_kas,
            at_risk_kas=at_risk_kas,
            ar_aging_by_region=ar_aging_by_region,
        )

        snapshot = OpsAnalysisSnapshot(
            company=self.metrics.company_default,
            analysis_quarter=target_q,
            source_label=self.store.source_label,
            audit=audit,
            unavailable_metrics=unavailable,
            executive_kpis=kpis,
            regions=region_snaps,
            segments=segment_snaps,
            bridges=bridges,
            anomalies=anomalies,
            unapproved_custom_projects=unapproved_projects,
            churned_kas=churned_kas,
            q4_at_risk_kas=at_risk_kas,
            q4_at_risk_ka_total_arr_wan=_r2(sum(k.arr_wan for k in at_risk_kas)) if contracts else None,
            ar_aging_by_region=ar_aging_by_region,
        )

        # Populate default executive What-If simulations
        sim = WhatIfSimulator(snapshot)
        what_ifs: list[WhatIfResult] = []
        worst_outsource = max(region_snaps, key=lambda r: r.outsource_cost_ratio, default=None)
        if worst_outsource and worst_outsource.outsource_cost_ratio > 0.12:
            what_ifs.append(sim.simulate_outsource_cap(worst_outsource.region, target_outsource_ratio=0.12))
        if at_risk_kas:
            what_ifs.append(sim.simulate_ka_retention(retain_count=min(4, len(at_risk_kas))))
        discount_regions = [r for r in region_snaps if r.avg_discount_rate is not None]
        worst_disc = min(discount_regions, key=lambda r: r.avg_discount_rate, default=None)
        if worst_disc and worst_disc.avg_discount_rate < 0.82:
            what_ifs.append(sim.simulate_discount_floor(worst_disc.region, target_discount_rate=0.85))
        snapshot.default_what_if = what_ifs
        return snapshot

    # ------------------------------------------------------------------
    # Internal Deterministic Aggregation Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ordered_unique(values: list[str], preferred: list[str]) -> list[str]:
        present = set(values)
        ordered = [v for v in preferred if v in present]
        for v in sorted(present):
            if v not in ordered:
                ordered.append(v)
        return ordered

    @staticmethod
    def _agg_fin(fin_rows: list[dict[str, Any]], bud_rows: list[dict[str, Any]]) -> dict[str, float]:
        rev = sum(float(r["revenue_wan"]) for r in fin_rows)
        cloud = sum(float(r["cloud_cost_wan"]) for r in fin_rows)
        deliv = sum(float(r["delivery_labor_cost_wan"]) for r in fin_rows)
        outsource = sum(float(r["outsource_cost_wan"]) for r in fin_rows)
        cogs = cloud + deliv + outsource
        gp = rev - cogs
        sales = sum(float(r["sales_expense_wan"]) for r in fin_rows)
        rd = sum(float(r["rd_expense_wan"]) for r in fin_rows)
        ga = sum(float(r["ga_expense_wan"]) for r in fin_rows)
        op = gp - sales - rd - ga
        cash = sum(float(r["cash_collected_wan"]) for r in fin_rows)
        last_m = max((str(r["month"]) for r in fin_rows), default="")
        ar_end = sum(float(r["ar_ending_wan"]) for r in fin_rows if str(r["month"]) == last_m)
        bud_rev = sum(float(b["budget_revenue_wan"]) for b in bud_rows)
        fc_rev = sum(float(b.get("forecast_revenue_wan", b["budget_revenue_wan"])) for b in bud_rows)
        bud_gp = sum(float(b["budget_gross_profit_wan"]) for b in bud_rows)
        bud_gm = bud_gp / bud_rev if bud_rev else 0.0
        gm = gp / rev if rev else 0.0
        return {
            "revenue_wan": _r2(rev),
            "budget_revenue_wan": _r2(bud_rev),
            "forecast_revenue_wan": _r2(fc_rev),
            "revenue_gap_wan": _r2(rev - bud_rev),
            "budget_attainment_rev": _r4(rev / bud_rev) if bud_rev else 0.0,
            "cloud_cost_wan": _r2(cloud),
            "delivery_labor_cost_wan": _r2(deliv),
            "outsource_cost_wan": _r2(outsource),
            "cloud_cost_ratio": _r4(cloud / rev) if rev else 0.0,
            "delivery_labor_ratio": _r4(deliv / rev) if rev else 0.0,
            "outsource_cost_ratio": _r4(outsource / rev) if rev else 0.0,
            "cogs_wan": _r2(cogs),
            "gross_profit_wan": _r2(gp),
            "budget_gross_profit_wan": _r2(bud_gp),
            "gross_margin": _r4(gm),
            "budget_gross_margin": _r4(bud_gm),
            "gross_margin_vs_budget_pct": _r4(gm - bud_gm) if bud_rev else 0.0,
            "sales_expense_wan": _r2(sales),
            "sales_expense_ratio": _r4(sales / rev) if rev else 0.0,
            "operating_profit_wan": _r2(op),
            "cash_collection_ratio": _r4(cash / rev) if rev else 0.0,
            "dso_days": _r2((ar_end / rev) * 90.0) if rev else 0.0,
        }

    @staticmethod
    def _agg_contracts(c_rows: list[dict[str, Any]]) -> dict[str, Any]:
        cohort = [c for c in c_rows if c["event_type"] in {"renewal", "expansion", "contraction", "churn"}]
        new_deals = [c for c in c_rows if c["event_type"] == "new"]
        start_arr = sum(float(c["start_arr_wan"]) for c in cohort)
        end_arr_cohort = sum(float(c["end_arr_wan"]) for c in cohort)
        grr_num = sum(min(float(c["end_arr_wan"]), float(c["start_arr_wan"])) for c in cohort)
        expansion = sum(float(c["arr_delta_wan"]) for c in cohort if c["event_type"] == "expansion")
        contraction = sum(float(c["arr_delta_wan"]) for c in cohort if c["event_type"] == "contraction")
        churn = sum(float(c["arr_delta_wan"]) for c in cohort if c["event_type"] == "churn")
        new_arr = sum(float(c["end_arr_wan"]) for c in new_deals)
        new_list = sum(float(c["list_price_wan"]) for c in new_deals)
        new_custs = len({str(c["customer_id"]) for c in new_deals})
        return {
            "cohort_start_arr_wan": _r2(start_arr),
            "expansion_arr_wan": _r2(expansion),
            "contraction_arr_wan": _r2(contraction),
            "churn_arr_wan": _r2(churn),
            "new_arr_wan": _r2(new_arr),
            "ending_arr_wan": _r2(end_arr_cohort + new_arr),
            "ndr": _r4(end_arr_cohort / start_arr) if start_arr else 0.0,
            "grr": _r4(grr_num / start_arr) if start_arr else 0.0,
            "new_customers": new_custs,
            "new_acv_wan": _r2(new_arr / new_custs) if new_custs else 0.0,
            "avg_discount_rate": _r4(new_arr / new_list) if new_list else 0.0,
        }

    @staticmethod
    def _avg_hc(hc_rows: list[dict[str, Any]]) -> float:
        by_m: dict[str, int] = defaultdict(int)
        for h in hc_rows:
            by_m[str(h["month"])] += int(h["total_hc"])
        return sum(by_m.values()) / len(by_m) if by_m else 0.0

    @staticmethod
    def _overdue_60_ratio(invoices: list[dict[str, Any]]) -> float:
        total = sum(float(i["outstanding_wan"]) for i in invoices if float(i["outstanding_wan"]) > 0)
        over60 = sum(
            float(i["outstanding_wan"])
            for i in invoices
            if float(i["outstanding_wan"]) > 0 and int(i["overdue_days"]) > 60
        )
        return _r4(over60 / total) if total > 0 else 0.0

    @staticmethod
    def _manday_overrun(projects: list[dict[str, Any]]) -> float:
        planned = sum(int(p["planned_mandays"]) for p in projects)
        actual = sum(int(p["actual_internal_mandays"]) + int(p["outsource_mandays"]) for p in projects)
        return _r4((actual - planned) / planned) if planned > 0 else 0.0

    def _build_kpis(
        self,
        *,
        comp_f: dict[str, float],
        prev_f: dict[str, float] | None,
        yoy_f: dict[str, float] | None,
        comp_c: dict[str, Any],
        prev_c: dict[str, Any] | None,
        comp_hc: float,
        prev_hc: float | None,
        comp_ar60: float,
        comp_overrun: float,
        budget_ready: bool,
    ) -> list[KpiCard]:
        cac = _r2(comp_f["sales_expense_wan"] / comp_c["new_customers"]) if comp_c["new_customers"] else 0.0
        prev_cac = (
            _r2(prev_f["sales_expense_wan"] / prev_c["new_customers"])
            if (prev_f and prev_c and prev_c["new_customers"])
            else None
        )
        rev_per_hc = _r2(comp_f["revenue_wan"] / comp_hc) if comp_hc else 0.0
        prev_rev_per_hc = _r2(prev_f["revenue_wan"] / prev_hc) if (prev_f and prev_hc) else None

        def pct_change(cur: float, prev: float | None) -> float | None:
            if prev is None or prev == 0:
                return None
            return _r4((cur - prev) / abs(prev))

        def card(
            mid: str,
            actual: float,
            *,
            budget: float | None = None,
            forecast: float | None = None,
            prev_q: float | None = None,
            prev_y: float | None = None,
            attainment: float | None = None,
            vs_budget: float | None = None,
            eval_val: float | None = None,
        ) -> KpiCard:
            m = self.metrics.get_metric(mid)
            qoq = pct_change(actual, prev_q)
            yoy = pct_change(actual, prev_y)
            comparison_basis = m.thresholds.basis in {
                "budget_attainment", "budget_diff_pct", "qoq_change", "qoq_diff_pct"
            }
            traffic_light = None if comparison_basis and eval_val is None else m.thresholds.evaluate(
                actual if eval_val is None else eval_val
            )
            return KpiCard(
                metric_id=m.id,
                name=m.name,
                layer=m.layer,
                unit=m.unit,
                actual=actual,
                budget=budget,
                forecast=forecast,
                prev_quarter=prev_q,
                prev_year=prev_y,
                attainment=attainment,
                vs_budget=vs_budget,
                qoq_change=qoq,
                yoy_change=yoy,
                traffic_light=traffic_light,
                formula=m.formula,
                source_tables=list(m.source_tables),
                anti_confusion=m.anti_confusion,
            )

        gp_att = _r4(comp_f["gross_profit_wan"] / comp_f["budget_gross_profit_wan"]) if comp_f["budget_gross_profit_wan"] else None
        op_qoq = pct_change(comp_f["operating_profit_wan"], prev_f["operating_profit_wan"] if prev_f else None)
        arr_qoq = pct_change(comp_c["ending_arr_wan"], prev_c["ending_arr_wan"] if prev_c else None)
        acv_qoq = pct_change(comp_c["new_acv_wan"], prev_c["new_acv_wan"] if prev_c else None)
        sm_diff = _r4(comp_f["sales_expense_ratio"] - prev_f["sales_expense_ratio"]) if prev_f else None
        cac_qoq = pct_change(cac, prev_cac)
        hc_qoq = pct_change(rev_per_hc, prev_rev_per_hc)

        return [
            card("revenue", comp_f["revenue_wan"], budget=comp_f["budget_revenue_wan"] if budget_ready else None, forecast=comp_f["forecast_revenue_wan"] if budget_ready else None, prev_q=prev_f["revenue_wan"] if prev_f else None, prev_y=yoy_f["revenue_wan"] if yoy_f else None, attainment=comp_f["budget_attainment_rev"] if budget_ready else None, vs_budget=comp_f["revenue_gap_wan"] if budget_ready else None, eval_val=comp_f["budget_attainment_rev"] if budget_ready else None),
            card("gross_profit", comp_f["gross_profit_wan"], budget=comp_f["budget_gross_profit_wan"] if budget_ready else None, prev_q=prev_f["gross_profit_wan"] if prev_f else None, prev_y=yoy_f["gross_profit_wan"] if yoy_f else None, attainment=gp_att if budget_ready else None, vs_budget=_r2(comp_f["gross_profit_wan"] - comp_f["budget_gross_profit_wan"]) if budget_ready else None, eval_val=gp_att if budget_ready else None),
            card("gross_margin", comp_f["gross_margin"], budget=comp_f["budget_gross_margin"] if budget_ready else None, prev_q=prev_f["gross_margin"] if prev_f else None, prev_y=yoy_f["gross_margin"] if yoy_f else None, vs_budget=comp_f["gross_margin_vs_budget_pct"] if budget_ready else None, eval_val=comp_f["gross_margin_vs_budget_pct"] if budget_ready else None),
            card("operating_profit", comp_f["operating_profit_wan"], prev_q=prev_f["operating_profit_wan"] if prev_f else None, prev_y=yoy_f["operating_profit_wan"] if yoy_f else None, eval_val=op_qoq),
            card("budget_attainment_rev", comp_f["budget_attainment_rev"], budget=1.0 if budget_ready else None, prev_q=prev_f["budget_attainment_rev"] if prev_f and budget_ready else None, eval_val=comp_f["budget_attainment_rev"] if budget_ready else None),
            card("outsource_cost_ratio", comp_f["outsource_cost_ratio"], budget=0.12, prev_q=prev_f["outsource_cost_ratio"] if prev_f else None, eval_val=comp_f["outsource_cost_ratio"]),
            card("ending_arr", comp_c["ending_arr_wan"], prev_q=prev_c["ending_arr_wan"] if prev_c else None, eval_val=arr_qoq),
            card("ndr", comp_c["ndr"], prev_q=prev_c["ndr"] if prev_c else None, eval_val=comp_c["ndr"]),
            card("grr", comp_c["grr"], prev_q=prev_c["grr"] if prev_c else None, eval_val=comp_c["grr"]),
            card("new_acv", comp_c["new_acv_wan"], prev_q=prev_c["new_acv_wan"] if prev_c else None, eval_val=acv_qoq),
            card("avg_discount_rate", comp_c["avg_discount_rate"], budget=0.82, prev_q=prev_c["avg_discount_rate"] if prev_c else None, eval_val=comp_c["avg_discount_rate"]),
            card("sales_expense_ratio", comp_f["sales_expense_ratio"], prev_q=prev_f["sales_expense_ratio"] if prev_f else None, eval_val=sm_diff),
            card("cac", cac, prev_q=prev_cac, eval_val=cac_qoq),
            card("revenue_per_hc", rev_per_hc, prev_q=prev_rev_per_hc, eval_val=hc_qoq),
            card("cash_collection_ratio", comp_f["cash_collection_ratio"], budget=0.90, prev_q=prev_f["cash_collection_ratio"] if prev_f else None, eval_val=comp_f["cash_collection_ratio"]),
            card("dso_days", comp_f["dso_days"], budget=55.0, prev_q=prev_f["dso_days"] if prev_f else None, eval_val=comp_f["dso_days"]),
            card("overdue_ar_60d_ratio", comp_ar60, budget=0.15, eval_val=comp_ar60),
            card("delivery_manday_overrun_ratio", comp_overrun, budget=0.15, eval_val=comp_overrun),
        ]

    def _build_bridges(
        self,
        *,
        target_q: str,
        prev_q: str,
        comp_f: dict[str, float],
        prev_f: dict[str, float] | None,
        comp_c: dict[str, Any],
        region_snaps: list[RegionSnapshot],
        segment_snaps: list[SegmentSnapshot],
        budget_ready: bool,
        contracts_ready: bool,
    ) -> dict[str, WaterfallBridge]:
        bridges: dict[str, WaterfallBridge] = {}

        # 1. Revenue Budget Variance Bridge (exact zero residual)
        if budget_ready:
            rev_steps = [
                BridgeStep(
                    label=f"{r.region}偏差",
                    delta=_r2(r.revenue_gap_wan),
                    kind="positive" if r.revenue_gap_wan >= 0 else "negative",
                )
                for r in region_snaps
            ]
            rev_res = _r2(comp_f["revenue_wan"] - (comp_f["budget_revenue_wan"] + sum(s.delta for s in rev_steps)))
            bridges["revenue_budget_bridge"] = WaterfallBridge(
                bridge_id="revenue_budget_bridge",
                title=f"{target_q} 营收预算偏差归因桥（万元）",
                unit="万元",
                start_label=f"{target_q} 预算",
                start_value=comp_f["budget_revenue_wan"],
                steps=rev_steps,
                end_label=f"{target_q} 实际",
                end_value=comp_f["revenue_wan"],
                residual=rev_res,
            )

        # 2. Gross Margin vs Budget Mix-Rate Bridge (exact zero residual!)
        # GM_1 - GM_B = SUM((w1_i - w0_i) * m0_i) [Mix] + SUM(w1_i * (m1_i - m0_i)) [Rate by Region]
        tot_b = sum(s.budget_revenue_wan or 0 for s in segment_snaps) if budget_ready else 0
        tot_a = sum(s.revenue_wan for s in segment_snaps)
        if tot_b > 0 and tot_a > 0:
            gm_b_exact = sum(s.budget_revenue_wan * s.budget_gross_margin for s in segment_snaps) / tot_b
            gm_a_exact = sum(s.gross_profit_wan for s in segment_snaps) / tot_a
            mix_eff = sum(
                (s.revenue_wan / tot_a - s.budget_revenue_wan / tot_b) * s.budget_gross_margin
                for s in segment_snaps
            )
            rate_by_region: dict[str, float] = defaultdict(float)
            for s in segment_snaps:
                m1 = s.gross_profit_wan / s.revenue_wan if s.revenue_wan else 0.0
                rate_by_region[s.region] += (s.revenue_wan / tot_a) * (m1 - s.budget_gross_margin)

            gm_steps = [
                BridgeStep(
                    label="收入结构(Mix)效应",
                    delta=round(mix_eff * 100, 4),
                    kind="positive" if mix_eff >= 0 else "negative",
                )
            ]
            for r in region_snaps:
                eff_pct = round(rate_by_region[r.region] * 100, 4)
                gm_steps.append(
                    BridgeStep(
                        label=f"{r.region}毛利变动",
                        delta=eff_pct,
                        kind="positive" if eff_pct >= 0 else "negative",
                    )
                )
            start_pct = round(gm_b_exact * 100, 4)
            end_pct = round(gm_a_exact * 100, 4)
            gm_res = round(end_pct - (start_pct + sum(st.delta for st in gm_steps)), 4)
            bridges["gm_vs_budget_bridge"] = WaterfallBridge(
                bridge_id="gm_vs_budget_bridge",
                title=f"{target_q} 毛利率预算偏差瀑布拆解（百分点）",
                unit="pct",
                start_label="预算毛利率",
                start_value=round(start_pct, 2),
                steps=[BridgeStep(label=st.label, delta=round(st.delta, 2), kind=st.kind) for st in gm_steps],
                end_label="实际毛利率",
                end_value=round(end_pct, 2),
                residual=round(gm_res, 4),
            )

        # 3. Gross Margin QoQ Cost-Factor Bridge (Cloud / Delivery Labor / Outsource, exact zero residual!)
        if prev_f is not None:
            d_cloud = -(comp_f["cloud_cost_ratio"] - prev_f["cloud_cost_ratio"]) * 100.0
            d_deliv = -(comp_f["delivery_labor_ratio"] - prev_f["delivery_labor_ratio"]) * 100.0
            d_out = -(comp_f["outsource_cost_ratio"] - prev_f["outsource_cost_ratio"]) * 100.0
            q2_gm = round(prev_f["gross_margin"] * 100.0, 2)
            q3_gm = round(comp_f["gross_margin"] * 100.0, 2)
            cost_steps = [
                BridgeStep(label="云资源成本率变动", delta=round(d_cloud, 2), kind="positive" if d_cloud >= 0 else "negative"),
                BridgeStep(label="自有交付人工率变动", delta=round(d_deliv, 2), kind="positive" if d_deliv >= 0 else "negative"),
                BridgeStep(label="外包实施成本率变动", delta=round(d_out, 2), kind="positive" if d_out >= 0 else "negative"),
            ]
            cost_res = round((comp_f["gross_margin"] - prev_f["gross_margin"]) * 100.0 - (d_cloud + d_deliv + d_out), 4)
            bridges["gm_qoq_cost_bridge"] = WaterfallBridge(
                bridge_id="gm_qoq_cost_bridge",
                title=f"{prev_q}→{target_q} 毛利率环比成本因子桥（百分点）",
                unit="pct",
                start_label=f"{prev_q} 毛利率",
                start_value=q2_gm,
                steps=cost_steps,
                end_label=f"{target_q} 毛利率",
                end_value=q3_gm,
                residual=cost_res,
            )

        # 4. ARR Movement Waterfall Bridge (exact zero residual!)
        arr_steps = [
            BridgeStep(label="本期新签(New)", delta=comp_c["new_arr_wan"], kind="positive"),
            BridgeStep(label="老客增购(Expansion)", delta=comp_c["expansion_arr_wan"], kind="positive"),
            BridgeStep(label="老客降级(Contraction)", delta=comp_c["contraction_arr_wan"], kind="negative"),
            BridgeStep(label="老客流失(Churn)", delta=comp_c["churn_arr_wan"], kind="negative"),
        ]
        arr_res = _r2(comp_c["ending_arr_wan"] - (comp_c["cohort_start_arr_wan"] + sum(s.delta for s in arr_steps)))
        if contracts_ready:
            bridges["arr_bridge"] = WaterfallBridge(
                bridge_id="arr_bridge",
                title=f"{target_q} 公司 ARR 变动桥图（万元）",
                unit="万元",
                start_label="期初存量 ARR",
                start_value=comp_c["cohort_start_arr_wan"],
                steps=arr_steps,
                end_label="期末 ARR",
                end_value=comp_c["ending_arr_wan"],
                residual=arr_res,
            )

        return bridges

    def _detect_anomalies(
        self,
        *,
        target_q: str,
        comp_f: dict[str, float],
        region_snaps: list[RegionSnapshot],
        segment_snaps: list[SegmentSnapshot],
        financials: list[dict[str, Any]],
        gl_entries: list[dict[str, Any]],
        unapproved_projects: list[dict[str, Any]],
        churned_kas: list[dict[str, Any]],
        at_risk_kas: list[AtRiskKACard],
        ar_aging_by_region: dict[str, dict[str, float]],
    ) -> list[AnomalyBrief]:
        anomalies: list[AnomalyBrief] = []
        rules = self.metrics.materiality_rules

        # 1. Mean-Masking Alert
        mm = rules.mean_masking
        if all(r.budget_attainment_rev is not None for r in region_snaps) and comp_f["budget_attainment_rev"] >= mm.company_attainment_min:
            failing = [
                r for r in region_snaps
                if r.budget_attainment_rev < mm.segment_attainment_max
                and abs(r.revenue_gap_wan) >= mm.segment_gap_wan_min
            ]
            overperforming = [r for r in region_snaps if r.revenue_gap_wan > 50.0]
            for r in failing:
                offset_desc = "、".join(f"{o.region}(+{o.revenue_gap_wan:.0f}万)" for o in overperforming)
                anomalies.append(
                    AnomalyBrief(
                        anomaly_id=f"ANOM-MEAN-MASK-{r.region}",
                        category="mean_masking",
                        severity="critical",
                        region=r.region,
                        metric_id="budget_attainment_rev",
                        headline=f"大盘均值陷阱：全司达成 {comp_f['budget_attainment_rev']*100:.2f}% 掩盖{r.region}崩盘（达成 {r.budget_attainment_rev*100:.2f}%）",
                        quantified_impact=f"{r.region}营收缺口 {r.revenue_gap_wan:+.2f} 万元，被 {offset_desc or '其他大区'} 超额完成所掩盖。",
                        drilldown_evidence=[
                            {
                                "segment": f"{s.region}-{s.product_line}",
                                "actual_wan": s.revenue_wan,
                                "budget_wan": s.budget_revenue_wan,
                                "gap_wan": s.revenue_gap_wan,
                                "attainment": s.budget_attainment_rev,
                            }
                            for s in segment_snaps
                            if s.region == r.region
                        ],
                        suggested_rag_queries=[
                            f"{target_q} {r.region}大区 经营复盘 业绩下滑 缺口原因",
                            f"{target_q} 华东大区 标杆经验 超额完成 模块化增购",
                        ],
                    )
                )

        # 2. Outsource Cost Redline Breach + Unapproved Projects + Q2 Action Item Audit
        out_rule = self.metrics.get_metric("outsource_cost_ratio").thresholds
        for r in region_snaps:
            if out_rule.evaluate(r.outsource_cost_ratio) == "red":
                reg_unapproved = [p for p in unapproved_projects if p["region"] == r.region]
                worst_seg = max(
                    (s for s in segment_snaps if s.region == r.region),
                    key=lambda s: s.outsource_cost_ratio,
                )
                impact_parts = [f"{r.region}外包费 {r.outsource_cost_wan:.2f} 万元"]
                if r.outsource_cost_qoq is not None:
                    impact_parts.append(f"环比 {r.outsource_cost_qoq*100:+.1f}%")
                if r.delivery_manday_overrun_ratio is not None:
                    impact_parts.append(f"交付人天超支率 {r.delivery_manday_overrun_ratio*100:.1f}%")
                    impact_parts.append(f"发现 {len(reg_unapproved)} 个未获 VP 审批的非标定制项目")
                impact_parts.append(f"{worst_seg.product_line}毛利率 {worst_seg.gross_margin*100:.2f}%")
                anomalies.append(
                    AnomalyBrief(
                        anomaly_id=f"ANOM-OUTSOURCE-{r.region}",
                        category="outsource_overrun",
                        severity="critical",
                        region=r.region,
                        product_line=worst_seg.product_line,
                        metric_id="outsource_cost_ratio",
                        headline=f"{r.region}外包实施成本率达 {r.outsource_cost_ratio*100:.2f}%（{worst_seg.product_line}达 {worst_seg.outsource_cost_ratio*100:.2f}%），超过红灯阈值",
                        quantified_impact="；".join(impact_parts) + "。",
                        drilldown_evidence=reg_unapproved[:5],
                        suggested_rag_queries=[
                            "2024Q2 经营分析会纪要 外包成本率红线 非标定制审批 AI-2024Q2-02",
                            f"{target_q} 实施交付 外包采购 {r.region} 非标项目 华智外包",
                            f"{target_q} 人力资源 交付团队 离职 加班",
                        ],
                    )
                )

        # 3. Retention (NDR) & Discount Collapse + Churned KA Telemetry
        for r in region_snaps:
            if r.ndr_light == "red" or r.discount_light == "red":
                reg_churns = [k for k in churned_kas if k["region"] == r.region]
                issues = []
                if r.ndr_light == "red":
                    issues.append(f"NDR 降至 {r.ndr*100:.2f}%")
                if r.discount_light == "red":
                    issues.append(f"新签折扣降至 {r.avg_discount_rate*10:.2f} 折")
                impact_parts = []
                if r.grr is not None:
                    impact_parts.append(f"GRR {r.grr*100:.2f}%")
                    impact_parts.append(f"核心 KA 流失 {len(reg_churns)} 家，损失 ARR {sum(k['lost_arr_wan'] for k in reg_churns):.2f} 万元")
                if r.avg_discount_rate is not None:
                    impact_parts.append(f"新签折扣率 {r.avg_discount_rate:.4f}")
                anomalies.append(
                    AnomalyBrief(
                        anomaly_id=f"ANOM-RETENTION-{r.region}",
                        category="retention_discount_collapse",
                        severity="critical",
                        region=r.region,
                        metric_id="ndr" if r.ndr_light == "red" else "avg_discount_rate",
                        headline=f"{r.region}经营预警：{'；'.join(issues)}",
                        quantified_impact="；".join(impact_parts) + "。",
                        drilldown_evidence=reg_churns,
                        suggested_rag_queries=[
                            f"{target_q} 客户流失访谈 {' '.join(k['customer_name'] for k in reg_churns[:2])}",
                            f"{target_q} 产研 故障复盘 V3.2 实时同步 P1 工单",
                            f"{target_q} 竞品动态 价格战 云帆数据 迁移补贴",
                        ],
                    )
                )

        # 4. AR Overdue >60d Risk
        for r in region_snaps:
            if r.overdue_ar_60d_ratio is not None and self.metrics.get_metric("overdue_ar_60d_ratio").thresholds.evaluate(r.overdue_ar_60d_ratio) == "red":
                anomalies.append(
                    AnomalyBrief(
                        anomaly_id=f"ANOM-AR-AGING-{r.region}",
                        category="ar_overdue_risk",
                        severity="high",
                        region=r.region,
                        metric_id="overdue_ar_60d_ratio",
                        headline=f"{r.region}长账龄应收风险恶化：逾期 60 天以上应收占比达 {r.overdue_ar_60d_ratio*100:.2f}%（DSO {r.dso_days:.1f} 天）",
                        quantified_impact=f"{r.region}回款率 {r.cash_collection_ratio*100:.2f}%。",
                        drilldown_evidence=[{"region": r.region, "aging_buckets_wan": ar_aging_by_region.get(r.region, {})}],
                        suggested_rag_queries=[f"{target_q} {r.region} 验收延期 回款 应收账款"],
                    )
                )

        # 5. Monthly GL Expense Spike Detection (Catches South 2024-09 +38w / +46.39w unexplained spike!)
        spike_rule = rules.monthly_spike
        q_months = _quarter_months(target_q)
        last_month = q_months[-1]
        trail_months = _trailing_months(last_month, count=3)

        monthly_by_reg: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for row in financials:
            m = str(row["month"])
            reg = str(row["region"])
            for col in spike_rule.monitored_columns:
                monthly_by_reg[(reg, m)][col] += float(row[col])

        for r in region_snaps:
            for col in spike_rule.monitored_columns:
                if col == "outsource_cost_wan" and r.outsource_light == "red":
                    continue  # Already captured with full project drilldown above
                if any((r.region, m) not in monthly_by_reg for m in [*trail_months, last_month]):
                    continue
                baseline = sum(monthly_by_reg[(r.region, m)][col] for m in trail_months) / 3.0
                actual_val = monthly_by_reg[(r.region, last_month)][col]
                diff = actual_val - baseline
                ratio = diff / baseline if baseline > 0 else 0.0
                if ratio >= spike_rule.spike_ratio_min and diff >= spike_rule.spike_abs_wan_min:
                    # Drill straight into ERP GL vouchers!
                    cat = "sales_expense" if col == "sales_expense_wan" else "cogs"
                    vouchers = [
                        {
                            "entry_id": e["entry_id"],
                            "posting_date": e["posting_date"],
                            "product_line": e["product_line"],
                            "account_code": e["account_code"],
                            "account_name": e["account_name"],
                            "amount_wan": _r2(e["amount_wan"]),
                            "vendor": e["vendor_or_counterparty"],
                            "memo": e["memo"],
                        }
                        for e in sorted(gl_entries, key=lambda x: float(x["amount_wan"]), reverse=True)
                        if e["month"] == last_month
                        and e["region"] == r.region
                        and e["account_category"] == cat
                        and e["account_code"] in {"6002", "5003"}
                    ][:6]
                    expense_label = "销售费用" if col == "sales_expense_wan" else "外包成本"
                    voucher_summary = (
                        f"可核查总账中 {len(vouchers)} 条相关凭证。"
                        if vouchers else "未提供匹配的总账凭证，具体原因待核实。"
                    )
                    anomalies.append(
                        AnomalyBrief(
                            anomaly_id=f"ANOM-SPIKE-{r.region}-{last_month}-{col}",
                            category="monthly_gl_spike",
                            severity="high",
                            region=r.region,
                            metric_id="sales_expense_ratio" if col == "sales_expense_wan" else "outsource_cost_ratio",
                            headline=f"{r.region} {last_month} 单月{expense_label}异常突刺：达 {actual_val:.2f} 万元（较前3月均值 +{diff:.2f} 万元 / +{ratio*100:.1f}%）",
                            quantified_impact=(
                                f"较 {trail_months[0]}~{trail_months[-1]} 月均 {baseline:.2f} 万元暴增 {diff:.2f} 万元；"
                                + voucher_summary
                            ),
                            drilldown_evidence=vouchers,
                            suggested_rag_queries=[
                                f"{r.region}大区 {last_month} {expense_label} 异常原因",
                                f"{r.region}大区 经营复盘 费用说明 专项结算",
                            ],
                            requires_verification_if_unexplained=True,
                        )
                    )

        # 6. Upcoming Next-Quarter At-Risk KA Watchlist
        if at_risk_kas:
            anomalies.append(
                AnomalyBrief(
                    anomaly_id=f"ANOM-AT-RISK-KA-{_next_quarter(target_q)}",
                    category="q4_at_risk_ka",
                    severity="high",
                    region="全司",
                    metric_id="grr",
                    headline=f"未来90天高危续约预警：锁定 {len(at_risk_kas)} 家高危 KA 客户，合计风险 ARR {sum(k.arr_wan for k in at_risk_kas):.2f} 万元",
                    quantified_impact=(
                        f"最紧迫客户为 {at_risk_kas[0].customer_name}（{at_risk_kas[0].arr_wan:.0f} 万，到期日 {at_risk_kas[0].renewal_date}，"
                        f"健康度 {at_risk_kas[0].health_score}，近90天 P1 工单 {at_risk_kas[0].p1_tickets_90d} 次）。"
                    ),
                    drilldown_evidence=[k.model_dump() for k in at_risk_kas],
                    suggested_rag_queries=[
                        "2024Q4 高危到期 KA 客户 保盘预警 " + " ".join(k.customer_name for k in at_risk_kas[:3]),
                    ],
                )
            )

        return anomalies
