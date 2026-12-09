"""Pre-run enterprise data health audit and cross-table accounting reconciliation."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from deep_research.domain.data_source import EnterpriseDataStore

AuditStatus = Literal["passed", "warning", "failed"]


class AuditCheckItem(BaseModel):
    """Single deterministic data quality or accounting reconciliation check."""

    check_id: str
    category: Literal["schema", "completeness", "reconciliation", "coverage"]
    title: str
    status: AuditStatus
    detail: str
    discrepancy: float = 0.0


class DataAuditReport(BaseModel):
    """Structured pre-analysis health & reconciliation certificate."""

    source_kind: str
    source_label: str
    overall_status: AuditStatus
    tables_loaded: int
    tables_expected: int
    total_rows: int
    latest_actual_quarter: str = ""
    available_quarters: list[str] = Field(default_factory=list)
    has_yoy_baseline: bool = False
    has_qoq_baseline: bool = False
    has_budget_targets: bool = False
    has_upcoming_renewals: bool = False
    checks: list[AuditCheckItem] = Field(default_factory=list)

    def format_markdown_summary(self) -> str:
        badge = {"passed": "通过", "warning": "存在提醒", "failed": "存在异常"}[self.overall_status]
        lines = [
            f"### 数据体检与会计勾稽摘要（状态：{badge}）",
            f"- **数据源**：`{self.source_label}` | 已加载 **{self.tables_loaded}/{self.tables_expected}** 张标准表，共 **{self.total_rows:,}** 行记录",
            f"- **时间覆盖**：最新关账季度 `{self.latest_actual_quarter}` | 同比基期：{'有' if self.has_yoy_baseline else '无'} | 环比基期：{'有' if self.has_qoq_baseline else '无'} | 预算目标：{'有' if self.has_budget_targets else '无'}",
        ]
        for chk in self.checks:
            icon = {"passed": "✅", "warning": "⚠️", "failed": "❌"}[chk.status]
            lines.append(f"- {icon} **{chk.title}**：{chk.detail}")
        return "\n".join(lines)


def _prev_quarter(quarter: str) -> str:
    year = int(quarter[:4])
    q = int(quarter[-1])
    return f"{year - 1}Q4" if q == 1 else f"{year}Q{q - 1}"


def _yoy_quarter(quarter: str) -> str:
    year = int(quarter[:4])
    return f"{year - 1}{quarter[4:]}"


def run_data_audit(store: EnterpriseDataStore) -> DataAuditReport:
    """Run schema, primary-key, null, coverage, and cross-table accounting checks."""
    mdict = store.metrics
    checks: list[AuditCheckItem] = []

    expected_tables = set(mdict.tables.keys())
    loaded_tables = store.available_tables()
    missing_tables = sorted(expected_tables - loaded_tables)

    # 1. Table presence check
    if not missing_tables:
        checks.append(
            AuditCheckItem(
                check_id="schema_tables",
                category="schema",
                title="标准业财表完整度",
                status="passed",
                detail=f"全部 {len(expected_tables)} 张标准企业表已完整加载。",
            )
        )
    elif "financial_monthly" in missing_tables:
        checks.append(
            AuditCheckItem(
                check_id="schema_tables",
                category="schema",
                title="标准业财表完整度",
                status="failed",
                detail=f"缺少核心财务表 financial_monthly（缺失表：{', '.join(missing_tables)}）。",
            )
        )
    else:
        checks.append(
            AuditCheckItem(
                check_id="schema_tables",
                category="schema",
                title="标准业财表完整度",
                status="warning",
                detail=f"缺失 {len(missing_tables)} 张扩展表（{', '.join(missing_tables)}），将按已上传表降级运行。",
            )
        )

    # 2. Required columns, PK uniqueness, and unexpected nulls
    col_issues: list[str] = []
    pk_issues: list[str] = []
    null_count = 0
    for tname in sorted(loaded_tables):
        spec = mdict.tables.get(tname)
        if spec is None:
            continue
        rows = store.get_table(tname)
        if not rows:
            col_issues.append(f"{tname}为空表")
            continue
        missing_cols = [c for c in spec.required_columns if c not in rows[0]]
        if missing_cols:
            col_issues.append(f"{tname}缺少字段({','.join(missing_cols)})")
            continue
        seen_pks: set[tuple[str, ...]] = set()
        dup_n = 0
        for row in rows:
            pk = tuple(str(row[k]) for k in spec.primary_keys)
            if pk in seen_pks:
                dup_n += 1
            seen_pks.add(pk)
            for col in spec.required_columns:
                if tname == "ar_invoices" and col == "paid_date":
                    continue
                if row[col] == "" or row[col] is None:
                    null_count += 1
        if dup_n > 0:
            pk_issues.append(f"{tname}存在{dup_n}条重复主键")

    checks.append(
        AuditCheckItem(
            check_id="schema_columns_pk",
            category="completeness",
            title="字段合规、主键唯一性与空值检查",
            status="failed" if (col_issues or pk_issues) else ("warning" if null_count > 0 else "passed"),
            detail=(
                f"发现异常：{'; '.join(col_issues + pk_issues)}"
                if (col_issues or pk_issues)
                else (
                    f"所有表必填字段与主键唯一性通过，检测到 {null_count} 个可疑空值。"
                    if null_count > 0
                    else "全部已加载表的必填字段、主键唯一性与非空校验 100% 通过。"
                )
            ),
        )
    )

    # 3. GL <-> financial_monthly accounting reconciliation
    if store.has_table("gl_financial_entries") and store.has_table("financial_monthly"):
        gl_by_slice: dict[tuple[str, str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for e in store.get_table("gl_financial_entries"):
            gl_by_slice[(e["month"], e["region"], e["product_line"])][e["account_code"]] += float(e["amount_wan"])

        max_diff = 0.0
        for fin in store.get_table("financial_monthly"):
            g = gl_by_slice[(fin["month"], fin["region"], fin["product_line"])]
            diffs = [
                abs(float(fin["revenue_wan"]) - (g["4001"] + g["4002"])),
                abs(float(fin["cloud_cost_wan"]) - g["5001"]),
                abs(float(fin["delivery_labor_cost_wan"]) - g["5002"]),
                abs(float(fin["outsource_cost_wan"]) - g["5003"]),
                abs(float(fin["sales_expense_wan"]) - (g["6001"] + g["6002"] + g["6003"])),
                abs(float(fin["rd_expense_wan"]) - g["6101"]),
                abs(float(fin["ga_expense_wan"]) - g["6201"]),
            ]
            max_diff = max(max_diff, max(diffs))

        checks.append(
            AuditCheckItem(
                check_id="reconcile_gl_pnl",
                category="reconciliation",
                title="ERP 总账凭证 ↔ 月度损益表勾稽",
                status="passed" if max_diff <= 0.02 else "failed",
                detail=(
                    f"全部 {len(store.get_table('gl_financial_entries')):,} 笔总账凭证与月度损益汇总严格闭合（最大尾差 {max_diff:.4f} 万元）。"
                    if max_diff <= 0.02
                    else f"总账与月度损益存在差异（最大偏差 {max_diff:.2f} 万元），请先核账。"
                ),
                discrepancy=round(max_diff, 4),
            )
        )

    # 4. delivery_projects <-> financial_monthly.outsource_cost_wan reconciliation
    if store.has_table("delivery_projects") and store.has_table("financial_monthly"):
        proj_out: dict[tuple[str, str, str], float] = defaultdict(float)
        for p in store.get_table("delivery_projects"):
            proj_out[(p["quarter"], p["region"], p["product_line"])] += float(p["outsource_cost_wan"])
        fin_out: dict[tuple[str, str, str], float] = defaultdict(float)
        for f in store.get_table("financial_monthly"):
            fin_out[(f["quarter"], f["region"], f["product_line"])] += float(f["outsource_cost_wan"])

        max_out_diff = max(
            (abs(fin_val - proj_out[k]) for k, fin_val in fin_out.items()),
            default=0.0,
        )
        checks.append(
            AuditCheckItem(
                check_id="reconcile_projects_outsource",
                category="reconciliation",
                title="交付项目外包工时 ↔ 财务 5003 外包成本勾稽",
                status="passed" if max_out_diff <= 0.05 else "warning",
                detail=(
                    f"全部 {len(store.get_table('delivery_projects'))} 个交付项目外包费汇总与财务表严格一致（最大尾差 {max_out_diff:.4f} 万元）。"
                    if max_out_diff <= 0.05
                    else f"交付项目表与财务外包费用存在最大偏差 {max_out_diff:.2f} 万元。"
                ),
                discrepancy=round(max_out_diff, 4),
            )
        )

    # 5. CRM contracts & AR invoice internal identities
    if store.has_table("customer_contracts"):
        max_arr_diff = max(
            (
                abs(float(c["arr_delta_wan"]) - (float(c["end_arr_wan"]) - float(c["start_arr_wan"])))
                for c in store.get_table("customer_contracts")
            ),
            default=0.0,
        )
        checks.append(
            AuditCheckItem(
                check_id="reconcile_contracts_arr",
                category="reconciliation",
                title="CRM 合同台账 ARR 变动闭合校验",
                status="passed" if max_arr_diff <= 0.02 else "failed",
                detail=(
                    f"全部 {len(store.get_table('customer_contracts')):,} 条合同记录满足 arr_delta = end_arr - start_arr（最大尾差 {max_arr_diff:.4f}）。"
                    if max_arr_diff <= 0.02
                    else f"存在合同 ARR 变动不闭合（最大偏差 {max_arr_diff:.2f} 万元）。"
                ),
                discrepancy=round(max_arr_diff, 4),
            )
        )

    if store.has_table("ar_invoices"):
        max_ar_diff = max(
            (
                abs(
                    float(inv["outstanding_wan"])
                    - (float(inv["invoice_amount_wan"]) - float(inv["paid_amount_wan"]))
                )
                for inv in store.get_table("ar_invoices")
            ),
            default=0.0,
        )
        checks.append(
            AuditCheckItem(
                check_id="reconcile_ar_invoices",
                category="reconciliation",
                title="ERP 应收账龄余额勾稽",
                status="passed" if max_ar_diff <= 0.02 else "failed",
                detail=(
                    f"全部 {len(store.get_table('ar_invoices')):,} 笔开票记录满足 未回款 = 开票 - 已回款（最大尾差 {max_ar_diff:.4f}）。"
                    if max_ar_diff <= 0.02
                    else f"存在应收余额不平（最大偏差 {max_ar_diff:.2f} 万元）。"
                ),
                discrepancy=round(max_ar_diff, 4),
            )
        )

    # 6. Time coverage check
    fin_quarters = sorted({str(r["quarter"]) for r in store.get_table("financial_monthly")})
    latest_q = fin_quarters[-1] if fin_quarters else ""
    has_qoq = bool(latest_q and _prev_quarter(latest_q) in fin_quarters)
    has_yoy = bool(latest_q and _yoy_quarter(latest_q) in fin_quarters)
    bud_quarters = {str(b["quarter"]) for b in store.get_table("budget_targets")}
    has_budget = bool(latest_q and latest_q in bud_quarters)
    has_upcoming = any(
        c.get("event_type") == "upcoming_renewal" for c in store.get_table("customer_contracts")
    )

    checks.append(
        AuditCheckItem(
            check_id="coverage_timeline",
            category="coverage",
            title="时间周期与对比基期覆盖度",
            status="passed" if (latest_q and has_qoq and has_budget) else "warning",
            detail=(
                f"已关账周期 {fin_quarters[0]}~{latest_q}（共 {len(fin_quarters)} 个季度），"
                f"具备{'同比/' if has_yoy else ''}{'环比/' if has_qoq else ''}{'预算' if has_budget else '无预算'}基线"
                + ("及下季待续约预警台账。" if has_upcoming else "。")
                if fin_quarters
                else "未检测到有效财务周期数据。"
            ),
        )
    )

    overall: AuditStatus = "passed"
    if any(c.status == "failed" for c in checks):
        overall = "failed"
    elif any(c.status == "warning" for c in checks):
        overall = "warning"

    return DataAuditReport(
        source_kind=store.source_kind,
        source_label=store.source_label,
        overall_status=overall,
        tables_loaded=len(loaded_tables),
        tables_expected=len(expected_tables),
        total_rows=sum(store.row_counts().values()),
        latest_actual_quarter=latest_q,
        available_quarters=fin_quarters,
        has_yoy_baseline=has_yoy,
        has_qoq_baseline=has_qoq,
        has_budget_targets=has_budget,
        has_upcoming_renewals=has_upcoming,
        checks=checks,
    )
