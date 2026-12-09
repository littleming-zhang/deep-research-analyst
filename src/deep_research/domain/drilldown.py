"""Localized section drill-down & targeted rewrite engine (no full graph rerun required)."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from deep_research.core.schemas import FileMeta
from deep_research.domain.biz_kit import OpsAnalysisSnapshot
from deep_research.domain.data_source import EnterpriseDataStore
from deep_research.services.interfaces import ServiceContainer

_REGIONS = ("华东", "华北", "华南", "西南")
_PRODUCTS = ("企业SaaS", "数据中台", "AI分析插件")


class SectionDrilldownResult(BaseModel):
    """Structured result of a fast section-level follow-up drill-down."""

    section_title: str
    question: str
    drilldown_category: str
    answer_markdown: str
    supporting_rows: list[dict[str, Any]] = Field(default_factory=list)
    rag_snippets: list[dict[str, Any]] = Field(default_factory=list)
    revised_section_markdown: str | None = None


def _detect_filters(text: str) -> tuple[str | None, str | None]:
    region = next((r for r in _REGIONS if r in text), None)
    product = next((p for p in _PRODUCTS if p in text), None)
    return region, product


def _extract_drilldown_rows(
    store: EnterpriseDataStore,
    snapshot: OpsAnalysisSnapshot,
    question: str,
    max_rows: int = 15,
) -> tuple[str, list[dict[str, Any]]]:
    """Deterministically penetrate underlying enterprise tables matching the drill-down question."""
    region, product = _detect_filters(question)
    q = question
    quarter = snapshot.analysis_quarter

    def match_dim(row: dict[str, Any]) -> bool:
        if region and row.get("region") != region:
            return False
        return not (product and row.get("product_line") != product)

    # 1. ERP GL vouchers (expenses / sales spike / accounting vouchers)
    if any(k in q for k in ("凭证", "总账", "销售费用", "市场", "突刺", "9月", "2024-09", "科目")):
        gl = store.get_table("gl_financial_entries")
        target_month = "2024-09" if ("9月" in q or "2024-09" in q) else None
        matched = [
            {
                "entry_id": r["entry_id"],
                "posting_date": r["posting_date"],
                "region": r["region"],
                "product_line": r["product_line"],
                "account_code": r["account_code"],
                "account_name": r["account_name"],
                "amount_wan": r["amount_wan"],
                "vendor": r["vendor_or_counterparty"],
                "memo": r["memo"],
            }
            for r in gl
            if match_dim(r)
            and (r["month"] == target_month if target_month else r["quarter"] == quarter)
            and (
                r["account_category"] == "sales_expense"
                if any(k in q for k in ("销售", "市场", "突刺"))
                else True
            )
        ]
        matched.sort(key=lambda x: float(x["amount_wan"]), reverse=True)
        return "gl_financial_entries", matched[:max_rows]

    # 2. Delivery projects (outsource / custom dev / mandays / unapproved)
    if any(k in q for k in ("项目", "外包", "定制", "人天", "审批", "交付")):
        prjs = store.get_table("delivery_projects")
        unapproved_only = any(k in q for k in ("未审批", "违规", "非标"))
        matched = [
            {
                "project_id": r["project_id"],
                "contract_id": r["contract_id"],
                "customer_name": r["customer_name"],
                "region": r["region"],
                "product_line": r["product_line"],
                "planned_mandays": r["planned_mandays"],
                "actual_total_mandays": int(r["actual_internal_mandays"]) + int(r["outsource_mandays"]),
                "outsource_mandays": r["outsource_mandays"],
                "outsource_vendor": r["outsource_vendor"],
                "outsource_unit_cost_yuan": r["outsource_unit_cost_yuan"],
                "outsource_cost_wan": r["outsource_cost_wan"],
                "vp_approved": r["vp_approved"],
                "delivery_status": r["delivery_status"],
            }
            for r in prjs
            if r["quarter"] == quarter
            and match_dim(r)
            and (
                (str(r["is_custom_heavy"]) == "True" and str(r["vp_approved"]) == "False")
                if unapproved_only
                else True
            )
        ]
        matched.sort(key=lambda x: float(x["outsource_cost_wan"]), reverse=True)
        return "delivery_projects", matched[:max_rows]

    # 3. AR invoices & aging (overdue / collections / DSO)
    if any(k in q for k in ("应收", "逾期", "账龄", "回款", "DSO", "尾款")):
        invs = store.get_table("ar_invoices")
        matched = [
            {
                "invoice_id": r["invoice_id"],
                "contract_id": r["contract_id"],
                "customer_name": r["customer_name"],
                "region": r["region"],
                "product_line": r["product_line"],
                "due_date": r["due_date"],
                "outstanding_wan": r["outstanding_wan"],
                "overdue_days": r["overdue_days"],
                "aging_bucket": r["aging_bucket"],
                "status": r["status"],
            }
            for r in invs
            if match_dim(r) and float(r["outstanding_wan"]) > 0
        ]
        matched.sort(key=lambda x: (int(x["overdue_days"]), float(x["outstanding_wan"])), reverse=True)
        return "ar_invoices", matched[:max_rows]

    # 4. Product usage & P1 tickets (telemetry / V3.2 incident / seat utilization)
    if any(k in q for k in ("工单", "P1", "席位", "活跃", "故障", "V3.2", "遥测")):
        usage = store.get_table("product_usage_tickets_monthly")
        matched = [
            {
                "month": r["month"],
                "customer_id": r["customer_id"],
                "region": r["region"],
                "product_line": r["product_line"],
                "tier": r["tier"],
                "seat_utilization": r["seat_utilization"],
                "p1_tickets": r["p1_tickets"],
                "avg_resolve_hours": r["avg_resolve_hours"],
                "health_score": r["health_score"],
            }
            for r in usage
            if r["quarter"] == quarter
            and match_dim(r)
            and (int(r["p1_tickets"]) > 0 or int(r["health_score"]) < 60)
        ]
        matched.sort(key=lambda x: (int(x["p1_tickets"]), -int(x["health_score"])), reverse=True)
        return "product_usage_tickets_monthly", matched[:max_rows]

    # 5. CRM contracts (churn / discount / at-risk KA / new deals)
    if any(k in q for k in ("流失", "折扣", "合同", "客户", "高危", "到期", "续约", "KA", "新签")):
        ctrs = store.get_table("customer_contracts")
        want_churn = "流失" in q
        want_discount = "折扣" in q or "打折" in q
        want_at_risk = any(k in q for k in ("高危", "到期", "Q4", "保盘"))
        if want_at_risk:
            return "q4_at_risk_kas", [k.model_dump() for k in snapshot.q4_at_risk_kas if match_dim(k.model_dump())]
        matched = [
            {
                "contract_id": r["contract_id"],
                "customer_id": r["customer_id"],
                "customer_name": r["customer_name"],
                "region": r["region"],
                "product_line": r["product_line"],
                "tier": r["tier"],
                "event_type": r["event_type"],
                "start_arr_wan": r["start_arr_wan"],
                "end_arr_wan": r["end_arr_wan"],
                "discount_rate": r["discount_rate"],
                "has_custom_dev": r["has_custom_dev"],
                "vp_approved": r["vp_approved"],
                "competitor_involved": r["competitor_involved"],
                "account_owner": r["account_owner"],
            }
            for r in ctrs
            if r["quarter"] == quarter
            and match_dim(r)
            and (
                (r["event_type"] == "churn")
                if want_churn
                else (r["event_type"] == "new" and float(r["discount_rate"]) < 0.78)
                if want_discount
                else True
            )
        ]
        matched.sort(
            key=lambda x: float(x["start_arr_wan"]) if want_churn else -float(x["discount_rate"]),
            reverse=True,
        )
        return "customer_contracts", matched[:max_rows]

    # Default fallback: return matching segment breakdown from snapshot
    segs = [s.model_dump() for s in snapshot.segments if match_dim(s.model_dump())]
    return "segment_summary", segs[:max_rows]


def _format_rows_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "（未匹配到符合条件的明细记录）"
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join([header, sep, *body])


def run_section_drilldown(
    *,
    store: EnterpriseDataStore,
    snapshot: OpsAnalysisSnapshot,
    section_title: str,
    section_content: str,
    question: str,
    services: ServiceContainer | None = None,
    uploaded_files: list[FileMeta] | None = None,
    offline_note: str = "",
    rewrite_section: bool = False,
) -> SectionDrilldownResult:
    """Execute a fast section-level drill-down (and optional localized section rewrite)."""
    category, rows = _extract_drilldown_rows(store, snapshot, question)

    rag_snippets: list[dict[str, Any]] = []
    if services is not None and uploaded_files:
        doc_ids = [f.file_id for f in uploaded_files if f.file_type in {"pdf", "markdown", "text"}]
        if doc_ids:
            try:
                hits = services.rag.search(question, top_k=3, file_ids=doc_ids)
                for h in hits:
                    rag_snippets.append(
                        {
                            "file_id": h.file_id,
                            "source": h.source,
                            "section_path": h.section_path,
                            "page_number": h.page_number,
                            "content": h.content[:400],
                        }
                    )
            except Exception:  # noqa: BLE001
                rag_snippets = []

    if services is None:
        table_md = _format_rows_markdown(rows)
        note_line = f"\n\n> 财务 BP 线下补充：{offline_note}" if offline_note.strip() else ""
        answer = (
            f"### 局部穿透结果：{section_title}\n"
            f"- **追问问题**：{question}\n"
            f"- **穿透数据表**：`{category}`（命中 {len(rows)} 条明细）\n\n"
            f"{table_md}{note_line}"
        )
        return SectionDrilldownResult(
            section_title=section_title,
            question=question,
            drilldown_category=category,
            answer_markdown=answer,
            supporting_rows=rows,
            rag_snippets=rag_snippets,
            revised_section_markdown=(f"{section_content}\n\n{answer}" if rewrite_section else None),
        )

    rows_json = json.dumps(rows[:12], ensure_ascii=False, indent=2)
    rag_json = json.dumps(rag_snippets, ensure_ascii=False, indent=2) if rag_snippets else "[]"
    offline_block = offline_note.strip() or "无"

    prompt = (
        f"你正在对经营分析报告中的单个章节执行【局部追问下钻】。\n"
        f"目标章节：{section_title}\n"
        f"原章节内容：\n{section_content[:2500]}\n\n"
        f"用户/老板追问：{question}\n"
        f"财务 BP 线下补充说明：{offline_block}\n\n"
        f"确定性底层穿透数据（表 `{category}`，严格以此为准，严禁编造数字）：\n{rows_json}\n\n"
        f"相关内部文档摘录：\n{rag_json}\n\n"
        "要求：\n"
        "1. 严格基于上述底层穿透数据、文档摘录与线下补充直接给出精准、简洁、带明细表的 Markdown 回答。\n"
        "2. 若文档摘录与线下补充均未解释某异常原因，必须明确标注【原因缺失 / 待核实】，严禁编造。\n"
    )
    resp = services.fast_llm.invoke(
        [
            ("system", "你是一位严谨的企业财务 BP 专家，正在执行局部数据穿透与问答，严禁幻觉。"),
            ("user", prompt),
        ]
    )
    answer_md = resp.content if hasattr(resp, "content") else str(resp)

    revised: str | None = None
    if rewrite_section:
        rev_prompt = (
            f"请将下方【原章节内容】与【最新局部穿透/补录结论】融合成一份更新后的完整单章节 Markdown（保持该章节原有标题层级，仅输出更新后的本节正文，不输出其他章节）：\n\n"
            f"【原章节内容】\n{section_content}\n\n"
            f"【最新局部穿透/补录结论】\n{answer_md}"
        )
        rev_resp = services.strong_llm.invoke(
            [
                ("system", "你是企业首席财务 BP，正在局部修订报告中的单个章节，确保数字精准且不破坏其他章节引用。"),
                ("user", rev_prompt),
            ]
        )
        revised = rev_resp.content if hasattr(rev_resp, "content") else str(rev_resp)

    return SectionDrilldownResult(
        section_title=section_title,
        question=question,
        drilldown_category=category,
        answer_markdown=answer_md,
        supporting_rows=rows,
        rag_snippets=rag_snippets,
        revised_section_markdown=revised,
    )
