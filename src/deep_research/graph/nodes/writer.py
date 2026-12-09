"""Writer node: synthesizes audited EvidenceNotes into a grounded Markdown report."""

from __future__ import annotations

from typing import Any

from deep_research.domain import load_metric_dictionary
from deep_research.graph.nodes.helpers import format_notes_context, format_outline_context
from deep_research.graph.state import ResearchState
from deep_research.prompts.biz_ops import BIZ_WRITER_SYSTEM_PROMPT, BIZ_WRITER_USER_TEMPLATE
from deep_research.prompts.writer import (
    WRITER_REVISION_USER_TEMPLATE,
    WRITER_SYSTEM_PROMPT,
    WRITER_USER_TEMPLATE,
)
from deep_research.services.interfaces import ServiceContainer

_PLAYBOOK_LABELS = {
    "mbr_qbr": "月度/季度经营复盘（MBR/QBR）",
    "anomaly_diagnosis": "单指标异动诊断",
}


def make_writer_node(services: ServiceContainer):
    def writer_node(state: ResearchState) -> dict[str, Any]:
        outline_text = format_outline_context(
            state.get("report_outline", []),
            state.get("outline_sections"),
        )
        clarified_query = state.get("clarified_query") or state["user_query"]
        notes_context = format_notes_context(state.get("research_notes", []))
        verifier_feedback = (state.get("verifier_feedback") or "").strip()
        previous_draft = (state.get("draft_report") or "").strip()
        language = state.get("report_language") or services.settings.report.language

        is_biz_ops = state.get("workflow_mode") == "biz_ops" and bool(state.get("ops_snapshot"))
        system_prompt = BIZ_WRITER_SYSTEM_PROMPT if is_biz_ops else WRITER_SYSTEM_PROMPT

        if verifier_feedback and previous_draft:
            user_prompt = WRITER_REVISION_USER_TEMPLATE.format(
                clarified_query=clarified_query,
                outline_text=outline_text or "请按逻辑自动组织章节",
                notes_context=notes_context,
                draft_report=previous_draft,
                verifier_feedback=verifier_feedback,
                language=language,
            )
        elif is_biz_ops:
            critic_review = state.get("critic_review")
            critic_notes = (
                "\n".join(f"- {issue}" for issue in critic_review.faithfulness_issues)
                if critic_review and critic_review.faithfulness_issues
                else "无"
            )
            playbook = state.get("biz_playbook") or "mbr_qbr"
            mdict = load_metric_dictionary(state.get("domain_id") or "saas_ops")
            bp_notes = (state.get("bp_offline_notes") or "").strip() or (
                "无（财务 BP 未提供额外线下说明；凡内部文档未说明原因的异常必须显式标注【原因缺失 / 待核实】）"
            )
            user_prompt = BIZ_WRITER_USER_TEMPLATE.format(
                playbook=playbook,
                playbook_name=_PLAYBOOK_LABELS.get(playbook, playbook),
                analysis_quarter=state.get("analysis_quarter") or mdict.default_analysis_quarter,
                clarified_query=clarified_query,
                language=language,
                outline_text=outline_text or "请按经分金字塔结构组织章节",
                bp_offline_notes=bp_notes,
                metric_dict_summary=mdict.format_prompt_summary(),
                notes_context=notes_context,
                critic_notes=critic_notes,
            )
        else:
            critic_review = state.get("critic_review")
            critic_notes = (
                "\n".join(f"- {issue}" for issue in critic_review.faithfulness_issues)
                if critic_review and critic_review.faithfulness_issues
                else "无"
            )
            user_prompt = WRITER_USER_TEMPLATE.format(
                clarified_query=clarified_query,
                outline_text=outline_text or "请按逻辑自动组织章节",
                notes_context=notes_context,
                critic_notes=critic_notes,
                language=language,
            )

        messages = [
            ("system", system_prompt),
            ("user", user_prompt),
        ]
        response = services.strong_llm.invoke(messages)
        draft = response.content if hasattr(response, "content") else str(response)
        return {
            "draft_report": draft,
            "verifier_feedback": "",
            "needs_rewrite": False,
        }

    return writer_node
