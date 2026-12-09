"""Planner node + separate Plan Approval HITL interrupt node (with structured outline & partial replan)."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import OutlineSection, ResearchPlanOutput, SubTask
from deep_research.domain import OpsAnalysisSnapshot, load_metric_dictionary
from deep_research.graph.nodes.helpers import format_files_summary, sanitize_tasks_against_files
from deep_research.graph.state import ResearchState
from deep_research.prompts.biz_ops import (
    BIZ_ANOMALY_OUTLINE,
    BIZ_MBR_QBR_OUTLINE,
    BIZ_PLANNER_SYSTEM_PROMPT,
    BIZ_PLANNER_USER_TEMPLATE,
)
from deep_research.prompts.planner import PLANNER_SYSTEM_PROMPT, PLANNER_USER_TEMPLATE
from deep_research.services.interfaces import ServiceContainer

_PLAYBOOK_META = {
    "mbr_qbr": ("月度/季度经营复盘（MBR/QBR）", BIZ_MBR_QBR_OUTLINE),
    "anomaly_diagnosis": ("单指标异动诊断", BIZ_ANOMALY_OUTLINE),
}


def _normalize_outline_sections(
    outline_sections: list[Any] | None,
    report_outline: list[str] | None,
) -> list[OutlineSection]:
    """Normalize structured OutlineSection list from either outline_sections or plain report_outline."""
    if outline_sections:
        sections: list[OutlineSection] = []
        seen: set[str] = set()
        for idx, raw in enumerate(outline_sections, start=1):
            sec = (
                raw
                if isinstance(raw, OutlineSection)
                else OutlineSection(title=str(raw).strip())
                if isinstance(raw, str)
                else OutlineSection.model_validate(raw)
            )
            sid = (sec.section_id or "").strip() or f"S{idx}"
            while sid in seen:
                idx += 1
                sid = f"S{idx}"
            seen.add(sid)
            sections.append(sec.model_copy(update={"section_id": sid, "title": sec.title.strip()}))
        return sections
    if report_outline:
        return [
            OutlineSection(section_id=f"S{idx}", title=str(title).strip())
            for idx, title in enumerate(report_outline, start=1)
            if str(title).strip()
        ]
    return []


def _format_current_plan_context(
    sections: list[OutlineSection],
    tasks: list[SubTask],
    target_section_ids: set[str],
    target_task_ids: set[str],
) -> str:
    """Format existing plan with explicit [已锁定] vs [待修改] markers for partial AI replanning."""
    if not sections and not tasks:
        return "（首次规划，无历史计划）"

    has_partial_targets = bool(target_section_ids or target_task_ids)
    lines: list[str] = []
    if has_partial_targets:
        lines.append(
            "【局部定段重规划模式】仅允许改写标记为 [待修改] 的章节与子任务，所有 [已锁定] 项必须原样保留："
        )
    else:
        lines.append("【当前已有计划（全量参考修订）】")

    if sections:
        lines.append("\n当前大纲章节：")
        for sec in sections:
            is_unlocked = (not has_partial_targets) or (sec.section_id in target_section_ids)
            tag = "[待修改]" if is_unlocked else "[已锁定]"
            pts = "；".join(sec.key_points) if sec.key_points else "（无细化要点）"
            req = f" | 写作要求：{sec.writing_requirements}" if sec.writing_requirements else ""
            lines.append(f"- {tag} {sec.section_id} | {sec.title} | 要点：{pts}{req}")

    if tasks:
        lines.append("\n当前研究子任务：")
        for t in tasks:
            is_unlocked = (not has_partial_targets) or (t.task_id in target_task_ids)
            tag = "[待修改]" if is_unlocked else "[已锁定]"
            files_str = f" | files={t.target_file_ids}" if t.target_file_ids else ""
            lines.append(
                f"- {tag} {t.task_id} ({t.agent_type}) -> 章节「{t.section_title}」: {t.query}{files_str}"
            )
    return "\n".join(lines)


def _merge_partial_replan(
    old_sections: list[OutlineSection],
    old_tasks: list[SubTask],
    new_sections: list[OutlineSection],
    new_tasks: list[SubTask],
    target_section_ids: set[str],
    target_task_ids: set[str],
) -> tuple[list[OutlineSection], list[SubTask]]:
    """Deterministically enforce locks so locked sections & tasks are never modified by LLM drift."""
    if not target_section_ids and not target_task_ids:
        return new_sections, new_tasks

    # 1. Merge sections: preserve locked sections verbatim, accept new content for targeted sections
    new_sec_by_id = {s.section_id: s for s in new_sections}
    renamed_titles: dict[str, str] = {}
    merged_sections: list[OutlineSection] = []
    used_new_sec_ids: set[str] = set()

    if old_sections:
        for idx, old in enumerate(old_sections):
            if old.section_id in target_section_ids:
                replacement = new_sec_by_id.get(old.section_id)
                if replacement is None and idx < len(new_sections):
                    cand = new_sections[idx]
                    if cand.section_id not in used_new_sec_ids:
                        replacement = cand
                if replacement is not None and replacement.title.strip():
                    updated = replacement.model_copy(
                        update={"section_id": old.section_id, "locked": False}
                    )
                    if updated.title != old.title:
                        renamed_titles[old.title] = updated.title
                    merged_sections.append(updated)
                    used_new_sec_ids.add(replacement.section_id)
                else:
                    merged_sections.append(old)
            else:
                merged_sections.append(old.model_copy(update={"locked": False}))
    else:
        merged_sections = new_sections

    valid_titles = {s.title for s in merged_sections}
    fallback_title = merged_sections[0].title if merged_sections else ""

    # 2. Merge tasks: preserve locked tasks verbatim (updating section_title only if its section was renamed)
    new_task_by_id = {t.task_id: t for t in new_tasks}
    merged_tasks: list[SubTask] = []
    used_new_task_ids: set[str] = set()

    if old_tasks:
        for old_t in old_tasks:
            if old_t.task_id in target_task_ids:
                replacement = new_task_by_id.get(old_t.task_id)
                if replacement is not None:
                    sec_title = replacement.section_title
                    if sec_title not in valid_titles and fallback_title:
                        sec_title = renamed_titles.get(old_t.section_title, old_t.section_title)
                        if sec_title not in valid_titles:
                            sec_title = fallback_title
                    merged_tasks.append(
                        replacement.model_copy(
                            update={"task_id": old_t.task_id, "section_title": sec_title}
                        )
                    )
                    used_new_task_ids.add(replacement.task_id)
                else:
                    # Target task dropped/replaced or missing -> keep old task synced with renamed title
                    sec_title = renamed_titles.get(old_t.section_title, old_t.section_title)
                    merged_tasks.append(old_t.model_copy(update={"section_title": sec_title}))
            else:
                sec_title = renamed_titles.get(old_t.section_title, old_t.section_title)
                merged_tasks.append(old_t.model_copy(update={"section_title": sec_title}))

        # Allow newly added tasks ONLY when they target unlocked sections (and don't collide with existing IDs)
        existing_task_ids = {t.task_id for t in merged_tasks}
        unlocked_titles = {s.title for s in merged_sections if s.section_id in target_section_ids}
        for nt in new_tasks:
            if nt.task_id in existing_task_ids or nt.task_id in used_new_task_ids:
                continue
            if nt.section_title in unlocked_titles:
                merged_tasks.append(nt)
                existing_task_ids.add(nt.task_id)
    else:
        merged_tasks = new_tasks

    return merged_sections, merged_tasks


def make_planner_node(services: ServiceContainer):
    def planner_node(state: ResearchState) -> dict[str, Any]:
        uploaded_files = state.get("uploaded_files", [])
        old_sections = _normalize_outline_sections(
            state.get("outline_sections"), state.get("report_outline")
        )
        old_tasks = list(state.get("plan_tasks", []))
        target_section_ids = set(state.get("replan_target_section_ids") or [])
        target_task_ids = set(state.get("replan_target_task_ids") or [])
        current_plan_context = _format_current_plan_context(
            old_sections, old_tasks, target_section_ids, target_task_ids
        )

        if state.get("workflow_mode") == "biz_ops" and state.get("ops_snapshot"):
            playbook = state.get("biz_playbook") or "mbr_qbr"
            playbook_name, rec_outline = _PLAYBOOK_META.get(playbook, _PLAYBOOK_META["mbr_qbr"])
            mdict = load_metric_dictionary(state.get("domain_id") or "saas_ops")
            snap = OpsAnalysisSnapshot.model_validate(state["ops_snapshot"])
            messages = [
                ("system", BIZ_PLANNER_SYSTEM_PROMPT),
                (
                    "user",
                    BIZ_PLANNER_USER_TEMPLATE.format(
                        playbook=playbook,
                        playbook_name=playbook_name,
                        clarified_query=state.get("clarified_query") or state["user_query"],
                        recommended_outline="\n".join(rec_outline),
                        metric_dict_summary=mdict.format_prompt_summary(),
                        stage1_brief=snap.format_stage1_brief(),
                        files_summary=format_files_summary(uploaded_files),
                        current_plan_context=current_plan_context,
                        plan_feedback=state.get("plan_feedback") or "无",
                    ),
                ),
            ]
        else:
            messages = [
                ("system", PLANNER_SYSTEM_PROMPT),
                (
                    "user",
                    PLANNER_USER_TEMPLATE.format(
                        clarified_query=state.get("clarified_query") or state["user_query"],
                        files_summary=format_files_summary(uploaded_files),
                        current_plan_context=current_plan_context,
                        plan_feedback=state.get("plan_feedback") or "无",
                    ),
                ),
            ]
        plan = invoke_structured(services.strong_llm, ResearchPlanOutput, messages)
        generated_sections = _normalize_outline_sections(plan.outline_sections, plan.report_outline)
        merged_sections, merged_tasks = _merge_partial_replan(
            old_sections=old_sections,
            old_tasks=old_tasks,
            new_sections=generated_sections,
            new_tasks=plan.tasks,
            target_section_ids=target_section_ids,
            target_task_ids=target_task_ids,
        )
        safe_tasks = sanitize_tasks_against_files(merged_tasks, uploaded_files)
        flat_outline = [s.title for s in merged_sections]

        override_approval = state.get("enable_plan_approval")
        require_approval = (
            services.settings.workflow.enable_plan_approval
            if override_approval is None
            else bool(override_approval)
        )
        return {
            "report_outline": flat_outline,
            "outline_sections": merged_sections,
            "plan_tasks": safe_tasks,
            "pending_tasks": safe_tasks,
            "plan_approved": not require_approval,
            "replan_target_section_ids": [],
            "replan_target_task_ids": [],
        }

    return planner_node


def validate_edited_plan(
    state: ResearchState, response: dict[str, Any]
) -> tuple[list[str], list[OutlineSection], list[SubTask]]:
    """Validate human edits before resuming the graph and inside the HITL node."""
    raw_sections = response.get("outline_sections")
    raw_outline = response.get("report_outline")
    tasks = response.get("plan_tasks")

    if raw_sections is not None:
        clean_sections = _normalize_outline_sections(raw_sections, None)
        clean_outline = [s.title for s in clean_sections]
    elif raw_outline is not None:
        existing_by_title = {
            s.title: s
            for s in _normalize_outline_sections(
                state.get("outline_sections"), state.get("report_outline")
            )
        }
        clean_outline = [str(title).strip() for title in raw_outline]
        clean_sections = [
            existing_by_title[title].model_copy(update={"section_id": f"S{idx}"})
            if title in existing_by_title
            else OutlineSection(section_id=f"S{idx}", title=title)
            for idx, title in enumerate(clean_outline, start=1)
        ]
    else:
        clean_sections = _normalize_outline_sections(
            state.get("outline_sections"), state.get("report_outline")
        )
        clean_outline = [s.title for s in clean_sections]

    if not clean_outline or len(clean_outline) > 15 or any(not title for title in clean_outline):
        raise ValueError("报告大纲需要 1 至 15 个非空章节")

    edited_tasks = [
        SubTask.model_validate(item)
        for item in (tasks if tasks is not None else state.get("plan_tasks", []))
    ]
    if (
        not edited_tasks
        or len(edited_tasks) > 30
        or len({task.task_id for task in edited_tasks}) != len(edited_tasks)
    ):
        raise ValueError("子任务需要 1 至 30 项，且每个任务 ID 必须唯一")

    files = state.get("uploaded_files", [])
    doc_ids = {f.file_id for f in files if f.file_type in {"pdf", "markdown", "text"}}
    table_ids = {f.file_id for f in files if f.file_type in {"csv", "excel", "sqlite"}}
    for task in edited_tasks:
        if not task.query.strip() or not task.section_title.strip():
            raise ValueError(f"任务 {task.task_id} 的研究内容和章节不能为空")
        if task.section_title not in clean_outline:
            raise ValueError(f"任务 {task.task_id} 的章节不在报告大纲中")
        allowed = (
            doc_ids
            if task.agent_type == "rag"
            else table_ids
            if task.agent_type == "data_analysis"
            else set()
        )
        if task.agent_type != "web" and not allowed:
            raise ValueError(f"任务 {task.task_id} 缺少可用的目标文件")
        if set(task.target_file_ids) - allowed:
            raise ValueError(f"任务 {task.task_id} 引用了不匹配的文件 ID")

    return clean_outline, clean_sections, sanitize_tasks_against_files(edited_tasks, files)


def plan_approval_hitl_node(state: ResearchState) -> dict[str, Any]:
    """Pause execution so the user/Finance BP can approve, edit sections/points, or trigger partial AI replan."""
    if state.get("plan_approved"):
        return {"plan_approved": True}

    outline_sections = _normalize_outline_sections(
        state.get("outline_sections"), state.get("report_outline")
    )
    interrupt_payload: dict[str, Any] = {
        "type": "plan_approval",
        "message": "请审阅调研大纲（含各章节要点与写作要求）与任务分配；可直接编辑、勾选部分章节/任务定向重规划，或确认执行：",
        "report_outline": [s.title for s in outline_sections],
        "outline_sections": [s.model_dump() for s in outline_sections],
        "plan_tasks": [t.model_dump() for t in state.get("plan_tasks", [])],
    }
    if state.get("workflow_mode") == "biz_ops" and state.get("ops_snapshot"):
        snap = state["ops_snapshot"]
        interrupt_payload["message"] = (
            "Stage 1 确定性算账已完成。请审阅侦测到的红黄灯异常与 Stage 2 追查计划，"
            "可逐章细化要点、勾选局部重规划或补录线下核实说明后确认执行："
        )
        interrupt_payload["ops_anomalies"] = snap.get("anomalies", [])
        interrupt_payload["data_audit"] = snap.get("audit")
        interrupt_payload["bp_offline_notes"] = state.get("bp_offline_notes") or ""

    response = interrupt(interrupt_payload)

    # Support both dict payloads (API/tests) and plain string inputs (CLI)
    bp_notes: str | None = state.get("bp_offline_notes")
    target_section_ids: list[str] = []
    target_task_ids: list[str] = []
    if isinstance(response, dict):
        approved = bool(response.get("approved", False))
        feedback = str(response.get("feedback", "")).strip()
        if "bp_offline_notes" in response and response["bp_offline_notes"] is not None:
            bp_notes = str(response["bp_offline_notes"]).strip() or None
        target_section_ids = [
            str(s).strip() for s in (response.get("target_section_ids") or []) if str(s).strip()
        ]
        target_task_ids = [
            str(t).strip() for t in (response.get("target_task_ids") or []) if str(t).strip()
        ]
    else:
        text = str(response).strip() if response is not None else ""
        approved = text.lower() in {"", "y", "yes", "ok", "approve", "approved", "确认", "同意"}
        feedback = "" if approved else text

    if approved:
        result: dict[str, Any] = {
            "plan_approved": True,
            "plan_feedback": None,
            "bp_offline_notes": bp_notes,
            "replan_target_section_ids": [],
            "replan_target_task_ids": [],
        }
        if isinstance(response, dict) and (
            response.get("outline_sections") is not None
            or response.get("report_outline") is not None
            or response.get("plan_tasks") is not None
        ):
            clean_outline, clean_sections, safe_tasks = validate_edited_plan(state, response)
            result["report_outline"] = clean_outline
            result["outline_sections"] = clean_sections
            result["plan_tasks"] = safe_tasks
            result["pending_tasks"] = safe_tasks
        return result

    # When requesting AI replan (full or localized), preserve any manual edits submitted alongside feedback
    replan_result: dict[str, Any] = {
        "plan_approved": False,
        "plan_feedback": feedback,
        "bp_offline_notes": bp_notes,
        "replan_target_section_ids": target_section_ids,
        "replan_target_task_ids": target_task_ids,
    }
    if isinstance(response, dict) and (
        response.get("outline_sections") is not None
        or response.get("report_outline") is not None
        or response.get("plan_tasks") is not None
    ):
        try:
            clean_outline, clean_sections, safe_tasks = validate_edited_plan(state, response)
            replan_result["report_outline"] = clean_outline
            replan_result["outline_sections"] = clean_sections
            replan_result["plan_tasks"] = safe_tasks
        except ValueError:
            # Keep existing valid state if draft edits had temporary gaps before AI replan
            pass
    return replan_result
