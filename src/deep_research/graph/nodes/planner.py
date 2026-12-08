"""Planner node + separate Plan Approval HITL interrupt node."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import ResearchPlanOutput, SubTask
from deep_research.graph.nodes.helpers import format_files_summary, sanitize_tasks_against_files
from deep_research.graph.state import ResearchState
from deep_research.prompts.planner import PLANNER_SYSTEM_PROMPT, PLANNER_USER_TEMPLATE
from deep_research.services.interfaces import ServiceContainer


def make_planner_node(services: ServiceContainer):
    def planner_node(state: ResearchState) -> dict[str, Any]:
        uploaded_files = state.get("uploaded_files", [])
        messages = [
            ("system", PLANNER_SYSTEM_PROMPT),
            (
                "user",
                PLANNER_USER_TEMPLATE.format(
                    clarified_query=state.get("clarified_query") or state["user_query"],
                    files_summary=format_files_summary(uploaded_files),
                    plan_feedback=state.get("plan_feedback") or "无",
                ),
            ),
        ]
        plan = invoke_structured(services.strong_llm, ResearchPlanOutput, messages)
        safe_tasks = sanitize_tasks_against_files(plan.tasks, uploaded_files)

        override_approval = state.get("enable_plan_approval")
        require_approval = (
            services.settings.workflow.enable_plan_approval
            if override_approval is None
            else bool(override_approval)
        )
        return {
            "report_outline": plan.report_outline,
            "plan_tasks": safe_tasks,
            "pending_tasks": safe_tasks,
            "plan_approved": not require_approval,
        }

    return planner_node


def validate_edited_plan(
    state: ResearchState, response: dict[str, Any]
) -> tuple[list[str], list[SubTask]]:
    """Validate human edits before resuming the graph and inside the HITL node."""
    outline = response.get("report_outline")
    tasks = response.get("plan_tasks")
    clean_outline = [
        str(title).strip()
        for title in (outline if outline is not None else state.get("report_outline", []))
    ]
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
    table_ids = {f.file_id for f in files if f.file_type in {"csv", "excel"}}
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

    return clean_outline, sanitize_tasks_against_files(edited_tasks, files)


def plan_approval_hitl_node(state: ResearchState) -> dict[str, Any]:
    """Pause execution so the user can approve the outline/tasks or request revisions."""
    if state.get("plan_approved"):
        return {"plan_approved": True}

    response = interrupt(
        {
            "type": "plan_approval",
            "message": "请审阅调研大纲与任务分配；输入 approve 确认执行，或输入修改意见重新规划：",
            "report_outline": state.get("report_outline", []),
            "plan_tasks": [t.model_dump() for t in state.get("plan_tasks", [])],
        }
    )

    # Support both dict payloads (API/tests) and plain string inputs (CLI)
    if isinstance(response, dict):
        approved = bool(response.get("approved", False))
        feedback = str(response.get("feedback", "")).strip()
    else:
        text = str(response).strip() if response is not None else ""
        approved = text.lower() in {"", "y", "yes", "ok", "approve", "approved", "确认", "同意"}
        feedback = "" if approved else text

    if approved:
        if not isinstance(response, dict) or (
            response.get("report_outline") is None and response.get("plan_tasks") is None
        ):
            return {"plan_approved": True, "plan_feedback": None}
        clean_outline, safe_tasks = validate_edited_plan(state, response)
        return {
            "plan_approved": True,
            "plan_feedback": None,
            "report_outline": clean_outline,
            "plan_tasks": safe_tasks,
            "pending_tasks": safe_tasks,
        }
    return {"plan_approved": False, "plan_feedback": feedback}
