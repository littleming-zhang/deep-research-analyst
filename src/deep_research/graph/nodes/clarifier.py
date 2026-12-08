"""Clarifier node + separate HITL interrupt node (avoids re-running LLM on resume)."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import ClarificationDecision
from deep_research.graph.nodes.helpers import format_files_summary
from deep_research.graph.state import ResearchState
from deep_research.prompts.clarifier import CLARIFIER_SYSTEM_PROMPT, CLARIFIER_USER_TEMPLATE
from deep_research.services.interfaces import ServiceContainer


def make_clarifier_node(services: ServiceContainer):
    def clarifier_node(state: ResearchState) -> dict[str, Any]:
        override = state.get("enable_clarifier")
        enabled = (
            services.settings.workflow.enable_clarifier if override is None else bool(override)
        )
        if not enabled:
            return {
                "needs_clarification": False,
                "clarification_questions": [],
                "clarified_query": state["user_query"],
            }

        files_summary = format_files_summary(state.get("uploaded_files", []))
        messages = [
            ("system", CLARIFIER_SYSTEM_PROMPT),
            (
                "user",
                CLARIFIER_USER_TEMPLATE.format(
                    user_query=state["user_query"],
                    files_summary=files_summary,
                ),
            ),
        ]
        decision = invoke_structured(services.strong_llm, ClarificationDecision, messages)
        return {
            "needs_clarification": decision.needs_clarification and bool(decision.questions),
            "clarification_questions": decision.questions[:3],
            "clarified_query": decision.clarified_query or state["user_query"],
        }

    return clarifier_node


def clarification_hitl_node(state: ResearchState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() so the user can answer clarifying questions."""
    user_answers = interrupt(
        {
            "type": "clarification",
            "message": "为了确保调研方向精准，请补充确认以下问题（可直接回车跳过）：",
            "questions": state.get("clarification_questions", []),
        }
    )

    answer_text = str(user_answers).strip() if user_answers is not None else ""
    base_query = state.get("clarified_query") or state["user_query"]
    merged_query = (
        f"{base_query}\n\n【用户补充说明】：{answer_text}" if answer_text else base_query
    )
    return {
        "clarification_answers": answer_text,
        "clarified_query": merged_query,
        "needs_clarification": False,
    }
