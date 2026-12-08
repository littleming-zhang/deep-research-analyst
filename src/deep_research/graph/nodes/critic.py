"""Critic / Fact-Checker node with bounded revision control."""

from __future__ import annotations

from typing import Any

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import CriticReview
from deep_research.graph.nodes.helpers import (
    format_files_summary,
    format_notes_context,
    sanitize_tasks_against_files,
)
from deep_research.graph.state import ResearchState
from deep_research.prompts.critic import CRITIC_SYSTEM_PROMPT, CRITIC_USER_TEMPLATE
from deep_research.services.interfaces import ServiceContainer


def make_critic_node(services: ServiceContainer):
    def critic_node(state: ResearchState) -> dict[str, Any]:
        uploaded_files = state.get("uploaded_files", [])
        notes = state.get("research_notes", [])
        revision_count = state.get("revision_count", 0)
        max_revisions = state.get("max_revisions", services.settings.workflow.max_revisions)

        outline_text = "\n".join(
            f"{i}. {title}" for i, title in enumerate(state.get("report_outline", []), start=1)
        )
        messages = [
            ("system", CRITIC_SYSTEM_PROMPT),
            (
                "user",
                CRITIC_USER_TEMPLATE.format(
                    clarified_query=state.get("clarified_query") or state["user_query"],
                    outline_text=outline_text or "（无显式大纲）",
                    files_summary=format_files_summary(uploaded_files),
                    note_count=len(notes),
                    notes_context=format_notes_context(notes),
                    revision_count=revision_count,
                    max_revisions=max_revisions,
                ),
            ),
        ]
        review = invoke_structured(services.strong_llm, CriticReview, messages)

        # Deterministic loop-bound guardrail: only schedule targeted follow-ups under max_revisions
        can_revise = (not review.passed) and (revision_count < max_revisions)
        missing_tasks = (
            sanitize_tasks_against_files(review.missing_tasks, uploaded_files) if can_revise else []
        )
        next_revision_count = revision_count + 1 if missing_tasks else revision_count

        return {
            "critic_review": review,
            "pending_tasks": missing_tasks,
            "revision_count": next_revision_count,
        }

    return critic_node
