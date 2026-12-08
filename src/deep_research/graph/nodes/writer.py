"""Writer node: synthesizes audited EvidenceNotes into a grounded Markdown report."""

from __future__ import annotations

from typing import Any

from deep_research.graph.nodes.helpers import format_notes_context
from deep_research.graph.state import ResearchState
from deep_research.prompts.writer import (
    WRITER_REVISION_USER_TEMPLATE,
    WRITER_SYSTEM_PROMPT,
    WRITER_USER_TEMPLATE,
)
from deep_research.services.interfaces import ServiceContainer


def make_writer_node(services: ServiceContainer):
    def writer_node(state: ResearchState) -> dict[str, Any]:
        outline_text = "\n".join(
            f"{i}. {title}" for i, title in enumerate(state.get("report_outline", []), start=1)
        )
        clarified_query = state.get("clarified_query") or state["user_query"]
        notes_context = format_notes_context(state.get("research_notes", []))
        verifier_feedback = (state.get("verifier_feedback") or "").strip()
        previous_draft = (state.get("draft_report") or "").strip()

        language = state.get("report_language") or services.settings.report.language
        if verifier_feedback and previous_draft:
            user_prompt = WRITER_REVISION_USER_TEMPLATE.format(
                clarified_query=clarified_query,
                outline_text=outline_text or "请按逻辑自动组织章节",
                notes_context=notes_context,
                draft_report=previous_draft,
                verifier_feedback=verifier_feedback,
                language=language,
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
            ("system", WRITER_SYSTEM_PROMPT),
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
