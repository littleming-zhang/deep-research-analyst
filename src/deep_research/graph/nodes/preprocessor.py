"""Preprocessor node: non-LLM inspection of uploaded files and state defaults."""

from __future__ import annotations

from typing import Any

from deep_research.graph.state import ResearchState
from deep_research.services.file_loader import inspect_uploaded_files
from deep_research.services.interfaces import ServiceContainer


def make_preprocessor_node(services: ServiceContainer):
    def preprocessor_node(state: ResearchState) -> dict[str, Any]:
        raw_paths = state.get("raw_file_paths", [])
        existing_files = state.get("uploaded_files", [])
        uploaded_files = existing_files or inspect_uploaded_files(raw_paths)

        # Automatically parse & index uploaded non-tabular documents into Hybrid RAG
        if uploaded_files:
            services.rag.index_files(uploaded_files)

        return {
            "uploaded_files": uploaded_files,
            "workflow_mode": state.get("workflow_mode") or "general",
            "domain_id": state.get("domain_id") or "saas_ops",
            "clarified_query": state.get("clarified_query") or state["user_query"],
            "revision_count": state.get("revision_count", 0),
            "max_revisions": state.get("max_revisions", services.settings.workflow.max_revisions),
            "plan_approved": state.get("plan_approved", False),
        }

    return preprocessor_node
