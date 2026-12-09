"""Centralized routing edges and Send fan-out logic for the main ResearchGraph.

Reading this file alongside `builder.py` gives a complete picture of the
entire Multi-Agent control flow, HITL checkpoints, and loop boundaries.
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END
from langgraph.types import Send

from deep_research.graph.state import ResearchState

AGENT_NODE_MAP = {
    "web": "web_researcher",
    "rag": "rag_researcher",
    "data_analysis": "data_analyst",
}


def build_task_sends(state: ResearchState) -> list[Send]:
    """Fan-out pending_tasks in parallel to their designated specialist subgraphs."""
    uploaded_files = state.get("uploaded_files", [])
    sends: list[Send] = []

    for task in state.get("pending_tasks", []):
        target_node = AGENT_NODE_MAP[task.agent_type]
        if task.agent_type == "web":
            payload = {"task": task}
        else:
            payload = {"task": task, "uploaded_files": uploaded_files}
        sends.append(Send(target_node, payload))

    return sends


def route_after_preprocessor(
    state: ResearchState,
) -> Literal["biz_stage1", "clarifier"]:
    """Route biz_ops runs through deterministic Stage 1 before planning; general runs to clarifier."""
    if state.get("workflow_mode") == "biz_ops":
        return "biz_stage1"
    return "clarifier"


def route_after_biz_stage1(
    state: ResearchState,
) -> Literal["clarifier", "planner"]:
    """Skip clarifier by default for structured biz_ops playbooks unless explicitly enabled."""
    if state.get("enable_clarifier") is True:
        return "clarifier"
    return "planner"


def route_after_clarifier(
    state: ResearchState,
) -> Literal["clarification_hitl", "planner"]:
    """Route to HITL #1 only when the user query genuinely needs clarification."""
    if state.get("needs_clarification") and state.get("clarification_questions"):
        return "clarification_hitl"
    return "planner"


def route_after_plan_approval(
    state: ResearchState,
) -> list[Send] | Literal["planner", "critic"]:
    """Either loop back to Planner on user feedback, or fan-out approved tasks."""
    if not state.get("plan_approved"):
        return "planner"
    sends = build_task_sends(state)
    return sends if sends else "critic"


def route_after_critic(
    state: ResearchState,
) -> list[Send] | Literal["writer"]:
    """Dispatch targeted follow-up tasks if Critic found gaps, else proceed to Writer."""
    pending_tasks = state.get("pending_tasks", [])
    if pending_tasks:
        return build_task_sends(state)
    return "writer"


def route_after_verifier(
    state: ResearchState,
) -> Literal["writer", "__end__"]:
    """Route back to Writer with review feedback when revision is requested, else finish."""
    if state.get("needs_rewrite"):
        return "writer"
    return END
