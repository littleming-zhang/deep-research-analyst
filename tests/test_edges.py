"""Unit tests for centralized routing edges and Send fan-out behavior."""

from __future__ import annotations

from langgraph.graph import END
from langgraph.types import Send

from deep_research.core.schemas import FileMeta, SubTask
from deep_research.graph.edges import (
    route_after_clarifier,
    route_after_critic,
    route_after_plan_approval,
    route_after_verifier,
)


def test_route_after_clarifier() -> None:
    assert (
        route_after_clarifier(
            {"needs_clarification": True, "clarification_questions": ["聚焦哪个地区？"]}
        )
        == "clarification_hitl"
    )
    assert (
        route_after_clarifier({"needs_clarification": False, "clarification_questions": []})
        == "planner"
    )


def test_route_after_plan_approval_rejected() -> None:
    assert route_after_plan_approval({"plan_approved": False, "pending_tasks": []}) == "planner"


def test_route_after_plan_approval_fanout() -> None:
    tasks = [
        SubTask(task_id="T1", section_title="行业", query="竞品动态", agent_type="web"),
        SubTask(
            task_id="T2",
            section_title="财报",
            query="毛利率",
            agent_type="rag",
            target_file_ids=["doc_1"],
        ),
        SubTask(
            task_id="T3",
            section_title="销售",
            query="区域增速",
            agent_type="data_analysis",
            target_file_ids=["csv_1"],
        ),
    ]
    files = [
        FileMeta(file_id="doc_1", filename="report.pdf", file_type="pdf", file_path="report.pdf"),
        FileMeta(file_id="csv_1", filename="sales.csv", file_type="csv", file_path="sales.csv"),
    ]
    result = route_after_plan_approval(
        {"plan_approved": True, "pending_tasks": tasks, "uploaded_files": files}
    )
    assert isinstance(result, list)
    assert len(result) == 3
    assert all(isinstance(s, Send) for s in result)
    assert [s.node for s in result] == ["web_researcher", "rag_researcher", "data_analyst"]


def test_route_after_critic_loop_or_writer() -> None:
    assert route_after_critic({"pending_tasks": []}) == "writer"

    followup = [SubTask(task_id="R1_T1", section_title="补查", query="缺失指标", agent_type="web")]
    res = route_after_critic({"pending_tasks": followup})
    assert isinstance(res, list)
    assert len(res) == 1
    assert res[0].node == "web_researcher"


def test_route_after_verifier_rewrite_or_end() -> None:
    assert route_after_verifier({"needs_rewrite": True}) == "writer"
    assert route_after_verifier({"needs_rewrite": False}) == END
    assert route_after_verifier({}) == END
