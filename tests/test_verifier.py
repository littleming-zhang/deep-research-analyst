"""Unit tests for the deterministic citation & chart verifier node."""

from __future__ import annotations

from deep_research.core.config import AppSettings
from deep_research.core.schemas import EvidenceNote
from deep_research.graph.nodes.verifier import make_verifier_node, verifier_node
from deep_research.services.interfaces import ServiceContainer
from deep_research.services.stubs import StubCodeSandboxService, StubRAGService, StubSearchService


def _sample_notes() -> list[EvidenceNote]:
    return [
        EvidenceNote(
            source_id="web_T1",
            task_id="T1",
            agent_type="web",
            source_ref="https://example.com",
            key_findings="市场规模增长 20%",
            raw_quotes=["2025年增长20%"],
        ),
        EvidenceNote(
            source_id="data_T2",
            task_id="T2",
            agent_type="data_analysis",
            source_ref="csv_1",
            key_findings="华东区营收第一",
            raw_quotes=["east=500"],
            chart_paths=["outputs/east_chart.png"],
        ),
    ]


def test_verifier_passes_valid_citations_and_ignores_markdown_links() -> None:
    draft = (
        "# 研报\n\n"
        "市场规模增长 20% [web_T1]，参考[官网链接](https://example.com)。\n"
        "华东区营收领先 [data_T2]。\n"
        "![区域图](outputs/east_chart.png)\n"
    )
    result = verifier_node({"draft_report": draft, "research_notes": _sample_notes()})
    assert result["citation_errors"] == []
    assert result["final_report"] == draft


def test_verifier_catches_hallucinated_citations_and_bad_charts() -> None:
    draft = (
        "# 研报\n\n"
        "公司市值翻倍 [web_FAKE] 且研发投入领先 [99]。\n"
        "![假图表](outputs/does_not_exist.png)\n"
    )
    result = verifier_node({"draft_report": draft, "research_notes": _sample_notes()})
    errors = result["citation_errors"]
    assert any("web_FAKE" in e for e in errors)
    assert any("[99]" in e for e in errors)
    assert any("does_not_exist.png" in e for e in errors)
    assert result["needs_rewrite"] is False
    assert "自动化校验提示" in result["final_report"]


def test_verifier_requests_rewrite_with_actionable_feedback_under_retry_limit() -> None:
    draft = (
        "# 研报\n\n"
        "公司市值翻倍 [web_FAKE]。\n"
        "![假图表](outputs/does_not_exist.png)\n"
    )
    result = verifier_node(
        {
            "draft_report": draft,
            "research_notes": _sample_notes(),
            "verify_retry_count": 0,
            "max_verify_retries": 2,
        }
    )
    assert result["needs_rewrite"] is True
    assert result["verify_retry_count"] == 1
    assert "final_report" not in result
    feedback = result["verifier_feedback"]
    assert "web_FAKE" in feedback
    assert "does_not_exist.png" in feedback
    assert "[web_T1]" in feedback
    assert "[data_T2]" in feedback
    assert "outputs/east_chart.png" in feedback


def test_verifier_falls_back_with_warning_when_retry_limit_reached() -> None:
    draft = "# 研报\n\n无任何引用的正文内容。\n"
    result = verifier_node(
        {
            "draft_report": draft,
            "research_notes": _sample_notes(),
            "verify_retry_count": 2,
            "max_verify_retries": 2,
        }
    )
    assert result["needs_rewrite"] is False
    assert result["citation_errors"]
    assert "经 2 轮修订后仍存在问题" in result["final_report"]
    assert "自动化校验提示" in result["final_report"]


def test_make_verifier_node_uses_settings_defaults() -> None:
    settings = AppSettings()
    settings.workflow.max_verify_retries = 2
    settings.report.require_citations = False
    services = ServiceContainer(
        settings=settings,
        strong_llm=object(),  # type: ignore[arg-type]
        fast_llm=object(),  # type: ignore[arg-type]
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
    )
    node = make_verifier_node(services)
    # No citations required -> passes cleanly
    passed = node({"draft_report": "# 研报\n\n纯总结内容。", "research_notes": _sample_notes()})
    assert passed["needs_rewrite"] is False
    assert passed["citation_errors"] == []
    assert passed["final_report"] == "# 研报\n\n纯总结内容。"

    # Hallucinated citation still caught -> triggers rewrite using workflow.max_verify_retries=2
    rejected = node({"draft_report": "# 研报\n\n引用 [web_FAKE]。", "research_notes": _sample_notes()})
    assert rejected["needs_rewrite"] is True
    assert rejected["verify_retry_count"] == 1
