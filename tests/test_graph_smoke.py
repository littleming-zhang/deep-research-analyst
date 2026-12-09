"""End-to-end smoke tests for the full compiled ResearchGraph (zero API cost)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.types import Command

from deep_research.core.config import AppSettings
from deep_research.core.schemas import (
    ClarificationDecision,
    CodeGenOutput,
    CriticReview,
    QueryRewriteOutput,
    RAGClaimDraft,
    RAGClaimReview,
    RAGClaimVerificationOutput,
    RAGDistillOutput,
    RAGEvidenceCheckOutput,
    RAGQueryRewriteOutput,
    RAGSubQuery,
    ResearchPlanOutput,
    SpecialistFindingOutput,
    SubTask,
    WebClaimDraft,
    WebClaimReview,
    WebClaimVerificationOutput,
    WebDistillOutput,
    WebEvidenceCheckOutput,
    WebQueryPlanOutput,
    WebSubQuery,
)
from deep_research.graph.builder import build_research_graph
from deep_research.memory.checkpointer import memory_checkpointer
from deep_research.services.interfaces import CodeExecutionResult, ServiceContainer
from deep_research.services.stubs import StubRAGService, StubSearchService, StubWebFetcherService


@dataclass
class _FakeAIResponse:
    content: str


class _ScriptedLLM:
    """Deterministic scripted LLM supporting structured outputs and plain invoke."""

    def __init__(
        self,
        need_clarification: bool = True,
        fail_first_critic: bool = True,
        bad_writer_rounds: int = 0,
    ) -> None:
        self.need_clarification = need_clarification
        self.fail_first_critic = fail_first_critic
        self.bad_writer_rounds = bad_writer_rounds
        self.plan_calls = 0
        self.critic_calls = 0
        self.writer_calls = 0
        self.writer_prompts: list[str] = []

    def invoke(self, messages: Any, **kwargs: Any) -> _FakeAIResponse:
        # Writer node invokes raw LLM to produce grounded Markdown report
        self.writer_calls += 1
        user_msg = messages[-1][1] if isinstance(messages, list) and messages else str(messages)
        self.writer_prompts.append(user_msg)
        if self.writer_calls <= self.bad_writer_rounds:
            return _FakeAIResponse(
                content=(
                    "# 深度调研报告\n\n"
                    "## 核心发现\n"
                    "存在伪造引用 [web_FAKE] 和无效图表 ![缺失图](outputs/missing_chart.png)。\n"
                )
            )
        citations = [f"[{tag}]" for tag in re.findall(r"### \[([A-Za-z0-9_]+)\]", user_msg)]
        cite_str = " ".join(citations) or "[web_T1]"
        return _FakeAIResponse(
            content=f"# 深度调研报告\n\n## 核心发现\n基于多源证据分析，核心趋势明确 {cite_str}。\n"
        )

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        llm = self

        class _StructuredRunner:
            def invoke(self, messages: Any) -> Any:
                if schema is ClarificationDecision:
                    if llm.need_clarification:
                        return ClarificationDecision(
                            needs_clarification=True,
                            questions=["本次分析重点关注国内市场还是全球市场？"],
                            clarified_query="聚焦核心经营与竞品对比分析",
                        )
                    return ClarificationDecision(
                        needs_clarification=False,
                        questions=[],
                        clarified_query="2025年开源推理框架对比调研",
                    )

                if schema is ResearchPlanOutput:
                    llm.plan_calls += 1
                    return ResearchPlanOutput(
                        report_outline=["1. 行业与竞品动态", "2. 私有文档洞察", "3. 销售数据分析"],
                        tasks=[
                            SubTask(
                                task_id="T1",
                                section_title="1. 行业与竞品动态",
                                query="调研竞品最新进展",
                                agent_type="web",
                            ),
                            SubTask(
                                task_id="T2",
                                section_title="2. 私有文档洞察",
                                query="提取年报核心指标",
                                agent_type="rag",
                                target_file_ids=["doc_1"],
                            ),
                            SubTask(
                                task_id="T3",
                                section_title="3. 销售数据分析",
                                query="计算各区域营收汇总",
                                agent_type="data_analysis",
                                target_file_ids=["csv_1"],
                            ),
                        ],
                    )

                if schema is QueryRewriteOutput:
                    return QueryRewriteOutput(
                        queries=["competitor pricing benchmark 2025", "竞品最新动态"]
                    )

                if schema is WebQueryPlanOutput:
                    return WebQueryPlanOutput(
                        sub_queries=[
                            WebSubQuery(
                                query="competitor pricing benchmark 2025",
                                time_range="year",
                                topic="general",
                                intent="metrics",
                            ),
                            WebSubQuery(
                                query="竞品最新动态",
                                time_range="month",
                                topic="news",
                                intent="news",
                            ),
                        ],
                        reasoning="中英双语并行覆盖竞品定价基准与近期新闻动态",
                    )

                if schema is WebEvidenceCheckOutput:
                    return WebEvidenceCheckOutput(is_sufficient=True)

                if schema is WebDistillOutput:
                    user_msg = messages[-1][1] if isinstance(messages, list) and messages else ""
                    did_matches = re.findall(r"\[doc_id=([^\s|\]]+)", user_msg)
                    did = did_matches[0] if did_matches else "W1"
                    return WebDistillOutput(
                        claims=[
                            WebClaimDraft(
                                claim="示例网页包含技术参数、基准测试数据与最新进展说明。",
                                evidence_text="包含详尽的技术参数、行业基准测试数据与最新进展说明",
                                doc_id=did,
                            )
                        ],
                        key_findings="示例网页包含技术参数、基准测试数据与最新进展说明。",
                        status="found",
                    )

                if schema is WebClaimVerificationOutput:
                    return WebClaimVerificationOutput(
                        reviews=[
                            WebClaimReview(claim_index=0, verdict="attributed", source_role="secondary")
                        ]
                    )

                if schema is RAGQueryRewriteOutput:
                    return RAGQueryRewriteOutput(
                        sub_queries=[RAGSubQuery(query="年报核心指标营收增长")],
                        reasoning="直接改写年报核心财务指标查询",
                    )

                if schema is RAGEvidenceCheckOutput:
                    return RAGEvidenceCheckOutput(is_sufficient=True)

                if schema is RAGDistillOutput:
                    user_msg = messages[-1][1] if isinstance(messages, list) and messages else ""
                    cid_matches = re.findall(r"\[chunk_id=([^\s|\]]+)", user_msg)
                    cid = cid_matches[0] if cid_matches else "doc_1_p1"
                    return RAGDistillOutput(
                        claims=[
                            RAGClaimDraft(
                                claim="占位文档说明 M2 阶段将升级为 BM25 与向量混合检索。",
                                evidence_text="M2 阶段将升级为 BM25 + 向量混合检索与 Rerank 重排。",
                                chunk_id=cid,
                            )
                        ],
                        key_findings="占位文档说明 M2 阶段将升级为 BM25 与向量混合检索。",
                        status="found",
                    )

                if schema is RAGClaimVerificationOutput:
                    return RAGClaimVerificationOutput(
                        reviews=[RAGClaimReview(claim_index=0, verdict="supported")]
                    )

                if schema is CodeGenOutput:
                    return CodeGenOutput(
                        reasoning="Calculate regional revenue totals from CSV.",
                        python_code="print('east_revenue=1200')",
                    )

                if schema is SpecialistFindingOutput:
                    return SpecialistFindingOutput(
                        key_findings="证据已提取并核实，指标趋势正向增长。",
                        raw_quotes=["verified_fact: +18.4% YoY"],
                        status="found",
                    )

                if schema is CriticReview:
                    llm.critic_calls += 1
                    if llm.fail_first_critic and llm.critic_calls == 1:
                        return CriticReview(
                            passed=False,
                            coverage_score=3,
                            faithfulness_issues=["缺少竞品定价策略的外部佐证"],
                            missing_tasks=[
                                SubTask(
                                    task_id="R1_T1",
                                    section_title="1. 行业与竞品动态",
                                    query="补充调研竞品最新定价策略",
                                    agent_type="web",
                                )
                            ],
                        )
                    return CriticReview(
                        passed=True,
                        coverage_score=5,
                        faithfulness_issues=[],
                        missing_tasks=[],
                    )

                raise AssertionError(f"Unexpected schema in test: {schema}")

        return _StructuredRunner()


class _FlakyOnceSandbox:
    """Fails on first execution and succeeds on second to verify Data Analyst self-healing loop."""

    def __init__(self) -> None:
        self.attempts = 0

    def execute(
        self,
        code: str,
        input_files: list[str] | None = None,
        workdir: str | None = None,
    ) -> CodeExecutionResult:
        self.attempts += 1
        if self.attempts == 1:
            return CodeExecutionResult(
                success=False, stdout="", stderr="KeyError: 'revenue_col'"
            )
        return CodeExecutionResult(
            success=True,
            stdout="east_revenue=1200",
            stderr="",
            generated_charts=[],
        )


def test_full_multi_agent_graph_with_hitl_self_heal_and_critic_loop(tmp_path: Path) -> None:
    sample_md = tmp_path / "annual_report.md"
    sample_md.write_text("# 2024 年报\n华东区 SaaS 续费率 112%。", encoding="utf-8")
    sample_csv = tmp_path / "sales.csv"
    sample_csv.write_text("region,revenue\neast,1200\nwest,800\n", encoding="utf-8")

    llm = _ScriptedLLM(need_clarification=True, fail_first_critic=True)
    sandbox = _FlakyOnceSandbox()
    services = ServiceContainer(
        settings=AppSettings(),
        strong_llm=llm,
        fast_llm=llm,
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=sandbox,
        web_fetcher=StubWebFetcherService(),
    )
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    config = {"configurable": {"thread_id": "smoke-full"}}

    # 1. Start -> pauses at HITL #1 (Clarifier)
    graph.invoke(
        {"user_query": "做一份公司经营复盘", "raw_file_paths": [str(sample_md), str(sample_csv)]},
        config=config,
    )
    snap = graph.get_state(config)
    assert snap.tasks and snap.tasks[0].interrupts[0].value["type"] == "clarification"

    # 2. Resume HITL #1 -> Planner runs -> pauses at HITL #2 (Plan Approval)
    graph.invoke(Command(resume="聚焦国内市场"), config=config)
    snap = graph.get_state(config)
    assert snap.tasks and snap.tasks[0].interrupts[0].value["type"] == "plan_approval"
    assert llm.plan_calls == 1

    # 3. Reject plan once with feedback -> Planner re-runs -> pauses at HITL #2 again
    graph.invoke(Command(resume="请把竞品定价也纳入分析"), config=config)
    snap = graph.get_state(config)
    assert snap.tasks and snap.tasks[0].interrupts[0].value["type"] == "plan_approval"
    assert llm.plan_calls == 2

    # 4. Approve plan -> parallel Web + RAG + DataAnalyst (self-heals after 1 error)
    #    -> Critic fails round 1 -> targeted follow-up Web R1_T1 -> Critic passes -> Writer -> Verifier
    final_state = graph.invoke(Command(resume="approve"), config=config)

    assert sandbox.attempts == 2  # Verified code self-healing loop!
    assert llm.critic_calls == 2  # Verified bounded Critic reflection loop!
    assert final_state["revision_count"] == 1
    note_ids = {n.source_id for n in final_state["research_notes"]}
    assert note_ids == {"web_T1", "rag_T2", "data_T3", "web_R1_T1"}
    assert final_state["citation_errors"] == []
    assert "深度调研报告" in final_state["final_report"]


def test_adaptive_routing_skips_rag_and_data_without_files() -> None:
    llm = _ScriptedLLM(need_clarification=False, fail_first_critic=False)
    sandbox = _FlakyOnceSandbox()
    services = ServiceContainer(
        settings=AppSettings(),
        strong_llm=llm,
        fast_llm=llm,
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=sandbox,
        web_fetcher=StubWebFetcherService(),
    )
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    config = {"configurable": {"thread_id": "smoke-web-only"}}

    # Clarifier skips directly to Planner -> pauses at HITL #2 (Plan Approval)
    graph.invoke({"user_query": "对比 vLLM 和 SGLang 推理性能", "raw_file_paths": []}, config=config)
    snap = graph.get_state(config)
    assert snap.tasks and snap.tasks[0].interrupts[0].value["type"] == "plan_approval"

    # Even though mock Planner emitted rag/data_analysis tasks, guardrail remaps them to web!
    final_state = graph.invoke(Command(resume="approve"), config=config)
    assert sandbox.attempts == 0
    assert all(n.agent_type == "web" for n in final_state["research_notes"])
    assert final_state["citation_errors"] == []


def test_verifier_feedback_loops_back_to_writer_and_fixes_errors() -> None:
    llm = _ScriptedLLM(
        need_clarification=False,
        fail_first_critic=False,
        bad_writer_rounds=1,
    )
    services = ServiceContainer(
        settings=AppSettings(),
        strong_llm=llm,
        fast_llm=llm,
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=_FlakyOnceSandbox(),
        web_fetcher=StubWebFetcherService(),
    )
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    config = {"configurable": {"thread_id": "smoke-verifier-self-heal"}}

    graph.invoke({"user_query": "对比 vLLM 和 SGLang 推理性能", "raw_file_paths": []}, config=config)
    final_state = graph.invoke(Command(resume="approve"), config=config)

    assert llm.writer_calls == 2
    assert "审稿人（Verifier）打回意见" in llm.writer_prompts[1]
    assert "web_FAKE" in llm.writer_prompts[1]
    assert "outputs/missing_chart.png" in llm.writer_prompts[1]
    assert final_state["verify_retry_count"] == 1
    assert final_state["citation_errors"] == []
    assert final_state["needs_rewrite"] is False
    assert "自动化校验提示" not in final_state["final_report"]


def test_verifier_stops_at_max_verify_retries_and_appends_warning() -> None:
    settings = AppSettings()
    settings.workflow.max_verify_retries = 2
    llm = _ScriptedLLM(
        need_clarification=False,
        fail_first_critic=False,
        bad_writer_rounds=99,
    )
    services = ServiceContainer(
        settings=settings,
        strong_llm=llm,
        fast_llm=llm,
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=_FlakyOnceSandbox(),
        web_fetcher=StubWebFetcherService(),
    )
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    config = {"configurable": {"thread_id": "smoke-verifier-bounded"}}

    graph.invoke({"user_query": "对比 vLLM 和 SGLang 推理性能", "raw_file_paths": []}, config=config)
    final_state = graph.invoke(Command(resume="approve"), config=config)

    assert llm.writer_calls == 3  # 1 initial + 2 bounded revisions
    assert final_state["verify_retry_count"] == 2
    assert final_state["needs_rewrite"] is False
    assert any("web_FAKE" in err for err in final_state["citation_errors"])
    assert "经 2 轮修订后仍存在问题" in final_state["final_report"]
