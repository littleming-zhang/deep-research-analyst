"""End-to-end Phase 3 tests: biz_ops two-stage LangGraph, HITL BP notes, FP&A verifier & drilldown."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.types import Command

from deep_research.core.config import AppSettings
from deep_research.core.schemas import (
    CriticReview,
    RAGClaimDraft,
    RAGClaimReview,
    RAGClaimVerificationOutput,
    RAGDistillOutput,
    RAGEvidenceCheckOutput,
    RAGQueryRewriteOutput,
    RAGSubQuery,
    ResearchPlanOutput,
    SubTask,
)
from deep_research.domain import (
    EnterpriseDataStore,
    SaasOpsAnalyzer,
    run_section_drilldown,
)
from deep_research.graph.builder import build_research_graph
from deep_research.memory.checkpointer import memory_checkpointer
from deep_research.prompts.biz_ops import BIZ_ANOMALY_OUTLINE, BIZ_MBR_QBR_OUTLINE
from deep_research.services.interfaces import CodeExecutionResult, ServiceContainer
from deep_research.services.stubs import StubRAGService, StubSearchService, StubWebFetcherService

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_DIR = REPO_ROOT / "data" / "domains" / "saas_ops"
DB_PATH = DOMAIN_DIR / "nebula_cloud.db"
DOCS_DIR = DOMAIN_DIR / "docs"


@dataclass
class _FakeAIResponse:
    content: str


class _StubSandbox:
    def execute(self, code: str, input_files: list[str] | None = None) -> CodeExecutionResult:
        return CodeExecutionResult(success=False, stderr="Docker disabled in unit test")


class _ScriptedBizLLM:
    """Deterministic scripted LLM for testing biz_ops Stage 2 RAG, Planner, Critic & Writer."""

    def __init__(
        self,
        *,
        playbook: str = "mbr_qbr",
        bad_first_writer: bool = False,
    ) -> None:
        self.playbook = playbook
        self.bad_first_writer = bad_first_writer
        self.planner_prompts: list[str] = []
        self.writer_prompts: list[str] = []
        self.writer_calls = 0

    def invoke(self, messages: Any, **kwargs: Any) -> _FakeAIResponse:
        self.writer_calls += 1
        user_msg = messages[-1][1] if isinstance(messages, list) and messages else str(messages)
        self.writer_prompts.append(user_msg)

        # Support localized section drilldown calls cleanly
        if "局部追问下钻" in user_msg:
            return _FakeAIResponse(
                content="### 穿透结论\n已穿透至总账凭证 `GL-202409-S9901`（23万）与 `GL-202409-S9902`（15万），结合财务 BP 线下补充确认属于预付 Q4 峰会赞助费。"
            )
        if "局部修订报告中的单个章节" in str(messages[0][1]) or "更新后的完整单章节" in user_msg:
            return _FakeAIResponse(
                content="## 三、核心异常破案（局部修订版）\n华南 9 月 38 万元销售费用已由财务 BP 线下核实为 Q4 峰会预付款 [biz_anomalies]。"
            )

        if self.bad_first_writer and self.writer_calls == 1:
            # Deliberately omit exact headline GM (69.20%) AND omit 【待核实】 marker for South spike!
            return _FakeAIResponse(
                content=(
                    "# 星云数科 2024Q3 经营分析报告\n\n"
                    "## 一、大盘总览\n"
                    "2024Q3 营收 4,604.00 万元，整体毛利率约 75.00% [biz_scorecard]。\n"
                    "## 三、异常归因\n"
                    "华南 9 月销售费用增加主要是季节性市场投放节奏变化 [biz_anomalies][rag_T1]。\n"
                )
            )

        # Compliant grounded executive report
        bp_line = (
            "（财务 BP 线下核实补充：已核实为预付 Q4 峰会赞助费）"
            if "预付 Q4 峰会赞助费" in user_msg
            else "【原因缺失 / 待核实】现有内部文档未说明华南 2024-09 销售费用突刺（凭证 GL-202409-S9901/S9902），请向华南财务核实。"
        )
        return _FakeAIResponse(
            content=(
                "# 星云数科 2024Q3 经营分析研报\n\n"
                "## 一、高管总览：营收达成 99.33% 掩盖华北缺口 -308 万，毛利率 69.20% 亮红灯\n"
                "2024Q3 公司实际确认收入 4,604.00 万元，整体毛利率 69.20%（低于预算 3.38 pct）[biz_scorecard]。\n\n"
                "## 二、营收与毛利零残差归因\n"
                "毛利率环比下滑主因华北外包成本飙升 [biz_bridges]。\n\n"
                "## 三、核心异常破案与旧账追踪\n"
                "华北突破 AI-2024Q2-02 12% 外包红线至 18.55%，涉及未审批项目 PRJ-2024Q3-N01~N03 [biz_anomalies][rag_T1]。\n"
                f"华南 2024-09 销售费用突刺 +46.39 万元：{bp_line} [biz_anomalies]。\n\n"
                "## 五、止血行动方案与 What-If 测算\n"
                "压降华北外包率至 12% 可节约 79.72 万元，Q4 保盘挽回 4 家高危 KA 守住 480 万 ARR [biz_whatif]。\n"
            )
        )

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        llm = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                user_msg = messages[-1][1] if isinstance(messages, list) and messages else str(messages)
                if schema is ResearchPlanOutput:
                    llm.planner_prompts.append(user_msg)
                    outline = BIZ_MBR_QBR_OUTLINE if llm.playbook == "mbr_qbr" else BIZ_ANOMALY_OUTLINE
                    return ResearchPlanOutput(
                        report_outline=list(outline),
                        tasks=[
                            SubTask(
                                task_id="T1",
                                section_title=outline[2],
                                query="核查 2024Q2 经分会纪要 AI-2024Q2-02 外包红线执行情况与华北非标项目根因",
                                agent_type="rag",
                                target_file_ids=["doc_1"],
                            )
                        ],
                    )
                if schema is RAGQueryRewriteOutput:
                    return RAGQueryRewriteOutput(
                        sub_queries=[RAGSubQuery(query="华北外包红线 AI-2024Q2-02 非标项目")],
                        target_file_ids=[],
                        target_sections=[],
                    )
                if schema is RAGEvidenceCheckOutput:
                    return RAGEvidenceCheckOutput(is_sufficient=True, missing_aspects=[], follow_up_queries=[])
                if schema is RAGDistillOutput:
                    return RAGDistillOutput(
                        key_findings="华北绕过 AI-2024Q2-02 20 人天 VP 联审红线导致外包成本激增。",
                        claims=[
                            RAGClaimDraft(
                                claim="华北未执行 Q2 经分会 AI-2024Q2-02 12% 外包红线要求。",
                                evidence_text="外包实施成本率严格控制在 <=12% 红线以内。",
                                chunk_id="stub_c1",
                            )
                        ],
                    )
                if schema is RAGClaimVerificationOutput:
                    return RAGClaimVerificationOutput(
                        reviews=[RAGClaimReview(claim_index=0, supported=True, reason="原文明确支持")]
                    )
                if schema is CriticReview:
                    return CriticReview(passed=True, coverage_score=5, faithfulness_issues=[], missing_tasks=[])
                raise AssertionError(f"Unexpected structured schema: {schema}")

        return _Runner()


def _make_services(tmp_path: Path, llm: _ScriptedBizLLM) -> ServiceContainer:
    settings = AppSettings()
    settings.sandbox.mode = "stub"
    settings.sandbox.chart_output_root = str(tmp_path / "charts")
    settings.workflow.max_revisions = 1
    settings.workflow.max_verify_retries = 2
    return ServiceContainer(
        settings=settings,
        strong_llm=llm,
        fast_llm=llm,
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=_StubSandbox(),
        web_fetcher=StubWebFetcherService(),
    )


def test_biz_ops_mbr_qbr_two_stage_with_hitl_and_bp_notes(tmp_path: Path) -> None:
    llm = _ScriptedBizLLM(playbook="mbr_qbr", bad_first_writer=False)
    services = _make_services(tmp_path, llm)
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    cfg = {"configurable": {"thread_id": "test-biz-mbr-1"}}

    # Start graph with read-only SQLite DB + 2 corporate docs
    raw_files = [
        str(DB_PATH),
        str(DOCS_DIR / "03_2024Q2_qbr_minutes_action_items.md"),
        str(DOCS_DIR / "08_2024Q3_delivery_operations_report.md"),
    ]
    paused = graph.invoke(
        {
            "user_query": "请生成星云数科 2024Q3 季度经营复盘报告",
            "raw_file_paths": raw_files,
            "workflow_mode": "biz_ops",
            "biz_playbook": "mbr_qbr",
            "domain_id": "saas_ops",
            "analysis_quarter": "2024Q3",
            "enable_plan_approval": True,
        },
        config=cfg,
    )

    # Should pause cleanly at HITL #2 (skipping HITL #1 clarifier!) with Stage 1 anomalies already computed!
    assert "__interrupt__" in paused
    interrupt_val = paused["__interrupt__"][0].value
    assert interrupt_val["type"] == "plan_approval"
    assert len(interrupt_val["ops_anomalies"]) == 6
    assert interrupt_val["data_audit"]["overall_status"] == "passed"

    # Verify Planner received Stage 1 brief + Metric Dictionary
    assert llm.planner_prompts
    assert "大盘均值陷阱" in llm.planner_prompts[0]
    assert "指标口径字典" in llm.planner_prompts[0]

    # Resume with Finance BP offline note explaining South Sept 38w spike
    final = graph.invoke(
        Command(
            resume={
                "approved": True,
                "bp_offline_notes": "已向华南财务核实，GL-202409-S9901/S9902 合计38万是预付 Q4 峰会赞助费",
            }
        ),
        config=cfg,
    )

    assert final["citation_errors"] == []
    assert final["ops_snapshot"] is not None
    assert len(final["ops_snapshot"]["chart_paths"]) == 4
    assert "预付 Q4 峰会赞助费" in final["final_report"]
    # Confirm 4 deterministic Stage 1 notes + Stage 2 RAG note all recorded
    source_ids = {n.source_id for n in final["research_notes"]}
    assert {"biz_scorecard", "biz_bridges", "biz_anomalies", "biz_whatif", "rag_T1"}.issubset(source_ids)


def test_biz_ops_verifier_catches_wrong_kpi_and_unexplained_hallucination_then_rewrites(
    tmp_path: Path,
) -> None:
    llm = _ScriptedBizLLM(playbook="mbr_qbr", bad_first_writer=True)
    services = _make_services(tmp_path, llm)
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    cfg = {"configurable": {"thread_id": "test-biz-verify-1"}}

    final = graph.invoke(
        {
            "user_query": "请生成星云数科 2024Q3 季度经营复盘报告",
            "raw_file_paths": [
                str(DB_PATH),
                str(DOCS_DIR / "03_2024Q2_qbr_minutes_action_items.md"),
            ],
            "workflow_mode": "biz_ops",
            "biz_playbook": "mbr_qbr",
            "analysis_quarter": "2024Q3",
            "enable_plan_approval": False,
        },
        config=cfg,
    )

    # Writer must have been invoked twice: 1st bad draft caught by Verifier, 2nd draft passed!
    assert llm.writer_calls == 2
    assert "经分数字一致性校验失败" in llm.writer_prompts[1]
    assert "反幻觉红线未通过" in llm.writer_prompts[1]
    assert final["citation_errors"] == []
    assert "【原因缺失 / 待核实】" in final["final_report"]
    assert "69.20%" in final["final_report"]


def test_biz_ops_anomaly_diagnosis_playbook(tmp_path: Path) -> None:
    llm = _ScriptedBizLLM(playbook="anomaly_diagnosis", bad_first_writer=False)
    services = _make_services(tmp_path, llm)
    graph = build_research_graph(services, checkpointer=memory_checkpointer())
    cfg = {"configurable": {"thread_id": "test-biz-anom-1"}}

    final = graph.invoke(
        {
            "user_query": "为什么 2024Q3 华北毛利率大幅下滑？",
            "raw_file_paths": [
                str(DB_PATH),
                str(DOCS_DIR / "05_2024Q3_north_region_review.md"),
                str(DOCS_DIR / "08_2024Q3_delivery_operations_report.md"),
            ],
            "workflow_mode": "biz_ops",
            "biz_playbook": "anomaly_diagnosis",
            "analysis_quarter": "2024Q3",
            "enable_plan_approval": False,
        },
        config=cfg,
    )

    assert "单指标异动诊断" in llm.planner_prompts[0]
    assert final["report_outline"] == BIZ_ANOMALY_OUTLINE
    assert final["citation_errors"] == []
    assert final["ops_snapshot"]["analysis_quarter"] == "2024Q3"


def test_section_drilldown_penetrates_gl_vouchers_projects_ar_and_rewrites(tmp_path: Path) -> None:
    store = EnterpriseDataStore.from_sqlite(DB_PATH)
    snap = SaasOpsAnalyzer(store).analyze("2024Q3")

    # 1. Deterministic GL voucher drilldown for South Sept spike
    res_gl = run_section_drilldown(
        store=store,
        snapshot=snap,
        section_title="三、核心异常破案",
        section_content="华南 9 月销售费用突刺待核实。",
        question="查一下华南 2024-09 销售费用突刺对应的总账凭证编号和金额",
    )
    assert res_gl.drilldown_category == "gl_financial_entries"
    voucher_ids = {r["entry_id"] for r in res_gl.supporting_rows}
    assert {"GL-202409-S9901", "GL-202409-S9902"}.issubset(voucher_ids)

    # 2. Deterministic unapproved custom project drilldown
    res_prj = run_section_drilldown(
        store=store,
        snapshot=snap,
        section_title="三、核心异常破案",
        section_content="华北外包率超标。",
        question="列出华北未审批非标定制项目的人天和外包成本明细",
    )
    assert res_prj.drilldown_category == "delivery_projects"
    prj_ids = {r["project_id"] for r in res_prj.supporting_rows}
    assert {"PRJ-2024Q3-N01", "PRJ-2024Q3-N02", "PRJ-2024Q3-N03"}.issubset(prj_ids)

    # 3. AR aging drilldown
    res_ar = run_section_drilldown(
        store=store,
        snapshot=snap,
        section_title="三、核心异常破案",
        section_content="华北逾期应收上升。",
        question="列出华北逾期应收账款明细",
    )
    assert res_ar.drilldown_category == "ar_invoices"
    assert len(res_ar.supporting_rows) > 0
    assert all(r["region"] == "华北" for r in res_ar.supporting_rows)

    # 4. Q4 At-risk KA drilldown
    res_ka = run_section_drilldown(
        store=store,
        snapshot=snap,
        section_title="四、客户资产预警",
        section_content="Q4 存在高危续约。",
        question="列出 Q4 高危到期 KA 客户清单",
    )
    assert res_ka.drilldown_category == "q4_at_risk_kas"
    assert len(res_ka.supporting_rows) == 5

    # 5. LLM-backed localized section rewrite with BP offline note
    llm = _ScriptedBizLLM(playbook="mbr_qbr")
    services = _make_services(tmp_path, llm)
    res_rewrite = run_section_drilldown(
        store=store,
        snapshot=snap,
        section_title="三、核心异常破案",
        section_content="原章节：华南 9 月销售费用待核实。",
        question="核查华南 9 月销售费用总账凭证并结合我补充的说明重写本节",
        services=services,
        offline_note="已确认 38 万元为预付 Q4 峰会赞助费",
        rewrite_section=True,
    )
    assert res_rewrite.revised_section_markdown is not None
    assert "局部修订版" in res_rewrite.revised_section_markdown
