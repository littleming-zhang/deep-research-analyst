"""Comprehensive tests for the 5 system upgrades:
1. Planner structured outline (OutlineSection) & localized partial AI replanning
2. LLM-scripted PPT skill system + custom .pptx master template upload & rendering
3. Two-stage sentence-level Verifier (deterministic numeric + fast_llm semantic entailment)
4. Claim-level citations (claim_id across web/rag/data_analysis/biz_ops)
5. Selection-anchored side chat, surgical patching, local fact verification, web search, and undo stack
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.util import Inches

from deep_research.core.config import AppSettings
from deep_research.core.schemas import (
    EvidenceNote,
    FileMeta,
    GroundedClaim,
    OutlineSection,
    ResearchPlanOutput,
    SentenceVerificationBatchOutput,
    SentenceVerificationItem,
    SubTask,
)
from deep_research.domain.biz_kit import SaasOpsAnalyzer
from deep_research.domain.data_source import EnterpriseDataStore
from deep_research.domain.metrics import load_metric_dictionary
from deep_research.domain.ppt_exporter import plan_presentation_deck, render_deck_to_pptx
from deep_research.domain.ppt_skills import PptTemplateStore, load_ppt_skills
from deep_research.domain.selection_chat import (
    SelectionAnchor,
    apply_surgical_patches,
    locate_anchor_in_markdown,
    run_selection_chat,
)
from deep_research.graph.nodes.planner import make_planner_node, validate_edited_plan
from deep_research.graph.nodes.verifier import make_verifier_node, verifier_node
from deep_research.services.interfaces import SearchResult, ServiceContainer
from deep_research.services.stubs import StubCodeSandboxService, StubRAGService, StubSearchService
from deep_research.web.services.run_repository import RunRepository

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "domains" / "saas_ops" / "nebula_cloud.db"


class _FakeStructuredLLM:
    """Minimal structured-output LLM fake for deterministic unit tests."""

    def __init__(self, responses: dict[type, Any]) -> None:
        self._responses = responses
        self.prompts: list[str] = []

    def with_structured_output(self, schema: type, **_kwargs: Any):
        outer = self

        class _Runner:
            def invoke(self, messages: Any):
                outer.prompts.append(str(messages))
                if schema not in outer._responses:
                    raise RuntimeError(f"No scripted response for {schema}")
                val = outer._responses[schema]
                return val(messages) if callable(val) else val

        return _Runner()


class _FakeWebSearch(StubSearchService):
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, max_results: int = 5, **_kwargs: Any) -> list[SearchResult]:
        self.queries.append(query)
        return [
            SearchResult(
                title="竞品星辰数科 2024Q3 降价策略报道",
                url="https://example.com/competitor-news",
                snippet="星辰数科在华北市场推出 6.5 折促销方案，重点争夺年费 300 万以上 KA 客户。",
                score=0.95,
            )
        ]


# ---------------------------------------------------------------------------
# 1. Planner Structured Outline & Localized Partial AI Replanning
# ---------------------------------------------------------------------------


def test_planner_partial_replan_preserves_locked_sections_and_tasks() -> None:
    # Even if LLM attempts to alter S1 and T1, deterministic lock enforcement must keep them intact!
    llm_plan = ResearchPlanOutput(
        outline_sections=[
            OutlineSection(section_id="S1", title="被LLM误改的锁死标题", key_points=["乱改的要点"]),
            OutlineSection(
                section_id="S2",
                title="华北外包红线与违规定制深度剖析",
                key_points=["列出未审批项目清单", "对比外包单价与预算红线"],
                writing_requirements="附项目明细表",
            ),
        ],
        tasks=[
            SubTask(task_id="T1", section_title="被LLM误改的锁死标题", query="乱改的任务1", agent_type="web"),
            SubTask(
                task_id="T2",
                section_title="华北外包红线与违规定制深度剖析",
                query="定向追查华北未审批外包项目的具体人天超支与供应商单价",
                agent_type="web",
            ),
        ],
    )
    fake_llm = _FakeStructuredLLM({ResearchPlanOutput: llm_plan})
    services = ServiceContainer(
        settings=AppSettings(),
        strong_llm=fake_llm,  # type: ignore[arg-type]
        fast_llm=fake_llm,  # type: ignore[arg-type]
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
    )
    planner = make_planner_node(services)

    old_s1 = OutlineSection(
        section_id="S1",
        title="一、核心经营总览",
        key_points=["大盘营收与毛利达成"],
        writing_requirements="保持一页纸风格",
    )
    old_s2 = OutlineSection(section_id="S2", title="二、成本分析", key_points=["原要点"])
    old_t1 = SubTask(task_id="T1", section_title="一、核心经营总览", query="原任务1", agent_type="web")
    old_t2 = SubTask(task_id="T2", section_title="二、成本分析", query="原任务2", agent_type="web")

    out = planner(
        {
            "user_query": "经营复盘",
            "report_outline": [old_s1.title, old_s2.title],
            "outline_sections": [old_s1, old_s2],
            "plan_tasks": [old_t1, old_t2],
            "plan_feedback": "仅重写 S2 和 T2，聚焦华北外包红线",
            "replan_target_section_ids": ["S2"],
            "replan_target_task_ids": ["T2"],
            "uploaded_files": [],
        }
    )

    assert "[已锁定] S1" in fake_llm.prompts[0]
    assert "[待修改] S2" in fake_llm.prompts[0]
    # S1 and T1 must remain verbatim!
    assert out["outline_sections"][0].title == "一、核心经营总览"
    assert out["outline_sections"][0].key_points == ["大盘营收与毛利达成"]
    assert out["outline_sections"][0].writing_requirements == "保持一页纸风格"
    assert out["plan_tasks"][0].query == "原任务1"
    # S2 and T2 must reflect the new localized replan!
    assert out["outline_sections"][1].title == "华北外包红线与违规定制深度剖析"
    assert out["outline_sections"][1].writing_requirements == "附项目明细表"
    assert "未审批外包项目" in out["plan_tasks"][1].query
    assert out["report_outline"] == ["一、核心经营总览", "华北外包红线与违规定制深度剖析"]


def test_validate_edited_plan_supports_structured_outline_sections() -> None:
    clean_outline, clean_sections, safe_tasks = validate_edited_plan(
        {"uploaded_files": []},
        {
            "outline_sections": [
                {
                    "section_id": "S1",
                    "title": "市场趋势",
                    "key_points": ["规模增速", "竞争格局"],
                    "writing_requirements": "引用权威数据",
                }
            ],
            "plan_tasks": [
                {
                    "task_id": "T1",
                    "section_title": "市场趋势",
                    "query": "调研2025市场规模",
                    "agent_type": "web",
                    "target_file_ids": [],
                }
            ],
        },
    )
    assert clean_outline == ["市场趋势"]
    assert len(clean_sections) == 1
    assert clean_sections[0].key_points == ["规模增速", "竞争格局"]
    assert len(safe_tasks) == 1


# ---------------------------------------------------------------------------
# 2. PPT Skill Catalog + Custom .pptx Master Template + Export
# ---------------------------------------------------------------------------


def test_ppt_skills_and_custom_master_export(tmp_path: Path) -> None:
    skills = load_ppt_skills(PROJECT_ROOT)
    skill_ids = {s.skill_id for s in skills}
    assert {"executive_navy", "consulting_mbb", "board_dark", "investor_pitch"} <= skill_ids

    # Build a deck via deterministic fallback and render with built-in skill
    md = (
        "# 星云数科 2024Q3 经营复盘\n\n"
        "## 一、大盘达成\n- 实际营收 4,604.00 万元，达成率 95.92%。\n- 整体毛利率 69.20%。\n\n"
        "## 二、止血行动\n- 严控华北外包费用率至 12% 以内。\n"
    )
    deck = plan_presentation_deck(
        title="星云数科 2024Q3 经营复盘",
        markdown=md,
        skill_id="board_dark",
        project_root=PROJECT_ROOT,
    )
    assert len(deck.slides) >= 4
    raw_pptx = render_deck_to_pptx(deck, skill_id="board_dark", project_root=PROJECT_ROOT)
    parsed = Presentation(io.BytesIO(raw_pptx))
    assert len(parsed.slides) == len(deck.slides)

    # Create a custom corporate .pptx master, upload to PptTemplateStore, and render onto it
    master_prs = Presentation()
    master_prs.slide_width = Inches(10.0)
    master_prs.slide_height = Inches(7.5)
    master_prs.slides.add_slide(master_prs.slide_layouts[0])  # sample slide should be stripped
    master_buf = io.BytesIO()
    master_prs.save(master_buf)

    store = PptTemplateStore(tmp_path / "ppt_templates")
    meta = store.save_template("corp_master.pptx", master_buf.getvalue(), display_name="企业标准母版")
    assert meta.name == "企业标准母版"
    assert meta.slide_width_in == 10.0
    assert len(meta.layouts) >= 1

    custom_pptx = render_deck_to_pptx(
        deck,
        skill_id="executive_navy",
        template_path=Path(meta.path),
        project_root=PROJECT_ROOT,
    )
    parsed_custom = Presentation(io.BytesIO(custom_pptx))
    assert round(float(parsed_custom.slide_width) / 914400.0, 2) == 10.0
    assert len(parsed_custom.slides) == len(deck.slides)


# ---------------------------------------------------------------------------
# 3 & 4. Claim-Level Citations + Two-Stage Sentence Verifier
# ---------------------------------------------------------------------------


def test_claim_ids_and_two_stage_verifier_catch_number_and_semantic_errors() -> None:
    note = EvidenceNote(
        source_id="web_T1",
        task_id="T1",
        agent_type="web",
        source_ref="https://example.com/report",
        key_findings="2025年市场规模增长20%，头部厂商份额35%。",
        grounded_claims=[
            GroundedClaim(
                claim="2025年市场规模增长20%",
                evidence_text="根据行业统计，2025年市场规模同比增长20%。",
                url="https://example.com/report",
                title="行业年报",
            ),
            GroundedClaim(
                claim="头部厂商份额35%",
                evidence_text="前三大厂商合计市场份额达到35%。",
                url="https://example.com/report",
                title="行业年报",
            ),
        ],
    )
    # Auto-assigned claim IDs
    assert note.grounded_claims[0].claim_id == "web_T1_c1"
    assert note.grounded_claims[1].claim_id == "web_T1_c2"

    # Stage 1 deterministic check catches fabricated number 500% citing web_T1_c1 (which says 20%)
    bad_num_draft = "# 报告\n\n2025年市场规模暴涨 500% [web_T1_c1]。\n"
    res1 = verifier_node({"draft_report": bad_num_draft, "research_notes": [note]})
    assert any("500" in e for e in res1["citation_errors"])
    assert res1["verification_findings"][0]["severity"] == "error"

    # Stage 2 LLM semantic check catches exaggeration even when numbers match
    stage2_output = SentenceVerificationBatchOutput(
        items=[
            SentenceVerificationItem(
                sentence_id="S1",
                sentence="头部厂商已彻底垄断全球市场，份额达35%。",
                cited_ids=["web_T1_c2"],
                verdict="exaggerated_or_contradicted",
                severity="warning",
                reason="原文仅称前三大厂商合计份额35%，并未提及“彻底垄断全球市场”。",
                suggested_fix="改为“前三大厂商合计市场份额达到35%”。",
            )
        ]
    )
    fake_fast_llm = _FakeStructuredLLM({SentenceVerificationBatchOutput: stage2_output})
    settings = AppSettings()
    settings.workflow.max_verify_retries = 0
    services = ServiceContainer(
        settings=settings,
        strong_llm=object(),  # type: ignore[arg-type]
        fast_llm=fake_fast_llm,  # type: ignore[arg-type]
        search=StubSearchService(),
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
    )
    v_node = make_verifier_node(services)
    exag_draft = "# 报告\n\n头部厂商已彻底垄断全球市场，份额达35% [web_T1_c2]。\n"
    res2 = v_node({"draft_report": exag_draft, "research_notes": [note]})
    assert any("夸大/矛盾" in e for e in res2["citation_errors"])
    assert res2["verification_findings"][0]["verdict"] == "exaggerated_or_contradicted"
    assert res2["verification_findings"][0]["severity"] == "warning"


# ---------------------------------------------------------------------------
# 5. Selection-Anchored Side Chat, Surgical Patching, Web Search & Undo
# ---------------------------------------------------------------------------


def test_surgical_anchor_disambiguates_duplicate_number_and_preserves_other_text() -> None:
    report = (
        "## 一、大盘达成\n\n"
        "华东区毛利率提升至 12.5%，表现稳健。\n\n"
        "## 二、成本预警\n\n"
        "华北区外包费用率升至 12.5%，触及警戒线。\n"
    )
    span = locate_anchor_in_markdown(
        report,
        "12.5%",
        prefix="华北区外包费用率升至 ",
        suffix="，触及警戒线",
        section_title="二、成本预警",
    )
    assert span is not None
    assert report[span[0] : span[1]] == "12.5%"
    # Must locate the SECOND 12.5%, not the first!
    assert span[0] > report.index("二、成本预警")

    patched, applied = apply_surgical_patches(
        report,
        [
            {
                "original_text": "12.5%",
                "replacement_text": "19.8%",
                "context_before": "华北区外包费用率升至 ",
                "context_after": "，触及警戒线",
                "section_title": "二、成本预警",
            }
        ],
    )
    assert applied == 1
    assert "华东区毛利率提升至 12.5%，表现稳健。" in patched
    assert "华北区外包费用率升至 19.8%，触及警戒线。" in patched


def test_selection_chat_web_search_local_verification_and_undo(tmp_path: Path) -> None:
    mdict = load_metric_dictionary("saas_ops")
    store = EnterpriseDataStore.from_file_paths([DB_PATH], metrics=mdict)
    snapshot = SaasOpsAnalyzer(store).analyze(quarter="2024Q3")
    web_search = _FakeWebSearch()
    services = ServiceContainer(
        settings=AppSettings(),
        strong_llm=object(),  # type: ignore[arg-type] # uses deterministic fallback cleanly
        fast_llm=object(),  # type: ignore[arg-type]
        search=web_search,
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
    )

    report = "## 一、高危风险\n\n华南 2024-09 销售费用突刺 38.00 万元【原因缺失 / 待核实】。\n"
    res = run_selection_chat(
        report_markdown=report,
        selections=[
            SelectionAnchor(
                id="sel_1",
                selected_text="38.00 万元【原因缺失 / 待核实】",
                prefix="华南 2024-09 销售费用突刺 ",
                suffix="。",
                section_title="一、高危风险",
            )
        ],
        instruction="请查一下竞品最新动态，并修改为已核实预付峰会赞助费",
        mode="edit",
        store=store,
        snapshot=snapshot,
        services=services,
        offline_note="财务BP核实：GL-202409-S9901 合计 38 万为预付峰会赞助费",
        allow_web_search=True,
    )
    assert res.intent == "edit"
    assert len(web_search.queries) == 1
    assert len(res.web_sources) == 1
    assert len(res.patches) == 1
    assert res.patches[0].verification_status == "passed"

    # Undo history in RunRepository
    repo = RunRepository(tmp_path / "runs.db")
    repo.create("run_undo_1", "测试撤销")
    depth1 = repo.push_report_history("run_undo_1", "v1 原文")
    assert depth1 == 1
    repo.save_report_override("run_undo_1", "v2 局部改后")
    restored, remaining = repo.pop_report_history("run_undo_1")
    assert restored == "v1 原文"
    assert remaining == 0


def test_selection_chat_works_in_general_mode_with_real_csv_and_web_search() -> None:
    csv_path = PROJECT_ROOT / "data" / "real_annual_reports" / "financial_metrics_5companies_2022_2025.csv"
    assert csv_path.is_file()
    web_search = _FakeWebSearch()
    services = ServiceContainer(
        settings=AppSettings(),
        strong_llm=object(),  # type: ignore[arg-type]
        fast_llm=object(),  # type: ignore[arg-type]
        search=web_search,
        rag=StubRAGService(),
        sandbox=StubCodeSandboxService(),
    )
    report = "## 一、财务对比\n\n用友网络 2025 年归母净利润为 -13.89 亿元，经营现金流转正至 8.12 亿元。\n"
    res = run_selection_chat(
        report_markdown=report,
        selections=[
            SelectionAnchor(
                id="sel_g1",
                selected_text="-13.89 亿元",
                prefix="用友网络 2025 年归母净利润为 ",
                suffix="，经营现金流转正至 8.12 亿元。",
                section_title="一、财务对比",
            )
        ],
        instruction="核对这个数字是否准确，并查一下竞品最新动态",
        mode="ask",
        store=None,
        snapshot=None,
        uploaded_files=[
            FileMeta(
                file_id="csv_real_1",
                filename=csv_path.name,
                file_type="csv",
                file_path=str(csv_path),
            )
        ],
        services=services,
        allow_web_search=True,
    )
    assert res.intent == "ask"
    assert res.drilldown_category == csv_path.name
    assert any(str(r.get("company_name")) == "用友网络" for r in res.supporting_rows)
    assert len(res.web_sources) == 1
