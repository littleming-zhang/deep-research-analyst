"""LangGraph State definitions: Main Graph State + Isolated Specialist Subgraph States."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from deep_research.core.schemas import (
    BizPlaybook,
    CriticReview,
    EvidenceNote,
    FileMeta,
    OutlineSection,
    SubTask,
    WorkflowMode,
)


class ResearchState(TypedDict, total=False):
    """Global shared state for the main Deep Research & Data Analysis graph."""

    # 1. Input & preprocessed file context
    user_query: str
    raw_file_paths: list[str]
    uploaded_files: list[FileMeta]
    # Optional per-run overrides (None falls back to settings.yaml)
    enable_clarifier: bool | None
    enable_plan_approval: bool | None
    report_language: str | None

    # 1b. Vertical Enterprise Operations Analysis (biz_ops) context
    workflow_mode: WorkflowMode
    biz_playbook: BizPlaybook | None
    domain_id: str
    analysis_quarter: str | None
    ops_snapshot: dict[str, Any] | None
    bp_offline_notes: str | None
    unexplained_anomaly_ids: list[str]

    # 2. Clarification (Clarifier + HITL #1)
    needs_clarification: bool
    clarification_questions: list[str]
    clarification_answers: str | None
    clarified_query: str

    # 3. Planning & Approval (Planner + HITL #2)
    report_outline: list[str]
    outline_sections: list[OutlineSection]
    plan_tasks: list[SubTask]
    plan_approved: bool
    plan_feedback: str | None
    replan_target_section_ids: list[str]
    replan_target_task_ids: list[str]

    # 4. Fan-Out / Fan-In parallel research
    pending_tasks: list[SubTask]
    research_notes: Annotated[list[EvidenceNote], operator.add]

    # 5. Quality control, report generation, and error tracking
    critic_review: CriticReview | None
    revision_count: int
    max_revisions: int
    draft_report: str
    citation_errors: list[str]
    verification_findings: list[dict[str, Any]]
    verifier_feedback: str
    verify_retry_count: int
    max_verify_retries: int
    needs_rewrite: bool
    final_report: str
    run_errors: Annotated[list[str], operator.add]


# ---------------------------------------------------------------------------
# Isolated Specialist Subgraph States (Context Isolation)
# ---------------------------------------------------------------------------


class SpecialistOutputState(TypedDict, total=False):
    """Strict output contract for all specialist subgraphs.

    Prevents parallel subgraphs from writing back shared input keys like
    `uploaded_files` and causing LangGraph InvalidUpdateError conflicts.
    """

    research_notes: list[EvidenceNote]
    run_errors: list[str]


class WebResearcherState(TypedDict, total=False):
    """Private state for the Deep Web Research specialist subgraph (multi-hop + deep fetch)."""

    task: SubTask
    hop_count: int
    max_hops: int
    pending_queries: list[dict[str, Any]]
    executed_queries: list[str]
    ranked_results: list[dict[str, Any]]
    evidence_pool: list[dict[str, Any]]
    discovered_primary_links: list[dict[str, Any]]
    is_sufficient: bool
    missing_aspects: list[str]
    contradictions: list[str]
    raw_search_context: str
    source_ref: str
    # Shared output keys merged back into ResearchState via reducers:
    research_notes: list[EvidenceNote]
    run_errors: list[str]


class RAGResearcherState(TypedDict, total=False):
    """Private state for the RAG Research specialist subgraph (supports iterative multi-hop retrieval)."""

    task: SubTask
    uploaded_files: list[FileMeta]
    # 迭代多跳检索内部状态
    hop_count: int                      # 已执行的检索轮数
    max_hops: int                       # 最大检索轮数（默认 2）
    document_catalog_text: str          # 格式化后的全部授权文档名录（文件名/首页标题/代表章节）
    section_catalog_text: str           # 格式化后的全部授权文件章节目录清单（含页码）
    pending_queries: list[dict[str, Any]]   # 本轮待执行的子查询列表（序列化 RAGSubQuery）
    pending_section_reads: list[dict[str, Any]]  # 本轮待执行的定向跳章/按页精读请求（序列化 RAGSectionReadRequest）
    executed_queries: list[str]         # 已执行过的查询词记录（防止多跳重复查询）
    collected_evidence: list[dict[str, Any]]  # 累积的去重检索切片与 source_query 映射
    is_sufficient: bool                 # 证据自检是否已充分
    missing_aspects: list[str]          # 若不充分，记录待追查的信息缺口
    requires_inference: bool            # 后验反思判定：原文未直接表态但可基于原文结构做显式推导
    calculation_result: str             # Python 沙箱对已召回原始数据的精确验算输出（空串表示未触发）
    raw_rag_context: str
    source_ref: str
    # Shared output keys merged back into ResearchState via reducers:
    research_notes: list[EvidenceNote]
    run_errors: list[str]


class DataAnalystState(TypedDict, total=False):
    """Private state for the Data Analyst subgraph (includes code self-healing loop)."""

    task: SubTask
    uploaded_files: list[FileMeta]
    input_file_paths: list[str]
    input_file_map: dict[str, str]
    file_context: str
    generated_code: str
    exec_success: bool
    exec_stdout: str
    exec_stderr: str
    chart_paths: list[str]
    code_retry_count: int
    max_code_retries: int
    # Shared output keys merged back into ResearchState via reducers:
    research_notes: list[EvidenceNote]
    run_errors: list[str]
