"""Chunk-agnostic data contracts for RAG quantitative evaluation & ablation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EvalCategory = Literal[
    "table_qa",            # 表格数值 / 跨页续表 / 财务报表问答
    "exact_code",          # 精确代号 / 错误码 / 法条编号 / 标准条目 ID
    "semantic_paraphrase", # 口语化 / 同义改写 / 语义检索问答
    "section_specific",    # 章节强依赖 / 上下文定位问答
    "multi_hop",           # 多跳综合（单文档跨章或跨文档对比，需 2~3 条分散证据）
    "cross_lingual",       # 跨语种检索（中问英 / 英问中 / 中英对照文档）
]
EvalDifficulty = Literal["easy", "medium", "hard"]
EvalLanguage = Literal["zh", "en", "zh_en"]
EvalSource = Literal["financebench_human", "llm_generated", "human_authored"]
ReviewStatus = Literal["pending", "approved", "needs_edit", "rejected"]


class GoldEvidence(BaseModel):
    """Single chunk-agnostic golden evidence unit (decoupled from any specific chunk_id)."""

    evidence_id: str = Field(..., description="Unique evidence ID within sample, e.g. ev_1")
    file_id: str = Field(..., description="Corpus document ID, e.g. fin_02, acad_03, law_cn_03")
    filename: str = Field(default="", description="Source filename for readability")
    page_range: list[int] | None = Field(
        default=None,
        description="Optional 1-based [start_page, end_page] for PDFs; None for MD/TXT",
    )
    section_hint: str = Field(default="", description="Section breadcrumb hint from parsed doc")
    evidence_text: str = Field(
        ...,
        description="Verbatim supporting excerpt from the source document (used for deterministic matching)",
    )
    key_facts: list[str] = Field(
        default_factory=list,
        description="2-5 exact numbers, identifiers, or phrases that must be present in matching evidence",
    )
    relevance: Literal[1, 2] = Field(
        default=2,
        description="Graded relevance for NDCG@K: 2 = core direct evidence, 1 = supporting context",
    )


class EvalSample(BaseModel):
    """One labeled query sample in the RAG evaluation benchmark."""

    sample_id: str = Field(..., description="Unique sample ID, e.g. fb_001 or gen_001")
    source: EvalSource = "llm_generated"
    domain: str = Field(..., description="Domain bucket, e.g. academic, finance_macro, law_cn")
    language: EvalLanguage = "en"
    category: EvalCategory
    difficulty: EvalDifficulty = "medium"
    query: str = Field(..., description="User-facing evaluation query")
    reference_answer: str = Field(
        default="",
        description="Concise ground-truth answer for human review and optional faithfulness eval",
    )
    target_file_ids: list[str] = Field(
        default_factory=list,
        description="Relevant document IDs for scoped retrieval (or reference in corpus-wide retrieval)",
    )
    gold_evidences: list[GoldEvidence] = Field(
        ...,
        min_length=1,
        description="1+ chunk-agnostic golden evidence units required to answer the query",
    )
    review_status: ReviewStatus = "pending"
    review_notes: str = ""
    external_id: str = Field(
        default="",
        description="Original ID when imported from an external benchmark (e.g. financebench_id)",
    )
