"""One-click RAG ablation experiment runner (Layer A1 Chunking, Layer A2 Retrieval, Layer B Agentic).

Key design guarantees:
- Every index runs in an isolated in-memory Qdrant client (`:memory:`), never touching production `data/qdrant`.
- Variants sharing the same parsing/chunking configuration reuse a single built index in memory.
- Embedding & Rerank API calls go through persistent SQLite caches (`CachedEmbeddingProvider`, `CachedRerankerProvider`).
- Supports `--scope global` (needle-in-a-haystack across all corpus docs) and `--scope scoped` (per-sample `target_file_ids`).
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from qdrant_client import QdrantClient

from deep_research.core.config import AppSettings, load_settings
from deep_research.core.llm import ChatModelProtocol, LLMFactory, invoke_structured
from deep_research.core.schemas import (
    FileMeta,
    RAGEvidenceCheckOutput,
    RAGQueryRewriteOutput,
    RAGSubQuery,
)
from deep_research.eval.cache import (
    CachedEmbeddingProvider,
    CachedRerankerProvider,
    HashingEmbeddingProvider,
    LexicalOverlapReranker,
    _SQLiteCacheStore,
)
from deep_research.eval.matcher import EvidenceMatcher
from deep_research.eval.metrics import (
    DEFAULT_KS,
    AggregateMetrics,
    BadCaseDiff,
    QueryEvalResult,
    aggregate_by_field,
    aggregate_results,
    compute_bad_case_diff,
    compute_query_metrics,
)
from deep_research.eval.schemas import EvalSample
from deep_research.graph.subgraphs.rag_researcher import (
    build_full_catalog_context,
    execute_section_reads,
    looks_like_comparison_query,
    merge_and_rerank_pool,
    resolve_anchor_file_ids,
)
from deep_research.prompts.researchers import (
    RAG_EVIDENCE_EVAL_SYSTEM_PROMPT,
    RAG_EVIDENCE_EVAL_USER_TEMPLATE,
    RAG_QUERY_REWRITE_SYSTEM_PROMPT,
    RAG_QUERY_REWRITE_USER_TEMPLATE,
)
from deep_research.services.chunker import StructureAwareChunker
from deep_research.services.doc_parser import DEFAULT_SKIP_PAGE_ROLES, DocumentParser
from deep_research.services.interfaces import RetrievedChunk
from deep_research.services.rag import (
    DashScopeEmbeddingProvider,
    DashScopeReranker,
    EmbeddingProvider,
    HybridRAGService,
    RerankerProvider,
)

logger = logging.getLogger(__name__)

SuiteName = Literal["chunking", "retrieval", "agentic", "all"]
ScopeMode = Literal["global", "scoped"]


@dataclass(frozen=True)
class AblationVariant:
    """Complete configuration of one controlled ablation experiment variant."""

    name: str
    layer: Literal["chunking", "retrieval", "agentic"]
    description: str
    # Parsing & chunking switches (determine index identity)
    enable_advanced_pdf: bool = True
    enable_parent_child: bool = True
    enable_contextual_prefix: bool = True
    parent_chunk_size: int = 1100
    child_chunk_size: int = 320
    child_chunk_overlap: int = 60
    max_table_chunk_size: int = 1200
    skip_page_roles: tuple[str, ...] = DEFAULT_SKIP_PAGE_ROLES
    # Retrieval switches (can be toggled on the same built index!)
    enable_bm25: bool = True
    enable_vector: bool = True
    enable_rerank: bool = True
    bm25_top_k: int = 20
    vector_top_k: int = 20
    rrf_top_k: int = 20
    # Agentic retrieval switches (Layer B)
    enable_query_rewrite: bool = False
    max_sub_queries: int = 3
    max_retrieval_hops: int = 1

    def index_signature(self) -> tuple[Any, ...]:
        """Two variants with the same signature share the exact same vector + BM25 index."""
        return (
            self.enable_advanced_pdf,
            self.enable_parent_child,
            self.enable_contextual_prefix,
            self.parent_chunk_size,
            self.child_chunk_size,
            self.child_chunk_overlap,
            self.max_table_chunk_size,
            self.skip_page_roles,
        )


@dataclass
class VariantRunOutput:
    """Full evaluation results for a single AblationVariant."""

    variant: AblationVariant
    overall: AggregateMetrics
    by_category: dict[str, AggregateMetrics]
    by_domain: dict[str, AggregateMetrics]
    by_language: dict[str, AggregateMetrics]
    per_query: list[QueryEvalResult]
    index_stats: dict[str, Any] = field(default_factory=dict)
    api_delta: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "variant": asdict(self.variant),
            "overall": self.overall.to_dict(),
            "by_category": {k: v.to_dict() for k, v in self.by_category.items()},
            "by_domain": {k: v.to_dict() for k, v in self.by_domain.items()},
            "by_language": {k: v.to_dict() for k, v in self.by_language.items()},
            "index_stats": self.index_stats,
            "api_delta": self.api_delta,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


@dataclass
class AblationSuiteReport:
    """Complete output of an ablation suite run."""

    run_id: str
    suite: str
    scope: ScopeMode
    offline: bool
    dataset_path: str
    total_samples: int
    total_docs_indexed: int
    ks: tuple[int, ...]
    baseline_name: str
    variants: list[VariantRunOutput]
    bad_case_diffs: dict[str, BadCaseDiff]
    total_elapsed_seconds: float


# ---------------------------------------------------------------------------
# Preset Controlled Ablation Suites
# ---------------------------------------------------------------------------


def build_suite_variants(suite: SuiteName) -> tuple[list[AblationVariant], str]:
    """Return `(variants, baseline_name)` for a requested ablation suite."""
    v0_legacy = AblationVariant(
        name="V0_legacy_flat",
        layer="chunking",
        description="旧版基线：关闭结构化PDF解析 + 500字平铺切块 + 无上下文前缀",
        enable_advanced_pdf=False,
        enable_parent_child=False,
        enable_contextual_prefix=False,
        parent_chunk_size=500,
        child_chunk_size=500,
        child_chunk_overlap=80,
        skip_page_roles=(),
    )
    v1_struct = AblationVariant(
        name="V1_struct_chunk",
        layer="chunking",
        description="+ 结构化PDF解析 + 章节硬切 + 表格/图表保护（仍500字单层、无前缀）",
        enable_advanced_pdf=True,
        enable_parent_child=False,
        enable_contextual_prefix=False,
        parent_chunk_size=500,
        child_chunk_size=500,
        child_chunk_overlap=80,
    )
    v2_parent = AblationVariant(
        name="V2_parent_child",
        layer="chunking",
        description="+ 父子块 Small-to-Big（320子块召回 → 1100父块阅读 + 共振加分）",
        enable_advanced_pdf=True,
        enable_parent_child=True,
        enable_contextual_prefix=False,
    )
    v3_ctx = AblationVariant(
        name="V3_contextual_prefix",
        layer="chunking",
        description="+ 零成本 [文档|章节|页码] 上下文前缀注入（完整分块策略）",
        enable_advanced_pdf=True,
        enable_parent_child=True,
        enable_contextual_prefix=True,
    )

    r0_bm25 = AblationVariant(
        name="R0_bm25_only",
        layer="retrieval",
        description="仅 jieba BM25 稀疏检索（关闭向量、关闭精排）",
        enable_bm25=True,
        enable_vector=False,
        enable_rerank=False,
    )
    r1_vec = AblationVariant(
        name="R1_vector_only",
        layer="retrieval",
        description="仅 Qdrant 稠密向量检索（关闭BM25、关闭精排）",
        enable_bm25=False,
        enable_vector=True,
        enable_rerank=False,
    )
    r2_hybrid = AblationVariant(
        name="R2_hybrid_rrf",
        layer="retrieval",
        description="BM25 + 向量双路 RRF 融合（关闭精排）",
        enable_bm25=True,
        enable_vector=True,
        enable_rerank=False,
    )
    r3_rerank = AblationVariant(
        name="R3_hybrid_rerank",
        layer="retrieval",
        description="双路 RRF + Cross-Encoder 精排（完整单跳检索）",
        enable_bm25=True,
        enable_vector=True,
        enable_rerank=True,
    )

    a0_single = AblationVariant(
        name="A0_single_query",
        layer="agentic",
        description="原问题直查（关闭 Query 改写与多跳，等价 R3）",
        enable_query_rewrite=False,
        max_retrieval_hops=1,
    )
    a1_rewrite = AblationVariant(
        name="A1_rewrite_routing",
        layer="agentic",
        description="+ Query 改写扩展 + 多文件软章节路由与软降级补齐（单轮）",
        enable_query_rewrite=True,
        max_sub_queries=3,
        max_retrieval_hops=1,
    )
    a2_multihop = AblationVariant(
        name="A2_multi_hop",
        layer="agentic",
        description="+ 证据自检与第二轮迭代多跳追查（完整 Agentic RAG）",
        enable_query_rewrite=True,
        max_sub_queries=3,
        max_retrieval_hops=2,
    )

    if suite == "chunking":
        return [v0_legacy, v1_struct, v2_parent, v3_ctx], v0_legacy.name
    if suite == "retrieval":
        return [r0_bm25, r1_vec, r2_hybrid, r3_rerank], r0_bm25.name
    if suite == "agentic":
        return [a0_single, a1_rewrite, a2_multihop], a0_single.name
    # Full suite: deduplicate V3 == R3 == A0 into R3_hybrid_rerank to avoid redundant runs
    return [
        v0_legacy,
        v1_struct,
        v2_parent,
        r0_bm25,
        r1_vec,
        r2_hybrid,
        r3_rerank,
        a1_rewrite,
        a2_multihop,
    ], v0_legacy.name


# ---------------------------------------------------------------------------
# Dataset & Corpus Loading Helpers
# ---------------------------------------------------------------------------


def load_eval_samples(dataset_path: str | Path) -> list[EvalSample]:
    p = Path(dataset_path)
    samples: list[EvalSample] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        samples.append(EvalSample.model_validate_json(line))
    return samples


def load_corpus_file_metas(manifest_path: str | Path) -> list[FileMeta]:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    metas: list[FileMeta] = []
    for rec in data.get("documents", []):
        metas.append(
            FileMeta(
                file_id=str(rec["doc_id"]),
                filename=str(rec["filename"]),
                file_type=rec["file_type"],
                file_path=str(rec["relative_path"]),
            )
        )
    return metas


# ---------------------------------------------------------------------------
# Layer B Agentic Retrieval Executor (Matches Production rag_researcher Logic)
# ---------------------------------------------------------------------------


def _format_evidence_for_eval(chunks: list[tuple[RetrievedChunk, str]]) -> str:
    blocks: list[str] = []
    for ch, src_q in chunks:
        loc = f"{ch.filename} p.{ch.page}" if ch.page is not None else ch.filename
        sec = f" | 章节={ch.section_path}" if ch.section_path else ""
        blocks.append(
            f"[chunk_id={ch.chunk_id} | file_id={ch.file_id} | 来源={loc}{sec} "
            f"| 召回词={src_q} | score={ch.score:.2f}]\n{ch.content}"
        )
    return "\n\n".join(blocks)


def _heuristic_expand_queries(query: str, max_sub_queries: int) -> list[RAGSubQuery]:
    """Lightweight deterministic query splitter for offline Layer B smoke tests (no LLM)."""
    queries = [query.strip()]
    # Split compound questions on common conjunctions/clauses to simulate multi-query expansion
    for sep in (" and ", "，", "；", "？"):
        if sep in query and len(queries) < max_sub_queries:
            parts = [p.strip(" ?？。.;；") for p in query.split(sep) if len(p.strip()) >= 12]
            for part in parts:
                if part not in queries:
                    queries.append(part)
                if len(queries) >= max_sub_queries:
                    break
    return [RAGSubQuery(query=q, target_file_ids=[], section_filter=None) for q in queries[:max_sub_queries]]


def _run_agentic_retrieval(
    rag: HybridRAGService,
    sample: EvalSample,
    variant: AblationVariant,
    *,
    allowed_file_ids: list[str] | None,
    max_k: int,
    fast_llm: ChatModelProtocol | None,
    llm_call_counter: list[int],
    rewrite_cache: dict[tuple[str, tuple[str, ...]], list[RAGSubQuery]] | None = None,
) -> tuple[list[RetrievedChunk], int, int]:
    """Execute rewrite_queries -> retrieve -> (optional) evaluate_evidence -> hop-2 retrieve.

    Returns `(ranked_chunks, hops_used, queries_issued)`.
    """
    # 0. 基于全部授权文档构建完整文档名录与均衡章节目录（不做前置 3 文档截断）
    document_catalog_text, catalog_text = build_full_catalog_context(
        rag=rag,
        allowed_file_ids=allowed_file_ids,
        max_section_lines=240,
    )

    # 1. Query Rewrite / Multi-Query Expansion + Soft Section Routing
    # 统一在全部授权文件范围内执行检索（allowed_file_ids 为 None 时查全库），不按子查询裁剪文件子集
    full_target_files = list(allowed_file_ids) if allowed_file_ids else []
    is_comp = looks_like_comparison_query(sample.query)
    eff_max_sub = max(variant.max_sub_queries, 3) if is_comp else variant.max_sub_queries
    cache_key = (sample.sample_id, tuple(full_target_files))
    sub_queries: list[RAGSubQuery] = []
    if rewrite_cache is not None and cache_key in rewrite_cache:
        sub_queries = list(rewrite_cache[cache_key])
    elif fast_llm is not None:
        messages = [
            ("system", RAG_QUERY_REWRITE_SYSTEM_PROMPT),
            (
                "user",
                RAG_QUERY_REWRITE_USER_TEMPLATE.format(
                    task_id=sample.sample_id,
                    query=sample.query,
                    section_title=sample.domain,
                    target_file_ids=full_target_files or "全部已上传文档",
                    document_catalog=document_catalog_text,
                    section_catalog=catalog_text,
                ),
            ),
        ]
        try:
            llm_call_counter[0] += 1
            rewritten = invoke_structured(fast_llm, RAGQueryRewriteOutput, messages)
            for sq in rewritten.sub_queries:
                clean_q = sq.query.strip()
                if not clean_q:
                    continue
                sec_filter = sq.section_filter.strip() if sq.section_filter else None
                # 每条改写子查询一律覆盖全部授权文件，不做单查询文件裁剪
                sub_queries.append(
                    RAGSubQuery(
                        query=clean_q,
                        target_file_ids=list(full_target_files),
                        section_filter=sec_filter or None,
                    )
                )
            sub_queries = sub_queries[:eff_max_sub]
            # 保留 1 条不带章节过滤的原始问题锚点查询（同样覆盖全部授权文件）
            orig_q = sample.query.strip()
            anchor_files = resolve_anchor_file_ids(sub_queries, allowed_file_ids)
            if orig_q and not any(
                sq.query.strip().lower() == orig_q.lower() and not sq.section_filter
                for sq in sub_queries
            ):
                anchor = RAGSubQuery(
                    query=orig_q,
                    target_file_ids=anchor_files,
                    section_filter=None,
                )
                # 多主体/多年份对比题保留全部 3 条拆分子查询 + 追加原问题锚点（最多 4 条），绝不丢弃第 3 个对比主体
                if is_comp:
                    sub_queries.append(anchor)
                elif len(sub_queries) >= eff_max_sub >= 2:
                    sub_queries = [*sub_queries[: eff_max_sub - 1], anchor]
                else:
                    sub_queries.append(anchor)
            if rewrite_cache is not None and sub_queries:
                rewrite_cache[cache_key] = list(sub_queries)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Agentic rewrite failed on %s: %s", sample.sample_id, exc)
    else:
        sub_queries = _heuristic_expand_queries(sample.query, eff_max_sub)

    if not sub_queries:
        sub_queries = [
            RAGSubQuery(
                query=sample.query,
                target_file_ids=list(full_target_files),
                section_filter=None,
            )
        ]

    # 2. Hop 1 Concurrent Multi-Query Retrieval (with soft section backfill enabled!)
    query_hits: list[tuple[str, list[RetrievedChunk]]] = []
    direct_read_hits: list[tuple[str, list[RetrievedChunk]]] = []
    executed_queries: list[str] = [sq.query for sq in sub_queries]
    hops_used = 1

    def _run_sub_query(sq: RAGSubQuery, use_section: bool = True) -> tuple[str, list[RetrievedChunk]]:
        # 所有子查询统一检索全部授权文件（allowed_file_ids，全库模式为 None）
        hits = rag.retrieve(
            query=sq.query,
            file_ids=list(allowed_file_ids) if allowed_file_ids else None,
            top_k=max_k,
            section_filter=sq.section_filter if use_section else None,
            allow_section_backfill=True,
        )
        return sq.query, hits

    if len(sub_queries) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(sub_queries))) as pool:
            hop1_results = list(pool.map(lambda sq: _run_sub_query(sq, True), sub_queries))
    else:
        hop1_results = [_run_sub_query(sq, True) for sq in sub_queries]

    for q_str, hits in hop1_results:
        if hits:
            query_hits.append((q_str, hits))

    fused_pairs, used_final_rerank = merge_and_rerank_pool(
        rag,
        sample.query,
        query_hits,
        direct_read_hits,
        top_k=max_k,
        rrf_k=rag.rrf_k,
    )

    # 3. Optional Hop 2 Evidence Reflection, Follow-up Queries & Directed Section/Page Reads
    top1_score = max((ch.score for ch, _ in fused_pairs), default=0.0)
    should_early_exit = (
        used_final_rerank
        and len(fused_pairs) >= 2
        and top1_score >= 0.86
        and not is_comp
    )
    if variant.max_retrieval_hops >= 2 and fused_pairs and not should_early_exit:
        followups: list[RAGSubQuery] = []
        section_reads = []
        executed_lower = {q.strip().lower() for q in executed_queries}

        if fast_llm is not None:
            context_txt = _format_evidence_for_eval(fused_pairs[:7])
            eval_msgs = [
                ("system", RAG_EVIDENCE_EVAL_SYSTEM_PROMPT),
                (
                    "user",
                    RAG_EVIDENCE_EVAL_USER_TEMPLATE.format(
                        task_id=sample.sample_id,
                        query=sample.query,
                        executed_queries=executed_queries,
                        document_catalog=document_catalog_text,
                        section_catalog=catalog_text,
                        rag_context=context_txt,
                    ),
                ),
            ]
            try:
                llm_call_counter[0] += 1
                check = invoke_structured(fast_llm, RAGEvidenceCheckOutput, eval_msgs)
                if not check.is_sufficient:
                    for fq in check.followup_queries[:2]:
                        clean_q = fq.query.strip()
                        if not clean_q or clean_q.lower() in executed_lower:
                            continue
                        # 第 2 轮追查同样一律覆盖全部授权文件，不做单查询文件裁剪
                        followups.append(
                            RAGSubQuery(
                                query=clean_q,
                                target_file_ids=list(full_target_files),
                                section_filter=None,  # Hop-2 opens full-doc search
                            )
                        )
                    section_reads = list(check.section_reads[:2])
            except Exception as exc:  # noqa: BLE001
                logger.warning("Agentic evidence check failed on %s: %s", sample.sample_id, exc)
        else:
            # Offline heuristic hop-2: issue full original query if only split sub-queries ran
            if sample.query.strip().lower() not in executed_lower:
                followups = [RAGSubQuery(query=sample.query.strip(), target_file_ids=allowed_file_ids or [])]

        if followups or section_reads:
            hops_used = 2
            if followups:
                executed_queries.extend(fq.query for fq in followups)
                if len(followups) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(followups))) as pool:
                        hop2_results = list(pool.map(lambda fq: _run_sub_query(fq, False), followups))
                else:
                    hop2_results = [_run_sub_query(fq, False) for fq in followups]
                for q_str, hits in hop2_results:
                    if hits:
                        query_hits.append((q_str, hits))
            if section_reads:
                new_reads = execute_section_reads(
                    rag,
                    section_reads,
                    allowed_file_ids=allowed_file_ids,
                    max_chunks_per_req=5,
                )
                for label, hits in new_reads:
                    executed_queries.append(label)
                    direct_read_hits.append((label, hits))
            fused_pairs, _ = merge_and_rerank_pool(
                rag,
                sample.query,
                query_hits,
                direct_read_hits,
                top_k=max_k,
                rrf_k=rag.rrf_k,
                preserved_pairs=fused_pairs,
            )

    return [ch for ch, _ in fused_pairs], hops_used, len(executed_queries)


# ---------------------------------------------------------------------------
# Main Ablation Runner
# ---------------------------------------------------------------------------


class AblationRunner:
    """Orchestrates isolated, cached, controlled RAG ablation experiments."""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        offline: bool = False,
        parsed_cache_dir: str | Path = "data/eval/parsed_cache",
        api_cache_path: str | Path = "data/eval/api_cache.sqlite",
        ks: tuple[int, ...] = DEFAULT_KS,
        matcher: EvidenceMatcher | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        fast_llm: ChatModelProtocol | None = None,
        enable_section_guides: bool = False,
    ) -> None:
        self.settings = settings or load_settings()
        self.offline = offline
        self.enable_section_guides = enable_section_guides
        self.parsed_cache_dir = Path(parsed_cache_dir)
        self.api_cache_path = Path(api_cache_path)
        self.ks = ks
        self.matcher = matcher or EvidenceMatcher()
        self._store: _SQLiteCacheStore | None = None
        self._cached_embedding: CachedEmbeddingProvider | None = None
        self._cached_reranker: CachedRerankerProvider | None = None
        self._fast_llm: ChatModelProtocol | None = fast_llm

        if embedding_provider is not None:
            self._embedding: EmbeddingProvider | None = embedding_provider
            self._reranker: RerankerProvider | None = reranker
        elif offline:
            self._embedding = HashingEmbeddingProvider(dim=256)
            self._reranker = reranker or LexicalOverlapReranker()
        else:
            api_key = self.settings.env.dashscope_api_key.strip()
            has_key = bool(api_key) and api_key != "your_dashscope_api_key_here"
            if not has_key:
                raise ValueError(
                    "未检测到有效 DASHSCOPE_API_KEY。请先在 .env 配置阿里云百炼 Key，或使用 `--offline` 离线模式跑冒烟对比。"
                )
            self._store = _SQLiteCacheStore(self.api_cache_path)
            raw_emb = DashScopeEmbeddingProvider(
                api_key=api_key,
                base_url=self.settings.env.dashscope_embedding_base_url,
                model=self.settings.env.dashscope_embedding_model,
                timeout_seconds=self.settings.rag.timeout_seconds,
            )
            raw_rerank = DashScopeReranker(
                api_key=api_key,
                model=self.settings.env.dashscope_rerank_model,
                timeout_seconds=self.settings.rag.timeout_seconds,
            )
            self._cached_embedding = CachedEmbeddingProvider(
                inner=raw_emb,
                model_tag=self.settings.env.dashscope_embedding_model,
                store=self._store,
                max_workers=3,
            )
            self._cached_reranker = CachedRerankerProvider(
                inner=raw_rerank,
                model_tag=self.settings.env.dashscope_rerank_model,
                store=self._store,
            )
            self._embedding = self._cached_embedding
            self._reranker = self._cached_reranker

    def _get_fast_llm(self) -> ChatModelProtocol | None:
        if self._fast_llm is not None:
            return self._fast_llm
        if self.offline:
            return None
        self._fast_llm = LLMFactory(self.settings)._build_client(
            self.settings.env.fast_model, temperature=0.0
        )
        return self._fast_llm

    def _snapshot_api(self) -> dict[str, dict[str, int]]:
        return {
            "embedding": self._cached_embedding.snapshot_stats()
            if self._cached_embedding is not None
            else {"hits": 0, "misses": 0, "api_calls": 0},
            "rerank": self._cached_reranker.snapshot_stats()
            if self._cached_reranker is not None
            else {"hits": 0, "misses": 0, "api_calls": 0},
        }

    def _build_index_for_variant(
        self,
        variant: AblationVariant,
        corpus_files: list[FileMeta],
    ) -> tuple[HybridRAGService, dict[str, Any]]:
        """Build an isolated in-memory HybridRAGService index for a chunking/parsing signature."""
        t0 = time.perf_counter()
        parser = DocumentParser(
            enable_advanced_pdf=variant.enable_advanced_pdf,
            enable_vision=False,
            skip_page_roles=variant.skip_page_roles,
            cache_dir=self.parsed_cache_dir,
        )
        chunker = StructureAwareChunker(
            parent_chunk_size=variant.parent_chunk_size,
            child_chunk_size=variant.child_chunk_size,
            child_chunk_overlap=variant.child_chunk_overlap,
            max_table_chunk_size=variant.max_table_chunk_size,
            enable_parent_child=variant.enable_parent_child,
            enable_contextual_prefix=variant.enable_contextual_prefix,
        )
        use_guides = self.enable_section_guides and variant.enable_parent_child and not self.offline
        guide_llm = self._get_fast_llm() if use_guides else None
        rag = HybridRAGService(
            qdrant_client=QdrantClient(":memory:"),
            collection_name=f"eval_{variant.name}",
            embedding_provider=self._embedding,
            reranker=self._reranker,
            parent_chunk_size=variant.parent_chunk_size,
            child_chunk_size=variant.child_chunk_size,
            child_chunk_overlap=variant.child_chunk_overlap,
            max_table_chunk_size=variant.max_table_chunk_size,
            enable_parent_child=variant.enable_parent_child,
            enable_contextual_prefix=variant.enable_contextual_prefix,
            bm25_top_k=variant.bm25_top_k,
            vector_top_k=variant.vector_top_k,
            rrf_k=self.settings.rag.rrf_k,
            rrf_top_k=variant.rrf_top_k,
            final_top_k=max(self.ks),
            section_min_rerank_score=self.settings.rag.section_min_rerank_score,
            enable_bm25=variant.enable_bm25,
            enable_vector=variant.enable_vector,
            enable_rerank=variant.enable_rerank,
            doc_parser=parser,
            chunker=chunker,
            enable_section_guides=use_guides,
            section_guide_min_pages=self.settings.rag.section_guide_min_pages,
            section_guide_llm=guide_llm,
            section_guide_cache_dir=self.parsed_cache_dir,
        )
        indexed_chunks = rag.index_files(corpus_files)
        unique_parents = len({c.parent_id or c.chunk_id for c in rag._chunks_by_id.values()})
        vector_points = 0
        try:
            if rag._collection_exists():
                vector_points = int(
                    rag._client.count(collection_name=rag.collection_name, exact=True).count
                )
        except Exception:  # noqa: BLE001
            vector_points = 0
        if self._embedding is not None and indexed_chunks > 0 and vector_points == 0:
            logger.error(
                "索引 %s 向量入库数为 0（共 %d 个文本块），向量检索结果将失效，请检查 Embedding API 状态或余额！",
                variant.name,
                indexed_chunks,
            )
        elapsed = time.perf_counter() - t0
        stats = {
            "docs_indexed": len(corpus_files),
            "child_chunks": indexed_chunks,
            "parent_chunks": unique_parents,
            "vector_points": vector_points,
            "index_seconds": round(elapsed, 2),
        }
        return rag, stats

    def run_suite(
        self,
        *,
        samples: list[EvalSample],
        corpus_files: list[FileMeta],
        suite: SuiteName = "retrieval",
        scope: ScopeMode = "global",
        dataset_path: str = "",
        custom_variants: list[AblationVariant] | None = None,
        progress_callback: Any | None = None,
    ) -> AblationSuiteReport:
        """Execute all variants in the selected ablation suite and return structured report."""
        suite_t0 = time.perf_counter()
        if custom_variants is not None:
            variants = custom_variants
            baseline_name = variants[0].name
        else:
            variants, baseline_name = build_suite_variants(suite)

        max_k = max(self.ks)
        built_indices: dict[tuple[Any, ...], tuple[HybridRAGService, dict[str, Any]]] = {}
        shared_rewrite_cache: dict[tuple[str, tuple[str, ...]], list[RAGSubQuery]] = {}
        variant_outputs: list[VariantRunOutput] = []

        try:
            for v_idx, variant in enumerate(variants, start=1):
                sig = variant.index_signature()
                api_before = self._snapshot_api()
                llm_calls = [0]

                if sig not in built_indices:
                    if progress_callback:
                        progress_callback(
                            f"[{v_idx}/{len(variants)}] Building index for {variant.name} "
                            f"({len(corpus_files)} docs)..."
                        )
                    built_indices[sig] = self._build_index_for_variant(variant, corpus_files)

                rag, idx_stats = built_indices[sig]
                # Apply query-time retrieval switches cleanly on the shared index
                rag.enable_bm25 = variant.enable_bm25
                rag.enable_vector = variant.enable_vector
                rag.enable_rerank = variant.enable_rerank
                rag.bm25_top_k = variant.bm25_top_k
                rag.vector_top_k = variant.vector_top_k
                rag.rrf_top_k = variant.rrf_top_k

                if progress_callback:
                    progress_callback(
                        f"[{v_idx}/{len(variants)}] Evaluating {variant.name} on {len(samples)} queries "
                        f"(scope={scope})..."
                    )

                v_t0 = time.perf_counter()
                per_query_results: list[QueryEvalResult] = []
                fast_llm = self._get_fast_llm() if variant.enable_query_rewrite else None

                for sample in samples:
                    allowed_files = (
                        list(sample.target_file_ids)
                        if (scope == "scoped" and sample.target_file_ids)
                        else None
                    )
                    q_t0 = time.perf_counter()
                    error_msg = ""
                    hops_used = 1
                    queries_issued = 1
                    retrieved: list[RetrievedChunk] = []

                    try:
                        if variant.enable_query_rewrite:
                            retrieved, hops_used, queries_issued = _run_agentic_retrieval(
                                rag=rag,
                                sample=sample,
                                variant=variant,
                                allowed_file_ids=allowed_files,
                                max_k=max_k,
                                fast_llm=fast_llm,
                                llm_call_counter=llm_calls,
                                rewrite_cache=shared_rewrite_cache,
                            )
                        else:
                            retrieved = rag.retrieve(
                                query=sample.query,
                                file_ids=allowed_files,
                                top_k=max_k,
                            )
                    except Exception as exc:  # noqa: BLE001
                        error_msg = f"{type(exc).__name__}: {exc}"
                        logger.warning("Eval query %s failed under %s: %s", sample.sample_id, variant.name, exc)

                    latency_ms = (time.perf_counter() - q_t0) * 1000.0
                    attribution = self.matcher.attribute_hits(retrieved, sample.gold_evidences)
                    q_res = compute_query_metrics(
                        sample=sample,
                        attribution=attribution,
                        ks=self.ks,
                        latency_ms=latency_ms,
                        hops_used=hops_used,
                        queries_issued=queries_issued,
                        error=error_msg,
                    )
                    per_query_results.append(q_res)

                v_elapsed = time.perf_counter() - v_t0
                api_after = self._snapshot_api()
                api_delta = {
                    "embedding_hits": api_after["embedding"]["hits"] - api_before["embedding"]["hits"],
                    "embedding_misses": api_after["embedding"]["misses"] - api_before["embedding"]["misses"],
                    "embedding_api_calls": api_after["embedding"]["api_calls"] - api_before["embedding"]["api_calls"],
                    "rerank_hits": api_after["rerank"]["hits"] - api_before["rerank"]["hits"],
                    "rerank_misses": api_after["rerank"]["misses"] - api_before["rerank"]["misses"],
                    "rerank_api_calls": api_after["rerank"]["api_calls"] - api_before["rerank"]["api_calls"],
                    "llm_calls": llm_calls[0],
                }

                overall = aggregate_results(per_query_results, ks=self.ks)
                v_out = VariantRunOutput(
                    variant=variant,
                    overall=overall,
                    by_category=aggregate_by_field(per_query_results, "category", ks=self.ks),
                    by_domain=aggregate_by_field(per_query_results, "domain", ks=self.ks),
                    by_language=aggregate_by_field(per_query_results, "language", ks=self.ks),
                    per_query=per_query_results,
                    index_stats=idx_stats,
                    api_delta=api_delta,
                    elapsed_seconds=v_elapsed,
                )
                variant_outputs.append(v_out)

                if progress_callback:
                    progress_callback(
                        f"    -> {variant.name:<22} | Hit@5={overall.hit_at_k.get(5, 0):.3f} "
                        f"Rec@5={overall.recall_at_k.get(5, 0):.3f} "
                        f"MRR@5={overall.mrr_at_k.get(5, 0):.3f} "
                        f"NDCG@5={overall.ndcg_at_k.get(5, 0):.3f} | "
                        f"Chars@5={overall.avg_context_chars_at_k.get(5, 0):.0f} | "
                        f"p50={overall.latency_p50_ms:.1f}ms ({v_elapsed:.1f}s)"
                    )
        finally:
            for rag_inst, _ in built_indices.values():
                rag_inst.close()

        # Compute bad-case diffs vs baseline for every non-baseline variant
        base_out = next((v for v in variant_outputs if v.variant.name == baseline_name), variant_outputs[0])
        diffs: dict[str, BadCaseDiff] = {}
        diff_k = 5 if 5 in self.ks else self.ks[-1]
        for v_out in variant_outputs:
            if v_out.variant.name == base_out.variant.name:
                continue
            diffs[v_out.variant.name] = compute_bad_case_diff(
                baseline_name=base_out.variant.name,
                baseline_results=base_out.per_query,
                variant_name=v_out.variant.name,
                variant_results=v_out.per_query,
                k=diff_k,
            )

        run_id = f"eval_{suite}_{scope}_{time.strftime('%Y%m%d_%H%M%S')}"
        return AblationSuiteReport(
            run_id=run_id,
            suite=suite,
            scope=scope,
            offline=self.offline,
            dataset_path=str(dataset_path),
            total_samples=len(samples),
            total_docs_indexed=len(corpus_files),
            ks=self.ks,
            baseline_name=base_out.variant.name,
            variants=variant_outputs,
            bad_case_diffs=diffs,
            total_elapsed_seconds=round(time.perf_counter() - suite_t0, 2),
        )

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
