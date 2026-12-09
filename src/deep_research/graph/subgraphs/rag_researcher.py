"""RAG 私有知识库专家子图：改写扩展 -> 多查询召回(含章节软降级) -> 证据反思多跳 -> 强溯源提炼。

工作流拓扑：
    START -> rewrite_queries -> retrieve -> evaluate_evidence
                                   ▲               │
                                   └── (证据不足且未达上限：生成追查 Query 补查)
                                                   │ (证据充分或已达最大轮数)
                                                   ▼
                                                distill -> END
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langgraph.graph import END, START, StateGraph

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import (
    EvidenceNote,
    GroundedClaim,
    RAGClaimVerificationOutput,
    RAGDistillOutput,
    RAGEvidenceCheckOutput,
    RAGQueryRewriteOutput,
    RAGSectionReadRequest,
    RAGSubQuery,
)
from deep_research.graph.state import RAGResearcherState, SpecialistOutputState
from deep_research.prompts.researchers import (
    RAG_CLAIM_VERIFY_SYSTEM_PROMPT,
    RAG_CLAIM_VERIFY_USER_TEMPLATE,
    RAG_EVIDENCE_EVAL_SYSTEM_PROMPT,
    RAG_EVIDENCE_EVAL_USER_TEMPLATE,
    RAG_QUERY_REWRITE_SYSTEM_PROMPT,
    RAG_QUERY_REWRITE_USER_TEMPLATE,
    RAG_RESEARCHER_SYSTEM_PROMPT,
    RAG_RESEARCHER_USER_TEMPLATE,
)
from deep_research.services.evidence_validation import claim_numbers_supported, find_source_quote
from deep_research.services.interfaces import (
    DocumentSummary,
    RAGService,
    RetrievedChunk,
    SectionInfo,
    ServiceContainer,
)
from deep_research.services.rag import fuse_multi_query_results

logger = logging.getLogger(__name__)

_MULTI_PART_CUE_RE = re.compile(
    r"(?:对比|比较|异同|差异|区别|分别|以及|同时|结合|一方面|另一方面|"
    r"\bcompare\b|\bcomparing\b|\bcomparison\b|\bdiffer(?:ence|s)?\b|\bboth\b|\bversus\b|\bvs\.?\b)",
    re.IGNORECASE,
)

_COMPARISON_CUE_RE = re.compile(
    r"(?:对比|比较|异同|差异|区别|横向|纵向|分化|差距|变化趋势|变化轨迹|连续[两二三四五2-5]年|"
    r"各自|相比|一方面|另一方面|"
    r"\bcompare\b|\bcomparing\b|\bcomparison\b|\bdiffer(?:ence|s)?\b|\bboth\b|\bversus\b|\bvs\.?\b)",
    re.IGNORECASE,
)
_YEAR_TOKEN_RE = re.compile(r"\b20[12]\d\b")
_THREE_PLUS_CUE_RE = re.compile(
    r"(?:三家|三年|三个|三方|连续三年|202\d\s*[、,，与和至\-—]\s*202\d\s*[、,，与和至\-—]\s*202\d)"
)


def _estimate_comparison_file_slots(query: str) -> int:
    """估计对比类问题涉及的不同文档主体数（2 实体/年份保底 2 份文档，3+ 实体/年份保底 3 份文档）。"""
    q = query.strip()
    distinct_years = set(_YEAR_TOKEN_RE.findall(q))
    if len(distinct_years) >= 3 or _THREE_PLUS_CUE_RE.search(q):
        return 3
    if len(distinct_years) == 2:
        yrs = sorted(int(y) for y in distinct_years)
        if yrs[-1] - yrs[0] >= 2 and any(k in q for k in ("至", "连续", "轨迹", "趋势")):
            return 3
    return 2


def looks_like_comparison_query(query: str) -> bool:
    """识别跨公司/跨年份多文档对比或纵向趋势类问题（区别于单文档内多指标提问）。"""
    q = query.strip()
    if _COMPARISON_CUE_RE.search(q):
        return True
    distinct_years = set(_YEAR_TOKEN_RE.findall(q))
    return len(distinct_years) >= 2


def looks_like_multi_part_query(query: str) -> bool:
    """保守识别复合/多跳/对比类问句，避免高置信早停误伤需要第 2 轮补查的多证据题。"""
    q = query.strip()
    if looks_like_comparison_query(q):
        return True
    if q.count("?") + q.count("？") >= 2:
        return True
    if _MULTI_PART_CUE_RE.search(q):
        return True
    return " and " in q.lower() and len(q) >= 75


_HIGH_SIGNAL_SECTION_RE = re.compile(
    r"(?:\bitem\s+\d+[a-z]?\b|\bpart\s+[ivx]+\b|\bnote\s+\d+\b|"
    r"consolidated\s+statement|balance\s+sheet|cash\s+flow|legal\s+proceeding|"
    r"risk\s+factor|segment|geographic|income\s+tax|md&a|management.?s\s+discussion|"
    r"\bchapter\s+\d+\b|\bsection\s+\d+\b|\bappendix\b|"
    r"第[一二三四五六七八九十百0-9]+[章节编条]|附注|财务报表|诉讼|分部|"
    r"主要会计数据|财务指标|合并利润表|合并资产负债表|合并现金流量表|研发投入|经营情况讨论与分析|管理层讨论与分析)",
    re.IGNORECASE,
)


def format_document_catalog(docs: list[DocumentSummary]) -> str:
    """将全部授权文档的轻量名录格式化为紧凑文本，供查询改写与多跳反思完整感知所有文件。"""
    if not docs:
        return "（当前知识库无已索引文档）"
    lines: list[str] = []
    for d in docs:
        # 展示每份文档的 ID、文件名、页数、首页标题与前 5 个代表章节，确保模型能看全所有文件
        sec_preview = " / ".join(d.top_sections[:5]) if d.top_sections else "无显式章节"
        lines.append(
            f"- [file_id={d.file_id}] {d.filename} ({d.page_count}p) "
            f"| 首页标题={d.title_hint} | 代表章节={sec_preview}"
        )
    return "\n".join(lines)


def _select_compact_sections(sections: list[SectionInfo], max_lines: int = 240) -> list[SectionInfo]:
    """智能压缩超长章节列表：按全部文件均衡分配配额，并优先保留高信号顶层/权威披露章节。"""
    if len(sections) <= max_lines:
        return sections

    by_file: dict[str, list[tuple[int, SectionInfo]]] = {}
    for idx, sec in enumerate(sections):
        by_file.setdefault(sec.file_id, []).append((idx, sec))

    num_files = len(by_file)
    # 按文件数均分配额（至少 1 行/文件），避免文件较多时尾部文件被直接截断
    per_file = max(1, max_lines // max(1, num_files))
    picked_indices: set[int] = set()

    for items in by_file.values():
        if len(items) <= per_file:
            picked_indices.update(idx for idx, _ in items)
            continue
        # 三级优先级：Tier 1 权威披露/结构高信号章节 > Tier 2 顶层标题 > Tier 3 其余子章节
        tier1 = [(idx, s) for idx, s in items if _HIGH_SIGNAL_SECTION_RE.search(s.section_path)]
        t1_ids = {idx for idx, _ in tier1}
        tier2 = [(idx, s) for idx, s in items if idx not in t1_ids and " > " not in s.section_path]
        t12_ids = t1_ids | {idx for idx, _ in tier2}
        tier3 = [(idx, s) for idx, s in items if idx not in t12_ids]

        chosen: list[tuple[int, SectionInfo]] = []
        for bucket in (tier1, tier2, tier3):
            remaining = per_file - len(chosen)
            if remaining <= 0:
                break
            if not bucket:
                continue
            if len(bucket) <= remaining:
                chosen.extend(bucket)
            else:
                step = max(1.0, len(bucket) / remaining)
                for k in range(remaining):
                    pos = min(len(bucket) - 1, int(k * step))
                    chosen.append(bucket[pos])
        picked_indices.update(idx for idx, _ in chosen)

    ordered = [sections[idx] for idx in sorted(picked_indices)]
    return ordered[:max_lines]


def _format_section_catalog(sections: list[SectionInfo], max_lines: int = 240) -> str:
    """将全部授权文件的章节目录格式化为带页码的紧凑文本，供 Query 改写与多跳精读决策。"""
    if not sections:
        return "（当前文档未检测到显式章节目录，请将 section_filter 设为 null 直接全库检索）"
    compact = _select_compact_sections(sections, max_lines=max_lines)
    lines: list[str] = []
    for s in compact:
        page_tag = f" | p.{s.page_start}" if s.page_start is not None else ""
        lines.append(
            f"- [file_id={s.file_id} | 文件={s.filename}{page_tag}] "
            f"{s.section_path} ({s.chunk_count} chunks)"
        )
    return "\n".join(lines)


def build_full_catalog_context(
    rag: RAGService,
    allowed_file_ids: list[str] | None,
    *,
    max_section_lines: int = 240,
) -> tuple[str, str]:
    """基于用户提供的全部文件构建完整目录上下文（不做前置文档数量截断，避免丢失任何文件信息）。

    返回 `(document_catalog_text, section_catalog_text)`：
    - `document_catalog_text`：全部授权文件的轻量名录（file_id、文件名、页数、首页标题与代表章节）；
    - `section_catalog_text`：全部授权文件的均衡章节目录（带页码），供查询改写与跳章精读参考。
    """
    # 1. 拉取全部授权文件的文档级名录（仅传递元数据摘要，不截取文档数量）
    docs: list[DocumentSummary] = []
    list_docs_fn = getattr(rag, "list_documents", None)
    if callable(list_docs_fn):
        try:
            docs = list_docs_fn(file_ids=allowed_file_ids)
        except Exception as exc:  # noqa: BLE001
            logger.debug("获取全量文档级名录失败，将以空名录继续: %s", exc)
            docs = []
    document_catalog_text = format_document_catalog(docs)

    # 2. 拉取全部授权文件的章节目录（不限制文件数，由 _format_section_catalog 按文件均衡压缩）
    sections: list[SectionInfo] = []
    try:
        sections = rag.list_sections(file_ids=allowed_file_ids)
    except Exception as exc:  # noqa: BLE001
        logger.debug("获取章节目录失败，将以无目录模式继续: %s", exc)
        sections = []
    section_catalog_text = _format_section_catalog(sections, max_lines=max_section_lines)
    return document_catalog_text, section_catalog_text


def resolve_anchor_file_ids(
    sub_queries: list[RAGSubQuery],
    allowed_file_ids: list[str] | None,
) -> list[str]:
    """为原始查询安全锚点决定目标文件范围：始终覆盖用户授权的全部文件，绝不缩小文档集合。"""
    _ = sub_queries  # 保留参数签名以兼容既有调用方；当前策略所有子查询均覆盖全部授权文件
    return list(allowed_file_ids) if allowed_file_ids else []


def execute_section_reads(
    rag: RAGService,
    section_reads: list[RAGSectionReadRequest],
    allowed_file_ids: list[str] | None,
    max_chunks_per_req: int = 8,
) -> list[tuple[str, list[RetrievedChunk]]]:
    """执行多跳反思阶段生成的定向跳章/按页精读请求（严格遵守 allowed_file_ids 授权边界）。"""
    read_sec_fn = getattr(rag, "read_section", None)
    read_pages_fn = getattr(rag, "read_pages", None)
    results: list[tuple[str, list[RetrievedChunk]]] = []
    for req in section_reads[:2]:
        fid = (req.file_id or "").strip()
        if not fid:
            continue
        if allowed_file_ids and fid not in allowed_file_ids:
            continue
        hits: list[RetrievedChunk] = []
        label = ""
        try:
            if req.start_page is not None and callable(read_pages_fn):
                end_p = req.end_page if req.end_page is not None else req.start_page
                hits = read_pages_fn(fid, req.start_page, end_p, max_chunks=max_chunks_per_req)
                label = f"[read_pages:{fid} p.{req.start_page}-{end_p}]"
            elif req.section_filter and callable(read_sec_fn):
                hits = read_sec_fn(fid, req.section_filter, max_chunks=max_chunks_per_req)
                label = f"[read_section:{fid} {req.section_filter}]"
        except Exception as exc:  # noqa: BLE001
            logger.debug("定向精读失败 (%s): %s", fid, exc)
            continue
        if hits:
            results.append((label, hits))
    return results


_UNSAFE_CALC_CODE_RE = re.compile(
    r"\b(?:import\s+(?:os|sys|subprocess|socket|requests|httpx|urllib|shutil|pathlib)|"
    r"from\s+(?:os|sys|subprocess|socket|requests|httpx|urllib|shutil|pathlib)\b|"
    r"__import__\s*\(|eval\s*\(|exec\s*\(|open\s*\()",
    re.IGNORECASE,
)


def _apply_page_diversity_cap(
    ranked: list[tuple[RetrievedChunk, str]],
    top_k: int,
    max_per_page: int = 2,
    *,
    ensure_file_diversity: bool = False,
    diverse_file_slots: int = 3,
) -> list[tuple[RetrievedChunk, str]]:
    """同页防霸榜 + 跨文档对比多样性保护：

    1. 当 `ensure_file_diversity=True`（多公司/多年份对比问题）且候选池包含 >=2 份高相关不同文档时，
       首轮先为得分 >= max(0.55, top1 * 0.78) 的前 `diverse_file_slots`（2 或 3）份不同文档各保底 1 个最高分块，
       防止单份年报独占 Top-5 槽位而把被对比的另 1~2 份年报挤到 Rank 6~8，同时避免低分无关文件插队；
    2. 其余槽位按原始精排得分顺位补齐，并对多页文档施加单页最多 `max_per_page` 块的防霸榜限制。
    """
    if not ranked:
        return []
    if max_per_page <= 0 and not ensure_file_diversity:
        return ranked[:top_k]

    pages_by_file: dict[str, set[int]] = {}
    for ch, _ in ranked:
        if ch.page is not None:
            pages_by_file.setdefault(ch.file_id, set()).add(ch.page)
    multi_page_files = {fid for fid, pages in pages_by_file.items() if len(pages) >= 2}

    selected: list[tuple[RetrievedChunk, str]] = []
    selected_ids: set[str] = set()
    page_counts: dict[tuple[str, int], int] = {}

    if ensure_file_diversity and top_k >= 3:
        distinct_files = list(dict.fromkeys(ch.file_id for ch, _ in ranked if ch.file_id))
        if len(distinct_files) >= 2:
            top1_score = max((ch.score for ch, _ in ranked), default=0.0)
            score_floor = max(0.55, top1_score * 0.78)
            max_diverse_files = min(max(2, diverse_file_slots), top_k, len(distinct_files))
            seen_files: set[str] = set()
            for pair in ranked:
                ch = pair[0]
                if not ch.file_id or ch.file_id in seen_files:
                    continue
                if ch.score < score_floor:
                    continue
                seen_files.add(ch.file_id)
                selected.append(pair)
                selected_ids.add(ch.chunk_id)
                if ch.file_id in multi_page_files and ch.page is not None:
                    key = (ch.file_id, ch.page)
                    page_counts[key] = page_counts.get(key, 0) + 1
                if len(seen_files) >= max_diverse_files:
                    break

    if len(selected) >= top_k:
        return selected[:top_k]

    deferred: list[tuple[RetrievedChunk, str]] = []
    for pair in ranked:
        ch = pair[0]
        if ch.chunk_id in selected_ids:
            continue
        if max_per_page > 0 and ch.file_id in multi_page_files and ch.page is not None:
            key = (ch.file_id, ch.page)
            if page_counts.get(key, 0) >= max_per_page:
                deferred.append(pair)
                continue
            page_counts[key] = page_counts.get(key, 0) + 1
        selected.append(pair)
        selected_ids.add(ch.chunk_id)
        if len(selected) >= top_k:
            return selected

    for pair in deferred:
        if pair[0].chunk_id in selected_ids:
            continue
        selected.append(pair)
        selected_ids.add(pair[0].chunk_id)
        if len(selected) >= top_k:
            break
    return selected


def _run_safe_calculation(sandbox: Any, code: str | None) -> str:
    """在代码沙箱中执行纯数学 Python 验算代码，返回清理后的 stdout（失败或触发安全拦截返回空串）。"""
    if sandbox is None or not code:
        return ""
    cleaned = code.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:python)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if not cleaned or len(cleaned) > 4000:
        return ""
    if _UNSAFE_CALC_CODE_RE.search(cleaned):
        logger.warning("拦截不安全的 RAG 验算代码片段，跳过沙箱执行。")
        return ""
    exec_fn = getattr(sandbox, "execute", None)
    if not callable(exec_fn):
        return ""
    try:
        res = exec_fn(code=cleaned)
        if getattr(res, "success", False) and str(getattr(res, "stdout", "")).strip():
            return str(res.stdout).strip()[:2000]
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG 沙箱精确验算执行失败，将回退普通提炼: %s", exc)
    return ""


def merge_and_rerank_pool(
    rag: RAGService,
    orig_query: str,
    query_hits: list[tuple[str, list[RetrievedChunk]]],
    direct_read_hits: list[tuple[str, list[RetrievedChunk]]],
    *,
    top_k: int,
    rrf_k: int,
    preserved_pairs: list[tuple[RetrievedChunk, str]] | None = None,
    max_per_page: int = 2,
) -> tuple[list[tuple[RetrievedChunk, str]], bool]:
    """融合首轮保底精排块、多查询 RRF 候选与定向精读块，经 Cross-Encoder 精排并施加同页防霸榜控制。"""
    pool_k = max(top_k * 2, 16)
    fused = fuse_multi_query_results(query_hits, top_k=pool_k, rrf_k=rrf_k) if query_hits else []
    by_id: dict[str, tuple[RetrievedChunk, str]] = {}

    # 1. 优先保底首轮已经高分精排命中的 Top 块，防止第 2 轮多查询 RRF 稀释误删首轮强命中
    for ch, src_q in (preserved_pairs or [])[:top_k]:
        by_id.setdefault(ch.chunk_id, (ch, src_q))

    # 2. 优先确保定向精读（read_section / read_pages）读出的块进入 Cross-Encoder 终局候选池，避免被截断
    for label, chunks in direct_read_hits:
        for ch in chunks:
            by_id.setdefault(ch.chunk_id, (ch, label))

    # 3. 合入跨查询 RRF 融合候选
    for ch, src_q in fused:
        by_id.setdefault(ch.chunk_id, (ch, src_q))

    if not by_id:
        return [], False

    is_comparison = looks_like_comparison_query(orig_query)
    diverse_slots = _estimate_comparison_file_slots(orig_query) if is_comparison else 0
    candidates = [pair[0] for pair in by_id.values()]
    src_map = {cid: pair[1] for cid, pair in by_id.items()}
    rerank_fn = getattr(rag, "rerank_chunks", None)
    if callable(rerank_fn) and len(candidates) > 1:
        max_pool = 32
        rerank_k = min(len(candidates[:max_pool]), max(top_k * 2, 16))
        reranked, used_rr = rerank_fn(
            query=orig_query,
            chunks=candidates[:max_pool],
            top_k=rerank_k,
        )
        ranked_pairs = [(ch, src_map.get(ch.chunk_id, orig_query)) for ch in reranked]
        return (
            _apply_page_diversity_cap(
                ranked_pairs,
                top_k=top_k,
                max_per_page=max_per_page,
                ensure_file_diversity=is_comparison,
                diverse_file_slots=diverse_slots,
            ),
            used_rr,
        )

    ordered = list(by_id.values())
    return (
        _apply_page_diversity_cap(
            ordered,
            top_k=top_k,
            max_per_page=max_per_page,
            ensure_file_diversity=is_comparison,
            diverse_file_slots=diverse_slots,
        ),
        False,
    )


def _serialize_evidence_item(chunk: RetrievedChunk, source_query: str) -> dict[str, Any]:
    """将 `(RetrievedChunk, source_query)` 转为可安全存入 LangGraph State 的字典。"""
    return {
        "chunk_id": chunk.chunk_id,
        "file_id": chunk.file_id,
        "filename": chunk.filename,
        "page": chunk.page,
        "content": chunk.content,
        "score": float(chunk.score),
        "section_path": chunk.section_path,
        "page_role": chunk.page_role,
        "chunk_kind": chunk.chunk_kind,
        "source_query": source_query,
    }


def _deserialize_evidence_item(item: dict[str, Any]) -> tuple[RetrievedChunk, str]:
    """从 State 字典还原 `(RetrievedChunk, source_query)`。"""
    chunk = RetrievedChunk(
        chunk_id=str(item["chunk_id"]),
        file_id=str(item.get("file_id", "")),
        filename=str(item.get("filename", "")),
        page=item.get("page"),
        content=str(item.get("content", "")),
        score=float(item.get("score", 0.0)),
        section_path=str(item.get("section_path", "")),
        page_role=str(item.get("page_role", "body")),
        chunk_kind=str(item.get("chunk_kind", "text")),
    )
    return chunk, str(item.get("source_query", ""))


def _format_rag_context(evidence_items: list[dict[str, Any]]) -> tuple[str, str]:
    """将收集到的证据池格式化为供 LLM 阅读的上下文字符串与 `source_ref` 摘要。"""
    formatted: list[str] = []
    refs: list[str] = []
    for item in evidence_items:
        filename = item.get("filename", "")
        page = item.get("page")
        sec = item.get("section_path", "")
        loc = f"{filename} p.{page}" if page is not None else filename
        sec_tag = f" | 章节={sec}" if sec else ""
        ref_entry = f"{loc} ({sec})" if sec else loc
        refs.append(ref_entry)
        formatted.append(
            f"[chunk_id={item['chunk_id']} | file_id={item.get('file_id', '')} "
            f"| 来源={loc}{sec_tag} | 类型={item.get('chunk_kind', 'text')} "
            f"| 召回词={item.get('source_query', '')} | score={float(item.get('score', 0.0)):.2f}]\n"
            f"{item['content']}"
        )
    return "\n\n".join(formatted), "; ".join(dict.fromkeys(refs))


def build_rag_researcher_subgraph(services: ServiceContainer):
    rag_cfg = services.settings.rag

    # ------------------------------------------------------------------
    # 节点 1：基于全部授权文档名录与章节目录的首轮查询改写 + 多 Query 扩展
    # ------------------------------------------------------------------
    def rewrite_queries_step(state: RAGResearcherState) -> dict[str, Any]:
        task = state["task"]
        # 上传/授权的文档 ID 列表，若为空则表示允许跨全库已索引文档检索
        allowed_file_ids = list(task.target_file_ids) if task.target_file_ids else None

        # 直接基于用户提供的全部文件拉取文档名录（文件名/首页标题/代表章节）与完整章节目录（带页码），
        # 不做任何前置“最多看 3 份文档”的硬截断，确保改写模型能完整感知用户上传的所有文件。
        document_catalog_text, section_catalog_text = build_full_catalog_context(
            rag=services.rag,
            allowed_file_ids=allowed_file_ids,
            max_section_lines=240,
        )
        # 统一的全量目标文件列表：用户上传了哪些文件，每条改写子查询就查全部这些文件；
        # 若 allowed_file_ids 为 None（全库模式），用空列表 [] 表示检索全库所有已索引文档。
        full_target_files = list(allowed_file_ids) if allowed_file_ids else []
        # 向改写模型明确展示当前全部可用目标文件范围
        effective_target_display = full_target_files or "全部已上传文档"
        sub_queries: list[RAGSubQuery] = []
        if rag_cfg.enable_query_rewrite:
            messages = [
                ("system", RAG_QUERY_REWRITE_SYSTEM_PROMPT),
                (
                    "user",
                    RAG_QUERY_REWRITE_USER_TEMPLATE.format(
                        task_id=task.task_id,
                        query=task.query,
                        section_title=task.section_title,
                        target_file_ids=effective_target_display,
                        document_catalog=document_catalog_text,
                        section_catalog=section_catalog_text,
                    ),
                ),
            ]
            try:
                # 结合全部文档名录与章节目录，由模型生成多条改写子查询
                rewritten = invoke_structured(services.fast_llm, RAGQueryRewriteOutput, messages)
                for sq in rewritten.sub_queries:
                    clean_q = sq.query.strip()
                    if not clean_q:
                        continue
                    sec_filter = sq.section_filter.strip() if sq.section_filter else None
                    # 每条子查询一律检索用户提供的全部文件（full_target_files），
                    # 不按模型预测的 target_file_ids 缩小文件子集，彻底避免因误判文件导致漏检。
                    sub_queries.append(
                        RAGSubQuery(
                            query=clean_q,
                            target_file_ids=list(full_target_files),
                            section_filter=sec_filter or None,
                        )
                    )
                is_comp = looks_like_comparison_query(task.query)
                eff_max_sub = max(rag_cfg.max_sub_queries, 3) if is_comp else rag_cfg.max_sub_queries
                sub_queries = sub_queries[:eff_max_sub]
                # 原始问题保底查询：同样覆盖全部授权文件且不做章节过滤
                orig_q = task.query.strip()
                anchor_files = resolve_anchor_file_ids(sub_queries, allowed_file_ids)
                # 现有子查询里是否已经有一条“问题文字与原始问题相同，而且没有章节过滤”。如果没有，就添加一条：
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
            except Exception as exc:  # noqa: BLE001
                logger.warning("RAG Query 改写失败，回退使用原始查询词: %s", exc)
                sub_queries = []
        # 这是查询改写没有产出可用子查询时的回退。例如改写功能关闭、模型调用失败，
        # 或模型生成的查询全是空字符串，`sub_queries` 就为空。
        # 此时直接用原始问题检索全部授权文件：
        if not sub_queries:
            sub_queries = [
                RAGSubQuery(
                    query=task.query,
                    target_file_ids=list(full_target_files),
                    section_filter=None,
                )
            ]

        return {
            "hop_count": 0,
            "max_hops": rag_cfg.max_retrieval_hops,
            "document_catalog_text": document_catalog_text,
            "section_catalog_text": section_catalog_text,
            "pending_queries": [sq.model_dump() for sq in sub_queries],
            "pending_section_reads": [],
            "executed_queries": [],
            "collected_evidence": [],
            "is_sufficient": False,
            "missing_aspects": [],
            "requires_inference": False,
            "calculation_result": "",
        }

    # ------------------------------------------------------------------
    # 节点 2：多 Query 检索（自动开启章节软降级补齐）+ 跨查询/跨轮 RRF 融合
    # ------------------------------------------------------------------
    def retrieve_step(state: RAGResearcherState) -> dict[str, Any]:
        task = state["task"]
        pending = state.get("pending_queries") or []
        pending_reads_raw = state.get("pending_section_reads") or []
        executed = list(state.get("executed_queries") or [])
        prev_evidence = list(state.get("collected_evidence") or [])
        hop_count = int(state.get("hop_count", 0)) + 1
        allowed_files = list(task.target_file_ids) if task.target_file_ids else None

        query_hits: list[tuple[str, list[RetrievedChunk]]] = []
        direct_read_hits: list[tuple[str, list[RetrievedChunk]]] = []
        errors: list[str] = []

        # 先把前几轮已经召回的高价值证据按各自 source_query 保留进融合池，同时单独保底首轮精排 Top 块
        # 保存 (检索到的文本块, 来源查询)
        prev_pairs: list[tuple[RetrievedChunk, str]] = []
        if prev_evidence:
            prev_grouped: dict[str, list[RetrievedChunk]] = {}
            for item in prev_evidence:
                # 把状态中保存的证据数据还原成 RetrievedChunk，并取出它来自哪条查询 src_q
                ch, src_q = _deserialize_evidence_item(item)
                prev_pairs.append((ch, src_q))
                # 按来源查询分组。同一条查询找到的文本块放在同一个列表里。
                prev_grouped.setdefault(src_q, []).append(ch)
            # 把每组旧证据加入 query_hits，与本轮新检索的结果一起参与后续融合和排序
            for src_q, ch_list in prev_grouped.items():
                query_hits.append((src_q, ch_list))

        # 这段代码是在整理待检索的查询，每个 q_dict 最后会变成一个三元组：
        # (查询文字, 全部授权文件ID列表或None, 章节过滤词或None)
        # 所有子查询统一在全部授权文件（allowed_files，全库模式为 None）上检索，不做单查询文件裁剪。
        valid_queries: list[tuple[str, list[str] | None, str | None]] = []
        for q_dict in pending:
            q_str = str(q_dict.get("query", "")).strip()
            if not q_str:
                continue
            q_files = list(allowed_files) if allowed_files else None
            q_section = q_dict.get("section_filter") or None
            executed.append(q_str)
            valid_queries.append((q_str, q_files, q_section))

        def _exec_one(
            spec: tuple[str, list[str] | None, str | None],
        ) -> tuple[str, list[RetrievedChunk], str | None]:
            q_s, q_f, q_sec = spec
            try:
                hits = services.rag.retrieve(
                    query=q_s,
                    file_ids=q_f,
                    top_k=rag_cfg.final_top_k,
                    section_filter=q_sec,
                    # 开启章节过滤软降级补齐：数量不足或相关性偏低时自动全库补齐
                    allow_section_backfill=True,
                )
                return q_s, hits, None
            except Exception as exc:  # noqa: BLE001
                return q_s, [], f"[rag:{task.task_id}] 查询 '{q_s}' 检索异常: {exc}"

        if len(valid_queries) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(valid_queries))) as pool:
                batch_results = list(pool.map(_exec_one, valid_queries))
        else:
            batch_results = [_exec_one(spec) for spec in valid_queries]

        for q_str, hits, err in batch_results:
            if err:
                errors.append(err)
            elif hits:
                query_hits.append((q_str, hits))

        # 执行定向跳章/按页精读请求（P1：弥补 Top-K 碎片遗漏）
        if pending_reads_raw:
            req_objs = [RAGSectionReadRequest(**r) for r in pending_reads_raw]
            direct_read_hits = execute_section_reads(
                services.rag,
                req_objs,
                allowed_file_ids=allowed_files,
                max_chunks_per_req=5,
            )
            for label, _ in direct_read_hits:
                executed.append(label)

        if not query_hits and not direct_read_hits:
            update: dict[str, Any] = {
                "hop_count": hop_count,
                "pending_queries": [],
                "pending_section_reads": [],
                "executed_queries": executed,
                "collected_evidence": [],
                "raw_rag_context": "",
                "source_ref": "rag_error" if errors else "no_rag_chunks",
            }
            if errors:
                update["run_errors"] = errors
            return update

        # 跨查询 & 跨轮次 RRF 融合去重 + 合并定向精读块 -> 终局精排 + 同页防霸榜
        pool_limit = max(rag_cfg.final_top_k + 3, 8)
        final_pairs, _ = merge_and_rerank_pool(
            services.rag,
            task.query,
            query_hits,
            direct_read_hits,
            top_k=pool_limit,
            rrf_k=rag_cfg.rrf_k,
            preserved_pairs=prev_pairs,
            max_per_page=2,
        )

        serialized = [_serialize_evidence_item(ch, src_q) for ch, src_q in final_pairs]
        rag_context, source_ref = _format_rag_context(serialized)

        update = {
            "hop_count": hop_count,
            "pending_queries": [],
            "pending_section_reads": [],
            "executed_queries": executed,
            "collected_evidence": serialized,
            "raw_rag_context": rag_context,
            "source_ref": source_ref,
        }
        if errors:
            update["run_errors"] = errors
        return update

    # ------------------------------------------------------------------
    # 节点 3：迭代多跳证据自检（发现缺口/新线索时生成第 2 轮追查 Query）
    # ------------------------------------------------------------------
    def evaluate_evidence_step(state: RAGResearcherState) -> dict[str, Any]:
        task = state["task"]
        hop_count = int(state.get("hop_count", 1))
        max_hops = int(state.get("max_hops", rag_cfg.max_retrieval_hops))
        context = state.get("raw_rag_context", "")

        # 已达最大轮数、未开启改写、或首轮无任何证据 -> 直接进入提炼
        if not rag_cfg.enable_query_rewrite or hop_count >= max_hops or not context:
            return {"is_sufficient": True, "pending_queries": []}

        # 安全早停快路径：首轮终局精排已高置信命中且非多主体/多年份对比问句 -> 直接跳过多余的第 2 轮自检 LLM
        evidence_items = state.get("collected_evidence") or []
        top_score = max((float(item.get("score", 0.0)) for item in evidence_items), default=0.0)
        if (
            rag_cfg.enable_hop_early_exit
            and len(evidence_items) >= 2
            and top_score >= rag_cfg.hop_early_exit_score
            and not looks_like_comparison_query(task.query)
        ):
            logger.info(
                "RAG 首轮高置信早停（top_score=%.3f >= %.2f），跳过第 2 轮自检 LLM",
                top_score,
                rag_cfg.hop_early_exit_score,
            )
            return {"is_sufficient": True, "pending_queries": []}

        executed = state.get("executed_queries") or []
        executed_lower = {q.strip().lower() for q in executed}
        messages = [
            ("system", RAG_EVIDENCE_EVAL_SYSTEM_PROMPT),
            (
                "user",
                RAG_EVIDENCE_EVAL_USER_TEMPLATE.format(
                    task_id=task.task_id,
                    query=task.query,
                    executed_queries=executed,
                    # 反思阶段同样传入全部文档名录与章节目录，方便发现漏看的文档并跨文件补查
                    document_catalog=state.get("document_catalog_text", ""),
                    section_catalog=state.get("section_catalog_text", ""),
                    rag_context=context,
                ),
            ),
        ]

        try:
            check = invoke_structured(services.fast_llm, RAGEvidenceCheckOutput, messages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAG 证据自检失败，直接进入提炼阶段: %s", exc)
            return {"is_sufficient": True, "pending_queries": []}

        # 若后验反思发现原文仅有原始数字需精确计算，立刻调用 Python 沙箱验算（绝不心算）
        calc_output = state.get("calculation_result", "")
        if check.needs_calculation and check.calculation_code:
            sandbox_stdout = _run_safe_calculation(
                getattr(services, "sandbox", None),
                check.calculation_code,
            )
            if sandbox_stdout:
                calc_output = sandbox_stdout

        requires_inference = bool(state.get("requires_inference", False) or check.requires_inference)

        if check.is_sufficient or (not check.followup_queries and not check.section_reads):
            return {
                "is_sufficient": True,
                "missing_aspects": check.missing_aspects,
                "requires_inference": requires_inference,
                "calculation_result": calc_output,
                "pending_queries": [],
                "pending_section_reads": [],
            }

        allowed_file_ids = list(task.target_file_ids) if task.target_file_ids else []
        followups: list[dict[str, Any]] = []
        for fq in check.followup_queries[:2]:
            clean_q = fq.query.strip()
            if not clean_q or clean_q.lower() in executed_lower:
                continue
            # 第 2 轮追查同样一律覆盖用户提供的全部文件（allowed_file_ids，全库模式为空列表 []），
            # 且强制放开 section_filter=None，确保跨全文档与 Supplementary/Appendix 补查不漏证据。
            followups.append(
                RAGSubQuery(
                    query=clean_q,
                    target_file_ids=list(allowed_file_ids),
                    section_filter=None,
                ).model_dump()
            )

        section_reads: list[dict[str, Any]] = []
        for sr in check.section_reads[:2]:
            fid = (sr.file_id or "").strip()
            if not fid:
                continue
            if allowed_file_ids and fid not in allowed_file_ids:
                continue
            if sr.section_filter or sr.start_page is not None:
                section_reads.append(sr.model_dump())

        has_actions = bool(followups or section_reads)
        return {
            "is_sufficient": not has_actions,
            "missing_aspects": check.missing_aspects,
            "requires_inference": requires_inference,
            "calculation_result": calc_output,
            "pending_queries": followups,
            "pending_section_reads": section_reads,
        }

    def route_after_eval(state: RAGResearcherState) -> str:
        """若证据尚不充分且存在新追查 Query 或定向精读请求且未超最大轮数，回环补查；否则进入 Distill。"""
        if (
            not state.get("is_sufficient", True)
            and (state.get("pending_queries") or state.get("pending_section_reads"))
            and int(state.get("hop_count", 1)) < int(state.get("max_hops", rag_cfg.max_retrieval_hops))
        ):
            return "retrieve"
        return "distill"

    # ------------------------------------------------------------------
    # 节点 4：强溯源提炼（严格分离 claim 与 evidence_text，代码侧强制校验回填元数据）
    # ------------------------------------------------------------------
    def distill_step(state: RAGResearcherState) -> dict[str, Any]:
        task = state["task"]
        source_id = f"rag_{task.task_id}"
        context = state.get("raw_rag_context", "")
        evidence_items = state.get("collected_evidence") or []

        if not context or not evidence_items:
            note = EvidenceNote(
                source_id=source_id,
                task_id=task.task_id,
                agent_type="rag",
                source_ref=state.get("source_ref", "none"),
                key_findings="私有文档知识库中未检索到直接相关内容。",
                raw_quotes=[],
                grounded_claims=[],
                status="not_found",
            )
            return {"research_notes": [note]}

        calc_result = str(state.get("calculation_result") or "").strip()
        requires_inference = bool(state.get("requires_inference", False))
        hint_parts: list[str] = []
        if calc_result:
            hint_parts.append(f"[Python 沙箱精确验算结果]\n{calc_result}")
        if requires_inference:
            hint_parts.append(
                "[显式推导模式提示] 反思节点已确认召回了目标核心主表或法定章节。"
                "若原文未直接写出问题中的衍生术语，请将原文表头/结构原样填入 `evidence_text`，"
                "并在 `derived_reasoning` 中清晰写出基于原文结构的推导步骤。"
            )
        analysis_hints = "\n\n".join(hint_parts) if hint_parts else "无"

        messages = [
            ("system", RAG_RESEARCHER_SYSTEM_PROMPT),
            (
                "user",
                RAG_RESEARCHER_USER_TEMPLATE.format(
                    task_id=task.task_id,
                    query=task.query,
                    section_title=task.section_title,
                    analysis_hints=analysis_hints,
                    rag_context=context,
                ),
            ),
        ]
        distilled = invoke_structured(services.fast_llm, RAGDistillOutput, messages)

        # 只允许引用真实召回的切片；引文也必须能从对应切片原文中找出。
        real_chunk_map: dict[str, dict[str, Any]] = {
            str(item["chunk_id"]): item for item in evidence_items
        }
        candidates: list[dict[str, Any]] = []
        review_input: list[dict[str, Any]] = []
        for draft in distilled.claims:
            cid = draft.chunk_id.strip()
            real = real_chunk_map.get(cid)
            if real is None:
                logger.warning("Distill 输出了不存在的 chunk_id '%s'，已作为幻觉拦截丢弃。", cid)
                continue
            claim_txt = draft.claim.strip()
            ev_txt = draft.evidence_text.strip()
            if not claim_txt or not ev_txt:
                continue
            source = str(real.get("content", ""))
            match = find_source_quote(source, ev_txt)
            if match is None:
                logger.warning("Distill 引文不在真实切片 '%s' 中，已丢弃。", cid)
                continue
            source_quote, start, end = match
            if not claim_numbers_supported(claim_txt, source_quote, calc_result):
                logger.warning("Distill 结论包含来源和沙箱结果均未出现的数字，已丢弃: %s", cid)
                continue
            index = len(candidates)
            candidates.append(
                {
                    "chunk_id": cid,
                    "claim": claim_txt,
                    "evidence_text": source_quote,
                    "derived_reasoning": draft.derived_reasoning.strip(),
                    "real": real,
                }
            )
            review_input.append(
                {
                    "claim_index": index,
                    "claim": claim_txt,
                    "evidence_text": source_quote,
                    "derived_reasoning": draft.derived_reasoning.strip(),
                    "source_context": source[max(0, start - 350) : min(len(source), end + 350)],
                }
            )

        # 独立模型只核对已经通过代码硬校验的候选；失败或缺席的核验一律不放行。
        approved_indices: set[int] = set()
        verification_failed = False
        if candidates:
            try:
                verification = invoke_structured(
                    services.strong_llm,
                    RAGClaimVerificationOutput,
                    [
                        ("system", RAG_CLAIM_VERIFY_SYSTEM_PROMPT),
                        (
                            "user",
                            RAG_CLAIM_VERIFY_USER_TEMPLATE.format(
                                query=task.query,
                                calculation_result=calc_result or "无",
                                candidates_json=json.dumps(review_input, ensure_ascii=False),
                            ),
                        ),
                    ],
                )
                review_counts = Counter(review.claim_index for review in verification.reviews)
                for review in verification.reviews:
                    if review.verdict == "supported" and review_counts[review.claim_index] == 1:
                        if 0 <= review.claim_index < len(candidates):
                            approved_indices.add(review.claim_index)
                    elif 0 <= review.claim_index < len(candidates):
                        logger.info("RAG 声明 %d 未通过独立核验: %s", review.claim_index, review.reason)
            except Exception as exc:  # noqa: BLE001
                verification_failed = True
                logger.warning("RAG 独立证据核验失败，候选声明全部拒绝: %s", exc)

        grounded_claims: list[GroundedClaim] = []
        for index, candidate in enumerate(candidates):
            if index not in approved_indices:
                continue
            real = candidate["real"]
            grounded_claims.append(
                GroundedClaim(
                    claim=candidate["claim"],
                    evidence_text=candidate["evidence_text"],
                    derived_reasoning=candidate["derived_reasoning"],
                    file_id=str(real.get("file_id", "")),
                    chunk_id=candidate["chunk_id"],
                    section_path=str(real.get("section_path", "")),
                    page_number=real.get("page"),
                    source_query=str(real.get("source_query", "")),
                    relevance_score=float(real["score"]) if real.get("score") is not None else None,
                )
            )

        # 摘要只由通过核验的声明生成，不采用模型原先可能含有被拒结论的 key_findings。
        if grounded_claims:
            key_findings = "；".join(dict.fromkeys(gc.claim.rstrip("。；") for gc in grounded_claims)) + "。"
            status = (
                "found"
                if len(grounded_claims) == len(distilled.claims) and distilled.status == "found"
                else "partial"
            )
        else:
            key_findings = (
                "证据核验失败，无法给出可靠结论。"
                if verification_failed
                else "未找到可核实的文档证据。"
            )
            status = "error" if verification_failed else "not_found"

        # 同步汇总原始摘录（以及沙箱验算输出）与实际引用到的来源列表
        raw_quotes = [gc.evidence_text for gc in grounded_claims]
        if calc_result and any(gc.derived_reasoning for gc in grounded_claims):
            raw_quotes.append(f"[Python 沙箱验算]\n{calc_result}")
        if grounded_claims:
            cited_refs = []
            for gc in grounded_claims:
                fname = real_chunk_map[gc.chunk_id].get("filename", gc.file_id)
                loc = f"{fname} p.{gc.page_number}" if gc.page_number is not None else fname
                cited_refs.append(f"{loc} ({gc.section_path})" if gc.section_path else loc)
            final_source_ref = "; ".join(dict.fromkeys(cited_refs))
        else:
            final_source_ref = "no_verified_claims"

        note = EvidenceNote(
            source_id=source_id,
            task_id=task.task_id,
            agent_type="rag",
            source_ref=final_source_ref,
            key_findings=key_findings,
            raw_quotes=raw_quotes,
            grounded_claims=grounded_claims,
            status=status,
        )
        return {"research_notes": [note]}

    graph = StateGraph(RAGResearcherState, output_schema=SpecialistOutputState)
    graph.add_node("rewrite_queries", rewrite_queries_step)
    graph.add_node("retrieve", retrieve_step)
    graph.add_node("evaluate_evidence", evaluate_evidence_step)
    graph.add_node("distill", distill_step)

    graph.add_edge(START, "rewrite_queries")
    graph.add_edge("rewrite_queries", "retrieve")
    graph.add_edge("retrieve", "evaluate_evidence")
    graph.add_conditional_edges(
        "evaluate_evidence",
        route_after_eval,
        {"retrieve": "retrieve", "distill": "distill"},
    )
    graph.add_edge("distill", END)
    return graph.compile()
