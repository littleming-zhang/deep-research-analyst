"""Hybrid RAG Service: PyMuPDF + Recursive Chunker + Qdrant + jieba BM25 + RRF + DashScope Rerank.

Completely decoupled from LangGraph (implements `RAGService` Protocol).
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import jieba
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from deep_research.core.config import AppSettings
from deep_research.core.observability import record_fallback, record_tool_call
from deep_research.core.schemas import FileMeta
from deep_research.services.chunker import StructureAwareChunker, build_contextual_text
from deep_research.services.doc_parser import (
    DashScopeVisionParser,
    DocumentParser,
    ParsedDocument,
)
from deep_research.services.interfaces import (
    DocumentSummary,
    RAGService,
    RetrievedChunk,
    SectionInfo,
)
from deep_research.services.stubs import StubRAGService

logger = logging.getLogger(__name__)

# Silence noisy jieba initialization logs
jieba.setLogLevel(logging.WARNING)

_TOKEN_CLEAN_RE = re.compile(r"[^\w\u4e00-\u9fff\-]+")
_COMPOUND_CODE_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_DOC_FILE_TYPES = frozenset({"pdf", "markdown", "text"})


# ---------------------------------------------------------------------------
# Internal Chunk Model & Pure Text/Math Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexedChunk:
    """已入库的子块记录（携带父块原文、章节路径、页面角色与检索上下文文本）。"""

    chunk_id: str                # 子块唯一 ID
    file_id: str                 # 所属文件 ID
    filename: str                # 文件名
    page: int | None             # 1-based 页码
    content: str                 # 子块正文（用于精确定位）
    file_hash: str               # 文件内容指纹
    parent_id: str = ""          # 所属父块 ID（用于父子块聚合去重）
    parent_content: str = ""     # 父块完整正文（用于 Rerank 精排与喂给大模型阅读）
    contextual_text: str = ""    # 带 `[文档|章节|页码]` 前缀的检索文本（供 BM25 与向量化）
    section_path: str = ""       # 章节面包屑路径，例如 "III. METHOD > B. Temporal Attribution"
    page_role: str = "body"      # 页面角色：body / front_matter / appendix 等
    chunk_kind: str = "text"     # 元素类型：text / table / figure / footnote

# 中英文混合分词 接收任意原始中英文文本，返回词元（token）列表
# 设输入的一段文本是：
# text = "2024年，Project-Bridge-25 使用了 BGE-M3 模型做数据分析！"
# 返回的 tokens 列表大致如下（顺序可能略有不同）：
# [
#     '2024', '年', 'project', 'bridge', '25', '使用', '了',
#     'bge', 'm3', '模型', '做', '数据', '分析', '数据分析',
#     'project-bridge-25', 'bge-m3'
# ]
def tokenize_zh_en(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text using jieba search mode + compound code preservation."""
    lowered = text.lower()
    # 用空格替换所有「非字母/数字/下划线、非中文字符（\u4e00-\u9fff）、非连字符 -」的字符（即各种中英文标点、特殊符号、换行等）
    # 保留 - 是为了不立刻破坏带连字符的编号，但用空格替代标点可以防止相邻英文词粘连。
    # 相当于用符号分隔中英文词元，避免中文词被拆开。
    cleaned = _TOKEN_CLEAN_RE.sub(" ", lowered)
    # 初始化最终结果列表
    tokens: list[str] = []
    # 调用 jieba 的搜索引擎模式分词 相比普通精确模式（lcut），搜索引擎模式会对长词做二次细粒度切分
    # （例如 "中华人民共和国" 会切出 "中华"、"华人"、"人民"、"共和"、"共和国"、"中华人民共和国"），显著提高 BM25 的召回率。
    for tok in jieba.lcut_for_search(cleaned):
        # 去掉分词结果首尾可能残留的空白字符
        stripped = tok.strip()
        if stripped and (len(stripped) > 1 or "\u4e00" <= stripped <= "\u9fff" or stripped.isalnum()):
            tokens.append(stripped)
    # Preserve hyphenated technical/financial identifiers (e.g., project-bridge-25, bge-m3)
    # 因为 jieba 会把 project-bridge-25 或 bge-m3 按 - 拆碎，这行用正则 [a-z0-9]+(?:-[a-z0-9]+)+ 
    # 专门从原文 lowered 中把带连字符的技术型号/项目代号/金融代码完整提取出来，追加到 tokens 中
    tokens.extend(_COMPOUND_CODE_RE.findall(lowered))
    return tokens


# RRF 倒数排名融合算法 用于把多路召回结果（例如本项目中的「Qdrant 向量语义检索」+「BM25 关键词检索」）合并成一个统一排序。
def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combine multiple ranked doc-id lists via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank_idx, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_idx)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)


def fuse_multi_query_results(
    query_hits: list[tuple[str, list[RetrievedChunk]]],
    top_k: int = 6,
    rrf_k: int = 60,
) -> list[tuple[RetrievedChunk, str]]:
    """跨多条子查询/多轮检索的 RRF 去重融合，同时精确记录每块的最佳召回查询词 `source_query`。

    输入:
        query_hits: `[(query_str, [RetrievedChunk, ...]), ...]`，每个元素对应一次子查询召回结果。
        top_k: 最终保留给 Distill 节点的最多父块数量。
    输出:
        按融合优先级降序排列的 `[(RetrievedChunk, best_source_query), ...]`（已按 chunk_id 去重）。
    """
    rrf_scores: dict[str, float] = {}
    best_chunk_map: dict[str, RetrievedChunk] = {}
    best_query_map: dict[str, tuple[str, float]] = {}

    for query_str, chunks in query_hits:
        for rank_idx, chunk in enumerate(chunks, start=1):
            cid = chunk.chunk_id
            # RRF 跨查询倒数排名累加：在多条子查询中都被命中的高价值证据自动获得更高优先级
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank_idx)
            # 保留单次检索相关性得分最高的 chunk 实例及其对应的 source_query
            prev = best_query_map.get(cid)
            if prev is None or chunk.score > prev[1]:
                best_chunk_map[cid] = chunk
                best_query_map[cid] = (query_str, chunk.score)

    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    return [(best_chunk_map[cid], best_query_map[cid][0]) for cid in ranked_ids[:top_k]]


# ---------------------------------------------------------------------------
# Pluggable Embedding & Rerank Providers (Alibaba Cloud Bailian / DashScope)
# ---------------------------------------------------------------------------


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class RerankerProvider(Protocol):
    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]: ...


def _retry_delay_seconds(attempt: int, response: httpx.Response | None = None) -> float:
    """Compute bounded exponential backoff with jitter, honoring Retry-After when present."""
    if response is not None:
        raw_ra = response.headers.get("Retry-After")
        if raw_ra:
            try:
                return max(0.2, min(30.0, float(raw_ra)))
            except ValueError:
                pass
    return min(16.0, 0.8 * (2**attempt)) + random.uniform(0.05, 0.45)


def _format_http_error(prefix: str, resp: httpx.Response) -> str:
    """Format HTTP error with a compact snippet of the upstream JSON/text body for diagnosis."""
    body_snippet = ""
    try:
        body_snippet = re.sub(r"\s+", " ", (resp.text or "")).strip()[:300]
    except Exception:  # noqa: BLE001
        body_snippet = ""
    if body_snippet:
        return f"{prefix} HTTP {resp.status_code}: {body_snippet}"
    return f"{prefix} HTTP {resp.status_code}"


class DashScopeEmbeddingProvider:
    """Alibaba Cloud Bailian OpenAI-compatible Embedding client (batched at 10 per request)."""

    MAX_BATCH_SIZE = 10  # DashScope text-embedding-v3 hard limit per request
    MAX_INPUT_CHARS = 7000  # Keep safely within 8192-token limit per text

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "text-embedding-v3",
        timeout_seconds: int = 30,
        max_retries: int = 6,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.endpoint = f"{base_url.rstrip('/')}/embeddings"
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        sanitized_batch = [
            (t[: self.MAX_INPUT_CHARS] if len(t) > self.MAX_INPUT_CHARS else t) if t and t.strip() else " "
            for t in batch
        ]
        payload = {"model": self.model, "input": sanitized_batch}

        last_exc: Exception | None = None
        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(
                        self.endpoint,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(self.endpoint, headers=headers, json=payload)

                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        _format_http_error("DashScope Embedding transient", resp),
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        _format_http_error("DashScope Embedding", resp),
                        request=resp.request,
                        response=resp,
                    )
                body = resp.json()
                usage_tokens = int((body.get("usage") or {}).get("total_tokens") or 0)
                if usage_tokens <= 0:
                    usage_tokens = max(1, sum(len(t) for t in sanitized_batch) // 2)
                record_tool_call(
                    "rag.embedding",
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    units=usage_tokens,
                )
                items = sorted(body.get("data", []), key=lambda x: x["index"])
                return [item["embedding"] for item in items]
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                resp_obj = exc.response if isinstance(exc, httpx.HTTPStatusError) else None
                is_transient = not isinstance(exc, httpx.HTTPStatusError) or (
                    resp_obj is not None and resp_obj.status_code in {429, 500, 502, 503, 504}
                )
                if not is_transient or attempt >= self.max_retries:
                    break
                time.sleep(_retry_delay_seconds(attempt, resp_obj))

        record_tool_call(
            "rag.embedding",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            units=0,
            error=True,
        )
        raise RuntimeError(f"阿里云百炼 Embedding 调用失败: {last_exc}") from last_exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.MAX_BATCH_SIZE):
            batch = texts[i : i + self.MAX_BATCH_SIZE]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]


class DashScopeReranker:
    """Alibaba Cloud Bailian text-rerank API client (`qwen3-rerank` / `gte-rerank-v2`)."""

    ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    MAX_DOC_CHARS = 3800  # Keep individual documents well within model token budget

    def __init__(
        self,
        api_key: str,
        model: str = "qwen3-rerank",
        timeout_seconds: int = 30,
        max_retries: int = 4,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._http_client = http_client

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        sanitized_docs = [
            (d[: self.MAX_DOC_CHARS] if len(d) > self.MAX_DOC_CHARS else d) if d and d.strip() else " "
            for d in documents
        ]
        payload = {
            "model": self.model,
            "input": {"query": (query or " ").strip() or " ", "documents": sanitized_docs},
            "parameters": {"top_n": min(top_n, len(sanitized_docs)), "return_documents": False},
        }
        last_exc: Exception | None = None
        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(
                        self.ENDPOINT, headers=headers, json=payload, timeout=self.timeout_seconds
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(self.ENDPOINT, headers=headers, json=payload)

                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        _format_http_error("DashScope Rerank transient", resp),
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        _format_http_error("DashScope Rerank", resp),
                        request=resp.request,
                        response=resp,
                    )
                results = resp.json().get("output", {}).get("results", [])
                record_tool_call(
                    "rag.rerank",
                    duration_ms=(time.perf_counter() - started) * 1000.0,
                    units=len(documents),
                )
                return [(int(r["index"]), float(r["relevance_score"])) for r in results]
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                resp_obj = exc.response if isinstance(exc, httpx.HTTPStatusError) else None
                is_transient = not isinstance(exc, httpx.HTTPStatusError) or (
                    resp_obj is not None and resp_obj.status_code in {429, 500, 502, 503, 504}
                )
                if not is_transient or attempt >= self.max_retries:
                    record_tool_call(
                        "rag.rerank",
                        duration_ms=(time.perf_counter() - started) * 1000.0,
                        units=len(documents),
                        error=True,
                    )
                    raise RuntimeError(f"阿里云百炼 Rerank 调用失败: {exc}") from exc
                time.sleep(_retry_delay_seconds(attempt, resp_obj))

        record_tool_call(
            "rag.rerank",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            units=len(documents),
            error=True,
        )
        raise RuntimeError(f"阿里云百炼 Rerank 调用失败: {last_exc}") from last_exc


# ---------------------------------------------------------------------------
# Main Hybrid RAG Service (Qdrant + jieba BM25 + RRF + Rerank)
# ---------------------------------------------------------------------------


class HybridRAGService:
    """Production-grade local Hybrid RAG combining Qdrant Dense Vector + jieba BM25 + RRF + Rerank."""

    def __init__(
        self,
        qdrant_path: str | Path = "data/qdrant",
        collection_name: str = "research_docs",
        embedding_provider: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        parent_chunk_size: int | None = None,
        child_chunk_size: int | None = None,
        child_chunk_overlap: int | None = None,
        max_table_chunk_size: int = 1200,
        enable_parent_child: bool = True,
        enable_contextual_prefix: bool = True,
        bm25_top_k: int = 12,
        vector_top_k: int = 12,
        rrf_k: int = 60,
        rrf_top_k: int = 15,
        final_top_k: int = 5,
        section_min_rerank_score: float = 0.45,
        enable_bm25: bool = True,
        enable_vector: bool = True,
        enable_rerank: bool = True,
        qdrant_client: QdrantClient | None = None,
        doc_parser: DocumentParser | None = None,
        chunker: StructureAwareChunker | None = None,
        max_cached_files: int = 32,
        enable_section_guides: bool = False,
        section_guide_min_pages: int = 5,
        section_guide_llm: object | None = None,
        section_guide_cache_dir: str | Path | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider
        self.reranker = reranker
        self._doc_parser = doc_parser or DocumentParser(cache_dir=None)
        # 兼容旧调用方只传 chunk_size/chunk_overlap 的场景；显式传父子块参数时优先使用父子块参数
        eff_child_size = child_chunk_size if child_chunk_size is not None else min(320, chunk_size)
        eff_child_overlap = (
            child_chunk_overlap if child_chunk_overlap is not None else min(60, chunk_overlap)
        )
        eff_parent_size = parent_chunk_size if parent_chunk_size is not None else max(1100, chunk_size)
        # 注入或构造结构感知父子分块器（按章节硬切 + 表格/图表保护 + 父子块 + 零成本上下文注入）
        self._chunker = chunker or StructureAwareChunker(
            parent_chunk_size=eff_parent_size,
            child_chunk_size=eff_child_size,
            child_chunk_overlap=eff_child_overlap,
            max_table_chunk_size=max_table_chunk_size,
            enable_parent_child=enable_parent_child,
            enable_contextual_prefix=enable_contextual_prefix,
        )
        self.enable_contextual_prefix = self._chunker.enable_contextual_prefix
        self.enable_section_guides = enable_section_guides
        self.section_guide_min_pages = max(3, int(section_guide_min_pages))
        self._section_guide_llm = section_guide_llm
        self._section_guide_cache_dir = section_guide_cache_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.bm25_top_k = bm25_top_k
        self.vector_top_k = vector_top_k
        self.rrf_k = rrf_k
        self.rrf_top_k = rrf_top_k
        self.final_top_k = final_top_k
        self.section_min_rerank_score = section_min_rerank_score
        self.enable_bm25 = enable_bm25
        self.enable_vector = enable_vector
        self.enable_rerank = enable_rerank
        self.max_cached_files = max(1, int(max_cached_files))

        if qdrant_client is not None:
            self._client = qdrant_client
        else:
            path_str = str(qdrant_path)
            if path_str != ":memory:":
                Path(path_str).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=path_str)

        self._chunks_by_id: dict[str, IndexedChunk] = {}
        self._chunk_ids_by_file: dict[str, list[str]] = {}
        self._file_lru: OrderedDict[str, None] = OrderedDict()
        self._all_hydrated: bool = False
        self._corpus_version: int = 0
        self._indexed_file_hashes: dict[str, str] = {}
        self._parsed_docs_by_file_id: dict[str, ParsedDocument] = {}
        self._tokens_by_id: dict[str, list[str]] = {}
        self._bm25_cache: dict[
            tuple[tuple[str, ...] | None, str, int],
            tuple[list[IndexedChunk], list[list[str]], BM25Okapi],
        ] = {}
        self._bm25_lock = threading.Lock()
        self._qdrant_lock = threading.Lock()

    def _collection_exists(self) -> bool:
        collections = self._client.get_collections().collections
        return any(c.name == self.collection_name for c in collections)

    def _ensure_collection(self, vector_dim: int) -> None:
        if not self._collection_exists():
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )

    @staticmethod
    def _chunk_from_payload(payload: dict[str, object]) -> IndexedChunk | None:
        cid = str(payload.get("chunk_id", ""))
        if not cid:
            return None
        content_str = str(payload.get("content", ""))
        raw_page = payload.get("page")
        page_val = int(raw_page) if isinstance(raw_page, int) else None
        return IndexedChunk(
            chunk_id=cid,
            file_id=str(payload.get("file_id", "")),
            filename=str(payload.get("filename", "")),
            page=page_val,
            content=content_str,
            file_hash=str(payload.get("file_hash", "")),
            # 兼容历史旧版 Qdrant 点位：缺失新字段时优雅回退到默认值
            parent_id=str(payload.get("parent_id", cid)),
            parent_content=str(payload.get("parent_content", content_str)),
            contextual_text=str(payload.get("contextual_text", content_str)),
            section_path=str(payload.get("section_path", "")),
            page_role=str(payload.get("page_role", "body")),
            chunk_kind=str(payload.get("chunk_kind", "text")),
        )

    def _evict_file_locked(self, file_id: str, *, clear_hash: bool = False) -> int:
        """从内存中移除单个文件的切片与分词缓存（调用方需持有 `_bm25_lock`）。"""
        cids = self._chunk_ids_by_file.pop(file_id, [])
        removed = 0
        for cid in cids:
            if self._chunks_by_id.pop(cid, None) is not None:
                removed += 1
            self._tokens_by_id.pop(cid, None)
        self._file_lru.pop(file_id, None)
        self._parsed_docs_by_file_id.pop(file_id, None)
        if clear_hash:
            self._indexed_file_hashes.pop(file_id, None)
        if removed > 0:
            self._all_hydrated = False
            self._bm25_cache.clear()
            self._corpus_version += 1
        return removed

    def _evict_if_needed_locked(self, protected: set[str]) -> None:
        """按 LRU 策略淘汰超出 `max_cached_files` 上限的文件缓存（调用方需持有 `_bm25_lock`）。"""
        while len(self._file_lru) > self.max_cached_files:
            victim = next((fid for fid in self._file_lru if fid not in protected), None)
            if victim is None:
                break
            self._evict_file_locked(victim, clear_hash=False)

    def _store_chunks_locked(
        self,
        chunks: list[IndexedChunk],
        *,
        protected: set[str] | None = None,
        enforce_lru: bool = True,
    ) -> None:
        """将切片按 file_id 写入内存并维护 LRU 顺序（调用方需持有 `_bm25_lock`）。"""
        if not chunks:
            return
        grouped: dict[str, list[IndexedChunk]] = {}
        for ch in chunks:
            grouped.setdefault(ch.file_id, []).append(ch)
        for fid, items in grouped.items():
            existing_cids = set(self._chunk_ids_by_file.get(fid, ()))
            ordered_cids = list(self._chunk_ids_by_file.get(fid, ()))
            for ch in items:
                self._chunks_by_id[ch.chunk_id] = ch
                if ch.chunk_id not in existing_cids:
                    existing_cids.add(ch.chunk_id)
                    ordered_cids.append(ch.chunk_id)
                if ch.file_id and ch.file_hash:
                    self._indexed_file_hashes[ch.file_id] = ch.file_hash
            self._chunk_ids_by_file[fid] = ordered_cids
            self._file_lru[fid] = None
            self._file_lru.move_to_end(fid)
        self._bm25_cache.clear()
        self._corpus_version += 1
        if enforce_lru:
            keep = set(grouped.keys()) | (protected or set())
            self._evict_if_needed_locked(keep)

    def _scroll_qdrant_chunks(self, scroll_filter: Filter | None = None) -> list[IndexedChunk]:
        """从 Qdrant 按过滤条件分页拉取切片负载（不拉向量本体）。"""
        chunks: list[IndexedChunk] = []
        with self._qdrant_lock:
            if not self._collection_exists():
                return chunks
            offset = None
            while True:
                points, offset = self._client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=scroll_filter,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in points:
                    chunk = self._chunk_from_payload(pt.payload or {})
                    if chunk is not None:
                        chunks.append(chunk)
                if offset is None:
                    break
        return chunks

    def _check_qdrant_file_hash(self, file_id: str) -> str | None:
        """O(1) 探测指定 `file_id` 是否已在 Qdrant 落库并返回其 `file_hash`（不拉全量切片）。"""
        if not file_id:
            return None
        q_filter = Filter(must=[FieldCondition(key="file_id", match=MatchValue(value=file_id))])
        with self._qdrant_lock:
            if not self._collection_exists():
                return None
            points, _ = self._client.scroll(
                collection_name=self.collection_name,
                scroll_filter=q_filter,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
        if not points:
            return None
        payload = points[0].payload or {}
        file_hash = str(payload.get("file_hash", ""))
        return file_hash or "__indexed__"

    def _hydrate_file_ids(self, file_ids: list[str] | None) -> None:
        """按需懒加载目标 `file_ids` 到内存并更新 LRU；仅当 `file_ids=None` 时兜底全量加载。"""
        if file_ids is None:
            with self._bm25_lock:
                if self._all_hydrated:
                    return
            loaded = self._scroll_qdrant_chunks(scroll_filter=None)
            with self._bm25_lock:
                self._store_chunks_locked(loaded, enforce_lru=False)
                self._all_hydrated = True
            return

        unique_ids = list(dict.fromkeys(fid for fid in file_ids if fid))
        if not unique_ids:
            return

        with self._bm25_lock:
            missing: list[str] = []
            for fid in unique_ids:
                if fid in self._file_lru:
                    self._file_lru.move_to_end(fid)
                else:
                    missing.append(fid)

        if not missing:
            return

        q_filter = Filter(must=[FieldCondition(key="file_id", match=MatchAny(any=missing))])
        loaded = self._scroll_qdrant_chunks(scroll_filter=q_filter)
        if not loaded:
            return

        with self._bm25_lock:
            self._store_chunks_locked(loaded, protected=set(unique_ids), enforce_lru=True)

    def _hydrate_from_qdrant(self) -> None:
        """Explicit full hydration helper (only invoked on demand for unscoped queries)."""
        self._hydrate_file_ids(None)

    def is_file_indexed(self, file_id: str) -> bool:
        """检查指定文件是否已在内存或 Qdrant 中完成索引。"""
        if not file_id:
            return False
        with self._bm25_lock:
            if file_id in self._indexed_file_hashes:
                return True
        existing_hash = self._check_qdrant_file_hash(file_id)
        if existing_hash is None:
            return False
        if existing_hash != "__indexed__":
            with self._bm25_lock:
                self._indexed_file_hashes[file_id] = existing_hash
        return True

    def delete_files(self, file_ids: list[str], *, delete_parse_cache: bool = True) -> int:
        """彻底删除指定文件的 Qdrant 向量、内存切片、BM25 缓存及可选解析缓存。"""
        target_ids = list(dict.fromkeys(fid.strip() for fid in file_ids if fid and fid.strip()))
        if not target_ids:
            return 0

        file_hashes: set[str] = set()
        with self._bm25_lock:
            for fid in target_ids:
                fh = self._indexed_file_hashes.get(fid)
                if fh:
                    file_hashes.add(fh)

        if delete_parse_cache and self._doc_parser.cache_dir is not None:
            for fid in target_ids:
                if fid not in self._indexed_file_hashes:
                    fh = self._check_qdrant_file_hash(fid)
                    if fh and fh != "__indexed__":
                        file_hashes.add(fh)

        qdrant_deleted = 0
        q_filter = Filter(must=[FieldCondition(key="file_id", match=MatchAny(any=target_ids))])
        with self._qdrant_lock:
            if self._collection_exists():
                qdrant_deleted = int(
                    self._client.count(
                        collection_name=self.collection_name,
                        count_filter=q_filter,
                        exact=True,
                    ).count
                )
                if qdrant_deleted > 0:
                    self._client.delete(
                        collection_name=self.collection_name,
                        points_selector=FilterSelector(filter=q_filter),
                    )

        mem_deleted = 0
        with self._bm25_lock:
            for fid in target_ids:
                mem_deleted += self._evict_file_locked(fid, clear_hash=True)
            self._bm25_cache.clear()
            self._corpus_version += 1
            remaining_mem_hashes = set(self._indexed_file_hashes.values())

        if delete_parse_cache and self._doc_parser.cache_dir is not None and file_hashes:
            cache_dir = self._doc_parser.cache_dir
            if cache_dir.is_dir():
                for fh in file_hashes:
                    if fh in remaining_mem_hashes:
                        continue
                    still_in_qdrant = False
                    with self._qdrant_lock:
                        if self._collection_exists():
                            cnt = self._client.count(
                                collection_name=self.collection_name,
                                count_filter=Filter(
                                    must=[FieldCondition(key="file_hash", match=MatchValue(value=fh))]
                                ),
                                exact=True,
                            ).count
                            still_in_qdrant = cnt > 0
                    if not still_in_qdrant:
                        for cached_path in cache_dir.glob(f"{fh}_*.json"):
                            cached_path.unlink(missing_ok=True)

        return max(qdrant_deleted, mem_deleted)

    @staticmethod
    def _compute_file_hash(file_path: str) -> str:
        p = Path(file_path)
        if not p.is_file():
            return ""
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    # 把上传的文档吃进去 → 切块 → 存内存 & 向量库
    def index_files(self, files: list[FileMeta]) -> int:
        """Parse, chunk, and index uploaded non-tabular documents into BM25 + Qdrant."""
        # 挑出文档类文件
        doc_files = [f for f in files if f.file_type in _DOC_FILE_TYPES]
        new_chunks: list[IndexedChunk] = []
        protected_ids = {f.file_id for f in doc_files}

        for file_meta in doc_files:
            # _compute_file_hash 对文件字节算 SHA-256 取前 16 位作为“指纹”
            file_hash = self._compute_file_hash(file_meta.file_path)
            if not file_hash:
                continue
            # 先查内存指纹，未命中时再以 O(1) 探测 Qdrant，避免冷启动全量拉库也避免重复 Embedding
            with self._bm25_lock:
                known_hash = self._indexed_file_hashes.get(file_meta.file_id)
            if known_hash is None:
                known_hash = self._check_qdrant_file_hash(file_meta.file_id)
                if known_hash and known_hash != "__indexed__":
                    with self._bm25_lock:
                        self._indexed_file_hashes[file_meta.file_id] = known_hash
            if known_hash == file_hash:
                continue  # Already indexed identical file content
            if known_hash is not None:
                # 同一 file_id 内容发生变化时先清理旧切片，避免脏块残留
                self.delete_files([file_meta.file_id], delete_parse_cache=False)

            # 调用注入的 DocumentParser 解析文档（双栏重排、表格转Markdown、跨页表头、杂页过滤与章节追踪）
            parsed_doc = self._doc_parser.parse_file(file_meta)
            self._parsed_docs_by_file_id[file_meta.file_id] = parsed_doc
            if parsed_doc.skipped_pages:
                logger.info(
                    "DocumentParser skipped noise pages for %s: %s",
                    file_meta.filename,
                    parsed_doc.skipped_pages,
                )
            # 调用结构感知分块器：按章节边界硬切 + 表格/图表保护 + 父子块拆分 + 零成本上下文注入
            structured_chunks = self._chunker.chunk_document(parsed_doc)
            # 可选：为跨 >= N 页的超长章节生成离线「主题-页码导览卡」（带磁盘缓存）并同步入库
            if self.enable_section_guides and self._section_guide_llm is not None:
                from deep_research.services.section_guide import build_section_guide_chunks

                guide_chunks = build_section_guide_chunks(
                    structured_chunks,
                    self._section_guide_llm,  # type: ignore[arg-type]
                    min_pages=self.section_guide_min_pages,
                    cache_dir=self._section_guide_cache_dir or self._doc_parser.cache_dir,
                    enable_contextual_prefix=self.enable_contextual_prefix,
                )
                if guide_chunks:
                    structured_chunks.extend(guide_chunks)
                    logger.info(
                        "已为 %s 生成/加载 %d 张超长章节主题-页码导览卡",
                        file_meta.filename,
                        len(guide_chunks),
                    )
            file_chunks: list[IndexedChunk] = []
            for sc in structured_chunks:
                chunk = IndexedChunk(
                    chunk_id=sc.chunk_id,
                    file_id=sc.file_id,
                    filename=sc.filename,
                    page=sc.page,
                    content=sc.content,
                    file_hash=sc.file_hash,
                    parent_id=sc.parent_id,
                    parent_content=sc.parent_content,
                    contextual_text=sc.contextual_text,
                    section_path=sc.section_path,
                    page_role=sc.page_role,
                    chunk_kind=sc.chunk_kind,
                )
                file_chunks.append(chunk)
                new_chunks.append(chunk)
            with self._bm25_lock:
                self._store_chunks_locked(file_chunks, protected=protected_ids, enforce_lru=True)
                self._indexed_file_hashes[file_meta.file_id] = file_hash
        # 向量化写入 Qdrant + 失败降级
        if not new_chunks:
            return 0

        if self.embedding_provider is not None:
            try:
                # 使用带 `[文档|章节|页码]` 前缀的 contextual_text 计算语义向量，显著增强章节定位精度
                texts_to_embed = [c.contextual_text or c.content for c in new_chunks]
                vectors = self.embedding_provider.embed_documents(texts_to_embed)
                if vectors:
                    points = [
                        PointStruct(
                            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c.file_hash}:{c.chunk_id}")),
                            vector=vec,
                            payload={
                                "chunk_id": c.chunk_id,
                                "parent_id": c.parent_id,
                                "file_id": c.file_id,
                                "filename": c.filename,
                                "page": c.page,
                                "content": c.content,
                                "parent_content": c.parent_content,
                                "contextual_text": c.contextual_text,
                                "section_path": c.section_path,
                                "page_role": c.page_role,
                                "chunk_kind": c.chunk_kind,
                                "file_hash": c.file_hash,
                            },
                        )
                        for c, vec in zip(new_chunks, vectors, strict=True)
                    ]
                    with self._qdrant_lock:
                        self._ensure_collection(len(vectors[0]))
                        self._client.upsert(collection_name=self.collection_name, points=points)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Qdrant 向量入库失败（已保留 BM25 降级检索）: %s", exc)
                record_fallback(
                    "rag_vector",
                    from_provider="qdrant",
                    to_provider="bm25",
                    reason=str(exc),
                )

        return len(new_chunks)

    @staticmethod
    def _matches_section(chunk: IndexedChunk, section_filter: str | None) -> bool:
        """按章节名称做大小写不敏感子串过滤（例如传入 'METHOD' 或 '财务分析'）。"""
        if not section_filter:
            return True
        return section_filter.strip().lower() in chunk.section_path.lower()

    _BOILERPLATE_FOOTER_RE = re.compile(
        r"^(?:see\s+(?:the\s+)?accompanying\s+notes\b|"
        r"the\s+accompanying\s+notes\s+are\s+an\s+integral\s+part\b|"
        r"see\s+notes\s+to\s+(?:the\s+)?consolidated\s+financial\s+statements\b)",
        re.IGNORECASE,
    )

    @classmethod
    def _is_boilerplate_footer(cls, text: str) -> bool:
        cleaned = re.sub(r"\s+", " ", (text or "")).strip()
        return bool(cleaned) and len(cleaned) <= 260 and bool(cls._BOILERPLATE_FOOTER_RE.match(cleaned))

    @classmethod
    def _role_kind_weight(cls, chunk: IndexedChunk) -> float:
        """根据页面角色与元素类型给予微调权重：降低脚注、尾注套话与引言致辞抢占核心正文的概率。"""
        if cls._is_boilerplate_footer(chunk.parent_content or chunk.content):
            return 0.35
        if chunk.chunk_kind == "footnote":
            return 0.65
        if chunk.page_role == "front_matter":
            return 0.85
        return 1.0

    def _format_rerank_doc(self, item: IndexedChunk | RetrievedChunk) -> str:
        """为送进 Cross-Encoder 精排的父块拼装极简 `[文档 | 章节 | 页码]` 短头，避免匿名大表因缺公司名吃亏。

        对极短的非表格过渡/标题块（<180 字）不注入短头，避免短块因章节词密度虚高而压过紧邻正文或表格。
        """
        body = (
            (item.parent_content or item.content)
            if isinstance(item, IndexedChunk)
            else item.content
        )
        if not self.enable_contextual_prefix:
            return body
        stripped = body.strip()
        if item.chunk_kind != "table" and len(stripped) < 180:
            return body
        if stripped.startswith(("[文档:", "[章节主题-页码导览卡")):
            return body
        return build_contextual_text(
            content=body,
            filename=item.filename,
            section_path=item.section_path,
            page=item.page,
            chunk_kind=item.chunk_kind,  # type: ignore[arg-type]
        )

    @classmethod
    def _adjust_rerank_score(cls, text: str, score: float) -> float:
        """对纯财报底部套话尾注施加温和后置降权，防止 90 字套话压过同页正式财务主表。"""
        return score * 0.55 if cls._is_boilerplate_footer(text) else score

    def _collapse_to_parents(
        self,
        fused_children: list[tuple[str, float]],
    ) -> list[tuple[IndexedChunk, float]]:
        """父子块聚合去重（Small-to-Big）：把命中同一父块的多个子块折叠为 1 个完整父块。

        规则：
        1. 对每个命中子块先乘上角色/类型权重（body=1.0, front_matter=0.85, footnote=0.65）；
        2. 按 parent_id 去重：保留得分最高的代表子块，若同一父块下有多个子块同时命中，
           则叠加 `0.15 * 后续子块分` 作为多点共振加分，奖励高密度相关段落；
        3. 按聚合后总分降序返回前 `rrf_top_k` 个父块，供下游 Rerank 精排。
        """
        parent_map: dict[str, tuple[IndexedChunk, float]] = {}
        for cid, raw_rrf in fused_children:
            chunk = self._chunks_by_id.get(cid)
            if chunk is None:
                continue
            # 脚注和引言致辞等非正文块的命中分数会被轻微削弱，避免抢占正文段落的 top_k 名额
            weighted_score = raw_rrf * self._role_kind_weight(chunk)
            pkey = chunk.parent_id or chunk.chunk_id
            if pkey not in parent_map:
                parent_map[pkey] = (chunk, weighted_score)
            else:
                best_chunk, acc_score = parent_map[pkey]
                # 同一父块命中多个子块时给予轻微加分，但不会产生重复段落占用 top_k 名额
                parent_map[pkey] = (best_chunk, acc_score + 0.15 * weighted_score)

        ranked_parents = sorted(parent_map.values(), key=lambda pair: pair[1], reverse=True)
        return ranked_parents[: self.rrf_top_k]

    def list_documents(self, file_ids: list[str] | None = None) -> list[DocumentSummary]:
        """汇总文档级轻量名录（用于两级目录导航第 1 步：先选书，再看单文档完整章节目录）。"""
        self._hydrate_file_ids(file_ids)
        grouped: dict[str, dict[str, object]] = {}
        for chunk in self._chunks_by_id.values():
            if file_ids and chunk.file_id not in file_ids:
                continue
            fid = chunk.file_id
            entry = grouped.get(fid)
            if entry is None:
                entry = {
                    "filename": chunk.filename,
                    "pages": set(),
                    "parents": set(),
                    "earliest_page": 999999,
                    "title_candidates": [],  # list[tuple[int, str]]
                    "top_sections": [],  # list[tuple[int, str]]
                    "seen_sections": set(),
                }
                grouped[fid] = entry

            pkey = chunk.parent_id or chunk.chunk_id
            entry["parents"].add(pkey)  # type: ignore[union-attr]
            page_ord = chunk.page if chunk.page is not None else 999999
            if chunk.page is not None:
                entry["pages"].add(chunk.page)  # type: ignore[union-attr]

            # Record top-level heading in earliest page order
            sec = chunk.section_path.strip()
            if sec:
                top_sec = sec.split(" > ")[0].strip()
                seen_secs: set[str] = entry["seen_sections"]  # type: ignore[assignment]
                if top_sec and top_sec.lower() not in seen_secs:
                    seen_secs.add(top_sec.lower())
                    entry["top_sections"].append((page_ord, top_sec))  # type: ignore[union-attr]

            # Collect earliest-page text snippets for title_hint
            if page_ord <= int(entry["earliest_page"]) + 1:  # type: ignore[arg-type]
                if page_ord < int(entry["earliest_page"]):  # type: ignore[arg-type]
                    entry["earliest_page"] = page_ord
                snippet = re.sub(r"[#*\s]+", " ", (chunk.content or "")).strip()
                if snippet and snippet.lower() not in {"table of contents", "contents"}:
                    entry["title_candidates"].append((page_ord, snippet[:140]))  # type: ignore[union-attr]

        summaries: list[DocumentSummary] = []
        for fid in sorted(grouped):
            entry = grouped[fid]
            title_cands: list[tuple[int, str]] = sorted(
                entry["title_candidates"], key=lambda x: x[0]  # type: ignore[arg-type]
            )
            title_hint = title_cands[0][1][:110] if title_cands else str(entry["filename"])
            top_secs_ordered = sorted(
                entry["top_sections"], key=lambda x: (x[0], x[1])  # type: ignore[arg-type]
            )
            summaries.append(
                DocumentSummary(
                    file_id=fid,
                    filename=str(entry["filename"]),
                    title_hint=title_hint,
                    page_count=len(entry["pages"]),  # type: ignore[arg-type]
                    chunk_count=len(entry["parents"]),  # type: ignore[arg-type]
                    top_sections=tuple(sec for _, sec in top_secs_ordered[:5]),
                )
            )
        return summaries

    def list_sections(self, file_ids: list[str] | None = None) -> list[SectionInfo]:
        """汇总多文件章节目录结构（返回 file_id、filename、section_path、首次页码及父块数）。"""
        self._hydrate_file_ids(file_ids)
        # 按 (file_id, filename, section_path) 聚合去重父块集合与首次出现页码
        grouped: dict[tuple[str, str, str], tuple[set[str], int]] = {}
        for chunk in self._chunks_by_id.values():
            if file_ids and chunk.file_id not in file_ids:
                continue
            sec = chunk.section_path.strip()
            if not sec:
                continue
            key = (chunk.file_id, chunk.filename, sec)
            pkey = chunk.parent_id or chunk.chunk_id
            page_ord = chunk.page if chunk.page is not None else 999999
            if key not in grouped:
                grouped[key] = ({pkey}, page_ord)
            else:
                parent_set, min_page = grouped[key]
                parent_set.add(pkey)
                if page_ord < min_page:
                    grouped[key] = (parent_set, page_ord)

        # 按文件 ID 与首次出现页码排序，还原真实阅读顺序
        ordered = sorted(
            grouped.items(),
            key=lambda item: (item[0][0], item[1][1], item[0][2]),
        )
        return [
            SectionInfo(
                file_id=file_id,
                filename=filename,
                section_path=section_path,
                chunk_count=len(parent_set),
                page_start=min_page if min_page < 999999 else None,
            )
            for (file_id, filename, section_path), (parent_set, min_page) in ordered
        ]

    @staticmethod
    def _natural_id_key(text: str) -> tuple[tuple[int, int | str], ...]:
        parts = re.split(r"(\d+)", text)
        return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts if p)

    def read_section(
        self,
        file_id: str,
        section_filter: str,
        max_chunks: int = 8,
    ) -> list[RetrievedChunk]:
        """按章节关键词连续读取目标文档的去重父块（按自然页码顺序返回）。"""
        sec_q = section_filter.strip().lower()
        if not file_id or not sec_q:
            return []
        self._hydrate_file_ids([file_id])

        matched_parents: dict[str, IndexedChunk] = {}
        for chunk in self._chunks_by_id.values():
            if chunk.file_id != file_id:
                continue
            if sec_q in chunk.section_path.lower():
                pkey = chunk.parent_id or chunk.chunk_id
                matched_parents.setdefault(pkey, chunk)

        # Fallback: token-overlap match if punctuation/numbering differs (e.g. "Item 3 Legal" vs "ITEM 3. LEGAL")
        if not matched_parents:
            q_tokens = {t for t in tokenize_zh_en(sec_q) if len(t) >= 2 or t.isdigit()}
            if q_tokens:
                for chunk in self._chunks_by_id.values():
                    if chunk.file_id != file_id or not chunk.section_path:
                        continue
                    s_tokens = set(tokenize_zh_en(chunk.section_path))
                    if q_tokens and len(q_tokens & s_tokens) / len(q_tokens) >= 0.6:
                        pkey = chunk.parent_id or chunk.chunk_id
                        matched_parents.setdefault(pkey, chunk)

        ordered = sorted(
            matched_parents.items(),
            key=lambda kv: (
                kv[1].page if kv[1].page is not None else 999999,
                self._natural_id_key(kv[0]),
            ),
        )
        return [self._to_retrieved_chunk(ch, score=0.5) for _, ch in ordered[:max_chunks]]

    def read_pages(
        self,
        file_id: str,
        start_page: int,
        end_page: int | None = None,
        max_chunks: int = 8,
    ) -> list[RetrievedChunk]:
        """按页码范围连续读取目标文档的去重父块（单次最多跨 5 页，防止上下文溢出）。"""
        if not file_id or start_page is None:
            return []
        self._hydrate_file_ids([file_id])
        end_p = start_page if end_page is None else end_page
        lo = max(1, min(int(start_page), int(end_p)))
        hi = min(lo + 4, max(int(start_page), int(end_p)))

        matched_parents: dict[str, IndexedChunk] = {}
        for chunk in self._chunks_by_id.values():
            if chunk.file_id != file_id or chunk.page is None:
                continue
            if lo <= chunk.page <= hi:
                pkey = chunk.parent_id or chunk.chunk_id
                matched_parents.setdefault(pkey, chunk)

        ordered = sorted(
            matched_parents.items(),
            key=lambda kv: (
                kv[1].page if kv[1].page is not None else 999999,
                self._natural_id_key(kv[0]),
            ),
        )
        return [self._to_retrieved_chunk(ch, score=0.5) for _, ch in ordered[:max_chunks]]

    @staticmethod
    def _to_retrieved_chunk(chunk: IndexedChunk, score: float) -> RetrievedChunk:
        """将内部 IndexedChunk 包装为对外展示的 RetrievedChunk（自动返回完整父块原文与完整溯源元数据）。"""
        return RetrievedChunk(
            chunk_id=chunk.parent_id or chunk.chunk_id,
            file_id=chunk.file_id,
            filename=chunk.filename,
            page=chunk.page,
            content=chunk.parent_content or chunk.content,
            score=score,
            section_path=chunk.section_path,
            page_role=chunk.page_role,
            chunk_kind=chunk.chunk_kind,
        )

    def _get_chunk_tokens(self, chunk: IndexedChunk) -> list[str]:
        """Lazily tokenize and cache tokens per chunk_id to avoid repeated jieba overhead."""
        cached = self._tokens_by_id.get(chunk.chunk_id)
        if cached is not None:
            return cached
        toks = tokenize_zh_en(chunk.contextual_text or chunk.content)
        self._tokens_by_id[chunk.chunk_id] = toks
        return toks

    def _bm25_search(
        self,
        query: str,
        file_ids: list[str] | None,
        top_k: int,
        section_filter: str | None = None,
    ) -> list[str]:
        self._hydrate_file_ids(file_ids)
        query_tokens = tokenize_zh_en(query)
        file_key = tuple(sorted(set(file_ids))) if file_ids else None
        sec_key = section_filter.strip().lower() if section_filter else ""

        with self._bm25_lock:
            cache_key = (file_key, sec_key, self._corpus_version)
            cached_entry = self._bm25_cache.get(cache_key)
            if cached_entry is not None:
                candidates, tokenized_corpus, bm25 = cached_entry
            else:
                # 做一个初始过滤：按 file_ids 和可选的章节过滤器（section_filter）圈定候选子块
                file_set = set(file_key) if file_key is not None else None
                candidates = [
                    c
                    for c in self._chunks_by_id.values()
                    if (file_set is None or c.file_id in file_set)
                    and self._matches_section(c, section_filter)
                ]
                if not candidates:
                    return []
                # 对带章节上下文前缀的 contextual_text 分词，让章节名也能直接参与 BM25 关键词匹配
                tokenized_corpus = [self._get_chunk_tokens(c) for c in candidates]
                bm25 = BM25Okapi(tokenized_corpus)
                # Keep cache bounded so arbitrary section_filters cannot grow memory indefinitely
                if len(self._bm25_cache) >= 64:
                    self._bm25_cache.clear()
                self._bm25_cache[cache_key] = (candidates, tokenized_corpus, bm25)

        if not query_tokens:
            return [c.chunk_id for c in candidates[:top_k]]

        scores = [float(s) for s in bm25.get_scores(query_tokens)]

        # 修正 rank_bm25 小语料边界缺陷：当候选集极小（如章节过滤后仅剩 1~2 块）时，
        # BM25Okapi 的 log((N - n + 0.5) / (n + 0.5)) 会退化为 <= 0 导致全 0 分。
        # 此时平滑回退为精确词元重合度打分（严格要求至少命中 1 个查询词）。
        if max(scores, default=0.0) <= 0.0:
            q_set = set(query_tokens)
            overlap_scores: list[float] = []
            for doc_tokens in tokenized_corpus:
                doc_set = set(doc_tokens)
                unique_hits = len(q_set & doc_set)
                if unique_hits == 0:
                    overlap_scores.append(0.0)
                else:
                    tf_hits = sum(doc_tokens.count(t) for t in q_set)
                    overlap_scores.append(unique_hits / len(q_set) + 0.05 * tf_hits)
            scores = overlap_scores

        ranked_indices = sorted(
            range(len(candidates)),
            key=lambda i: scores[i],
            reverse=True,
        )
        return [candidates[i].chunk_id for i in ranked_indices[:top_k] if scores[i] > 0]

    def _vector_search(
        self,
        query: str,
        file_ids: list[str] | None,
        top_k: int,
        section_filter: str | None = None,
    ) -> list[str]:
        if self.embedding_provider is None:
            return []
        with self._qdrant_lock:
            exists = self._collection_exists()
        if not exists:
            return []
        self._hydrate_file_ids(file_ids)
        try:
            q_vec = self.embedding_provider.embed_query(query)
            q_filter = (
                Filter(
                    must=[FieldCondition(key="file_id", match=MatchAny(any=list(file_ids)))]
                )
                if file_ids
                else None
            )
            # 当指定章节子串过滤时，先适当放大 Qdrant 召回条数，再在内存侧做精确子串过滤
            fetch_limit = top_k * 3 if section_filter else top_k
            with self._qdrant_lock:
                response = self._client.query_points(
                    collection_name=self.collection_name,
                    query=q_vec,
                    query_filter=q_filter,
                    limit=fetch_limit,
                    with_payload=True,
                )
            ids: list[str] = []
            for pt in response.points:
                payload = pt.payload or {}
                cid = str(payload.get("chunk_id", ""))
                chunk = self._chunks_by_id.get(cid)
                if chunk is not None and self._matches_section(chunk, section_filter):
                    ids.append(cid)
                    if len(ids) >= top_k:
                        break
            return ids
        except Exception as exc:  # noqa: BLE001
            logger.warning("Qdrant 向量检索失败，自动回退至 BM25 召回: %s", exc)
            return []

    def _retrieve_once(
        self,
        query: str,
        file_ids: list[str] | None,
        target_k: int,
        section_filter: str | None,
        force_rerank_single: bool = False,
    ) -> tuple[list[RetrievedChunk], bool]:
        """执行单轮双路子块召回 -> RRF -> 父块折叠 -> 可选精排，返回 `(结果列表, 是否经过精排)`。"""
        self._hydrate_file_ids(file_ids)
        # 1. 双路检索均在细粒度【子块】上进行，保证精准命中关键句
        bm25_ids = (
            self._bm25_search(
                query,
                file_ids=file_ids,
                top_k=self.bm25_top_k,
                section_filter=section_filter,
            )
            if self.enable_bm25
            else []
        )
        vector_ids = (
            self._vector_search(
                query,
                file_ids=file_ids,
                top_k=self.vector_top_k,
                section_filter=section_filter,
            )
            if self.enable_vector
            else []
        )

        ranked_lists = [lst for lst in (bm25_ids, vector_ids) if lst]
        if not ranked_lists:
            # 当指定章节过滤且两路都零命中时，返回空列表以便外层软降级逻辑决定是否全库补齐
            if section_filter:
                return [], False
            # 无章节过滤时的兜底分支：按父块去重返回前 target_k 块
            seen_parents: set[str] = set()
            fallback_results: list[RetrievedChunk] = []
            for c in self._chunks_by_id.values():
                if file_ids and c.file_id not in file_ids:
                    continue
                pkey = c.parent_id or c.chunk_id
                if pkey in seen_parents:
                    continue
                seen_parents.add(pkey)
                fallback_results.append(self._to_retrieved_chunk(c, score=0.0))
                if len(fallback_results) >= target_k:
                    break
            return fallback_results, False

        # 2. RRF 倒数排名融合两路子块榜单
        fused_children = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k)
        # 3. 角色/脚注加权 + 父子块折叠去重（Small-to-Big：由小块定位升级为大块阅读）
        parent_candidates = self._collapse_to_parents(fused_children)

        # 4. 可选 Cross-Encoder 精排：把完整【父块原文】交给百炼 gte-rerank 逐字精读打分
        min_for_rerank = 1 if force_rerank_single else 2
        if self.enable_rerank and self.reranker is not None and len(parent_candidates) >= min_for_rerank:
            try:
                # 4.1. 调用百炼 Rerank API 对带 `[文档 | 章节]` 短头的父块原文进行精排
                reranked = self.reranker.rerank(
                    query=query,
                    documents=[self._format_rerank_doc(c) for c, _ in parent_candidates],
                    top_n=len(parent_candidates),
                )
                if reranked:
                    scored = [
                        self._to_retrieved_chunk(
                            parent_candidates[idx][0],
                            score=self._adjust_rerank_score(
                                parent_candidates[idx][0].parent_content or parent_candidates[idx][0].content,
                                score,
                            ),
                        )
                        for idx, score in reranked
                        if 0 <= idx < len(parent_candidates)
                    ]
                    scored.sort(key=lambda ch: ch.score, reverse=True)
                    return scored[:target_k], True
            except Exception as exc:  # noqa: BLE001
                logger.warning("阿里云百炼 Rerank 调用失败，自动回退至 RRF 融合排序: %s", exc)

        # 5. 未开启 Rerank 或 Rerank 失败时，直接返回父块聚合排序的前 target_k 条
        return (
            [
                self._to_retrieved_chunk(chunk, score=parent_score)
                for chunk, parent_score in parent_candidates[:target_k]
            ],
            False,
        )

    def _needs_section_backfill(
        self,
        section_hits: list[RetrievedChunk],
        target_k: int,
        used_rerank: bool,
    ) -> bool:
        """判断章节过滤结果是否需要触发全库软降级补齐（同时考量【召回数量】与【最高相关性得分】）。"""
        if not section_hits:
            return True
        # 条件 A：召回数量不足（例如某小节只返回了 1~2 块可视化描述，未满 target_k）
        if len(section_hits) < target_k:
            return True
        # 条件 B：最高相关性得分偏低（说明指定章节虽有块返回，但并未真正切中问题核心）
        best_score = max(h.score for h in section_hits)
        if used_rerank:
            return best_score < self.section_min_rerank_score
        # 未开启 Rerank 时使用 RRF 弱命中阈值（约等于单路排在第 8 名之后的得分）
        weak_rrf_threshold = 1.0 / (self.rrf_k + 8)
        return best_score < weak_rrf_threshold

    # 拿用户问题去库里做双路子块召回 -> RRF 融合 -> 父块折叠去重 -> Rerank 精排，返回完整父块原文给大模型
    def retrieve(
        self,
        query: str,
        file_ids: list[str] | None = None,
        top_k: int = 5,
        section_filter: str | None = None,
        allow_section_backfill: bool = False,
    ) -> list[RetrievedChunk]:
        """Run dual-arm child retrieval (BM25 + Qdrant) -> RRF -> Parent Collapse -> DashScope Rerank.

        当 `section_filter` 非空且 `allow_section_backfill=True` 时，若章节内召回数量不足或最高相关性
        偏低，会自动执行全库补齐并与章节结果统一去重/重排，避免重要证据被分散在附录或其他章节时漏召回。
        """
        target_k = top_k or self.final_top_k
        # 第一次：章节检索	筛选章节内的证据，并判断章节检索是否可靠
        section_hits, used_rerank = self._retrieve_once(
            query=query,
            file_ids=file_ids,
            target_k=target_k,
            section_filter=section_filter,
            force_rerank_single=bool(section_filter and allow_section_backfill),
        )

        # 未开启章节过滤、未开启软降级补齐、或章节内已召回充足且高相关结果 -> 直接返回
        if not section_filter or not allow_section_backfill:
            return section_hits
        if not self._needs_section_backfill(section_hits, target_k, used_rerank):
            return section_hits

        logger.info(
            "章节过滤 '%s' 触发全库软降级补齐（原召回 %d 条，最高分 %.3f）",
            section_filter,
            len(section_hits),
            max((h.score for h in section_hits), default=0.0),
        )
        # 去掉 section_filter 在目标文件范围内全库补召回
        # 第二次：全文件检索	从不限制章节的检索结果中筛选相关证据
        global_hits, _ = self._retrieve_once(
            query=query,
            file_ids=file_ids,
            target_k=target_k,
            section_filter=None,
        )

        # 将章节检索（section_hits）和全文件检索（global_hits）的结果进行合并、去重，并且对于重复的 Chunk，保留相关性分数更高的那个
        merged_by_id: dict[str, RetrievedChunk] = {}
        for h in (*section_hits, *global_hits):
            if h.chunk_id not in merged_by_id or h.score > merged_by_id[h.chunk_id].score:
                merged_by_id[h.chunk_id] = h
        merged_list = list(merged_by_id.values())

        # 若开启了 Rerank，把合并后的候选池统一用同一把尺子（Cross-Encoder）重排，确保最相关证据胜出
        if self.enable_rerank and self.reranker is not None and len(merged_list) > 1:
            try:
                # 第三次：合并后检索	让两路证据统一竞争，选出最终 Top-K
                reranked = self.reranker.rerank(
                    query=query,
                    documents=[self._format_rerank_doc(c) for c in merged_list],
                    top_n=len(merged_list),
                )
                if reranked:
                    scored = [
                        RetrievedChunk(
                            chunk_id=merged_list[idx].chunk_id,
                            file_id=merged_list[idx].file_id,
                            filename=merged_list[idx].filename,
                            page=merged_list[idx].page,
                            content=merged_list[idx].content,
                            score=self._adjust_rerank_score(merged_list[idx].content, score),
                            section_path=merged_list[idx].section_path,
                            page_role=merged_list[idx].page_role,
                            chunk_kind=merged_list[idx].chunk_kind,
                        )
                        for idx, score in reranked
                        if 0 <= idx < len(merged_list)
                    ]
                    scored.sort(key=lambda ch: ch.score, reverse=True)
                    return scored[:target_k]
            except Exception as exc:  # noqa: BLE001
                logger.warning("全库补齐合并 Rerank 失败，按已有得分降序返回: %s", exc)

        merged_list.sort(key=lambda c: c.score, reverse=True)
        return merged_list[:target_k]

    def rerank_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], bool]:
        """用原始问题对多查询/多跳融合后的父块候选池做终局 Cross-Encoder 统一精排。

        返回 `(排序后父块列表, 是否经过真实 Cross-Encoder 精排)`。
        """
        if not chunks:
            return [], False
        target_k = top_k or len(chunks)
        if not self.enable_rerank or self.reranker is None or len(chunks) <= 1:
            return chunks[:target_k], False

        try:
            reranked = self.reranker.rerank(
                query=query,
                documents=[self._format_rerank_doc(c) for c in chunks],
                top_n=len(chunks),
            )
            if reranked:
                scored = [
                    RetrievedChunk(
                        chunk_id=chunks[idx].chunk_id,
                        file_id=chunks[idx].file_id,
                        filename=chunks[idx].filename,
                        page=chunks[idx].page,
                        content=chunks[idx].content,
                        score=self._adjust_rerank_score(chunks[idx].content, score),
                        section_path=chunks[idx].section_path,
                        page_role=chunks[idx].page_role,
                        chunk_kind=chunks[idx].chunk_kind,
                    )
                    for idx, score in reranked
                    if 0 <= idx < len(chunks)
                ]
                scored.sort(key=lambda ch: ch.score, reverse=True)
                return scored[:target_k], True
        except Exception as exc:  # noqa: BLE001
            logger.warning("终局多查询合并 Rerank 失败，保持 RRF 融合顺序: %s", exc)

        return chunks[:target_k], False

    def close(self) -> None:
        try:
            self._client.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error closing Qdrant client: %s", exc)


def create_rag_service(settings: AppSettings) -> RAGService:
    """Factory wiring Qdrant + jieba BM25 + Alibaba Cloud Bailian Embedding/Rerank."""
    cfg = settings.rag
    if cfg.mode == "stub":
        return StubRAGService()

    api_key = settings.env.dashscope_api_key.strip()
    has_valid_key = bool(api_key) and api_key != "your_dashscope_api_key_here"

    embedding: EmbeddingProvider | None = None
    reranker: RerankerProvider | None = None
    vision_parser: DashScopeVisionParser | None = None

    if has_valid_key:
        embedding = DashScopeEmbeddingProvider(
            api_key=api_key,
            base_url=settings.env.dashscope_embedding_base_url,
            model=settings.env.dashscope_embedding_model,
            timeout_seconds=cfg.timeout_seconds,
        )
        if cfg.enable_rerank:
            reranker = DashScopeReranker(
                api_key=api_key,
                model=settings.env.dashscope_rerank_model,
                timeout_seconds=cfg.timeout_seconds,
            )
        if cfg.enable_vision_parser:
            vision_parser = DashScopeVisionParser(
                api_key=api_key,
                base_url=settings.env.dashscope_embedding_base_url,
                model=settings.env.dashscope_vision_model,
                timeout_seconds=max(cfg.timeout_seconds, 45),
            )
    else:
        logger.warning(
            "未检测到有效 DASHSCOPE_API_KEY，HybridRAG 将暂以纯 jieba BM25 模式运行；"
            "在 .env 填入阿里云百炼 Key 后自动开启 Qdrant 向量 + gte-rerank 全量混合检索。"
        )

    doc_parser = DocumentParser(
        vision_provider=vision_parser,
        enable_advanced_pdf=cfg.enable_advanced_pdf_parser,
        enable_vision=cfg.enable_vision_parser,
        vision_max_calls_per_doc=cfg.vision_max_calls_per_doc,
        skip_page_roles=cfg.skip_page_roles,
        cache_dir=cfg.parsed_cache_dir or None,
    )

    chunker = StructureAwareChunker(
        parent_chunk_size=cfg.parent_chunk_size,
        child_chunk_size=cfg.child_chunk_size,
        child_chunk_overlap=cfg.child_chunk_overlap,
        max_table_chunk_size=cfg.max_table_chunk_size,
        enable_parent_child=cfg.enable_parent_child,
        enable_contextual_prefix=cfg.enable_contextual_prefix,
    )

    section_guide_llm = None
    if cfg.enable_section_guides:
        try:
            from deep_research.core.llm import LLMFactory

            section_guide_llm = LLMFactory(settings).get_fast_llm()
        except Exception as exc:  # noqa: BLE001
            logger.warning("初始化章节导览卡模型失败，已跳过导览卡生成: %s", exc)

    return HybridRAGService(
        qdrant_path=cfg.qdrant_path,
        collection_name=cfg.collection_name,
        embedding_provider=embedding,
        reranker=reranker,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        parent_chunk_size=cfg.parent_chunk_size,
        child_chunk_size=cfg.child_chunk_size,
        child_chunk_overlap=cfg.child_chunk_overlap,
        max_table_chunk_size=cfg.max_table_chunk_size,
        enable_parent_child=cfg.enable_parent_child,
        enable_contextual_prefix=cfg.enable_contextual_prefix,
        bm25_top_k=cfg.bm25_top_k,
        vector_top_k=cfg.vector_top_k,
        rrf_k=cfg.rrf_k,
        rrf_top_k=cfg.rrf_top_k,
        final_top_k=cfg.final_top_k,
        section_min_rerank_score=cfg.section_min_rerank_score,
        doc_parser=doc_parser,
        chunker=chunker,
        max_cached_files=cfg.max_cached_files,
        enable_section_guides=cfg.enable_section_guides,
        section_guide_min_pages=cfg.section_guide_min_pages,
        section_guide_llm=section_guide_llm,
        section_guide_cache_dir=cfg.parsed_cache_dir or None,
    )
