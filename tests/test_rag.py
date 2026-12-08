"""Unit & integration tests for Hybrid RAG (jieba BM25 + Qdrant + RRF + DashScope clients)."""

from __future__ import annotations

from pathlib import Path

import httpx
from qdrant_client import QdrantClient

from deep_research.core.schemas import FileMeta
from deep_research.services.chunker import split_text_recursive
from deep_research.services.rag import (
    DashScopeEmbeddingProvider,
    DashScopeReranker,
    HybridRAGService,
    reciprocal_rank_fusion,
    tokenize_zh_en,
)


def test_tokenize_zh_en_splits_chinese_and_english_keywords() -> None:
    tokens = tokenize_zh_en("2024年华东区企业SaaS续费率达到97%，代号 Project-Bridge-25！")
    assert "华东" in tokens or "华东区" in tokens
    assert "企业" in tokens and "saas" in tokens
    assert "project-bridge-25" in tokens


def test_chunk_text_respects_boundaries_and_overlap() -> None:
    para = "第一段关于企业SaaS毛利率增长的分析。" * 15 + "\n\n" + "第二段关于数据中台交付成本的复盘。" * 15
    chunks = split_text_recursive(para, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3
    assert all(len(c) <= 260 for c in chunks)


def test_reciprocal_rank_fusion_boosts_dual_hit_documents() -> None:
    bm25_rank = ["c_only_bm25", "c_both", "c_low"]
    vector_rank = ["c_only_vec", "c_both", "c_other"]
    fused = reciprocal_rank_fusion([bm25_rank, vector_rank], k=60)
    assert fused[0][0] == "c_both"  # Appearing in both arms wins over single-arm rank #1


def test_dashscope_embedding_batches_at_ten_items() -> None:
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        batch_sizes.append(len(inputs))
        data = [{"index": i, "embedding": [0.1, 0.2, 0.3, 0.4]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": data})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = DashScopeEmbeddingProvider(api_key="test-key", http_client=client)
    vectors = provider.embed_documents([f"doc {i}" for i in range(25)])

    assert batch_sizes == [10, 10, 5]
    assert len(vectors) == 25


def test_dashscope_reranker_parses_relevance_scores() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 2, "relevance_score": 0.96},
                        {"index": 0, "relevance_score": 0.72},
                    ]
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = DashScopeReranker(api_key="test-key", http_client=client)
    ranked = reranker.rerank("毛利率原因", ["doc0", "doc1", "doc2"], top_n=2)
    assert ranked == [(2, 0.96), (0, 0.72)]


class _FakeSemanticEmbedding:
    """Tiny 3D toy embedder: [saas/profit, delivery/cost, crossborder]."""

    @staticmethod
    def _vec(text: str) -> list[float]:
        return [
            1.0 if any(k in text for k in ("SaaS", "续费", "毛利", "盈利")) else 0.05,
            1.0 if any(k in text for k in ("中台", "交付", "定制", "Bridge")) else 0.05,
            1.0 if any(k in text for k in ("出海", "跨境", "华南")) else 0.05,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


class _KeywordBoostReranker:
    """Deterministic reranker preferring chunks containing 'Project-Bridge-25'."""

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        scored = [
            (i, 0.99 if "Project-Bridge-25" in doc else 0.40) for i, doc in enumerate(documents)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n]


def test_hybrid_rag_end_to_end_with_qdrant_bm25_filtering_and_rerank(tmp_path: Path) -> None:
    doc1 = tmp_path / "annual_report.md"
    doc1.write_text(
        "华东区企业SaaS续费率达到97%，FDE团队将上线周期压缩至11天。\n\n"
        "数据中台定制化交付成本高，2025年将通过标准化连接器 Project-Bridge-25 压缩交付人天30%。",
        encoding="utf-8",
    )
    doc2 = tmp_path / "unrelated_note.md"
    doc2.write_text("食堂菜单：周三提供红烧肉与清炒西兰花。", encoding="utf-8")

    files = [
        FileMeta(
            file_id="doc_1",
            filename=doc1.name,
            file_type="markdown",
            file_path=str(doc1),
        ),
        FileMeta(
            file_id="doc_2",
            filename=doc2.name,
            file_type="markdown",
            file_path=str(doc2),
        ),
    ]

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        embedding_provider=_FakeSemanticEmbedding(),
        reranker=_KeywordBoostReranker(),
        chunk_size=60,
        chunk_overlap=10,
    )
    try:
        indexed_count = rag.index_files(files)
        assert indexed_count >= 3
        # Re-indexing identical content should deduplicate and add 0 new chunks
        assert rag.index_files(files) == 0

        # Retrieve with exact keyword + semantic query filtered strictly to doc_1
        hits = rag.retrieve("Project-Bridge-25 数据中台交付优化", file_ids=["doc_1"], top_k=2)
        assert len(hits) >= 1
        assert all(h.filename == "annual_report.md" for h in hits)
        assert "Project-Bridge-25" in hits[0].content

        # Filtering strictly to doc_2 must never leak doc_1 content
        doc2_hits = rag.retrieve("Project-Bridge-25", file_ids=["doc_2"], top_k=2)
        assert all(h.filename == "unrelated_note.md" for h in doc2_hits)
    finally:
        rag.close()


class _CountingEmbedding(_FakeSemanticEmbedding):
    def __init__(self) -> None:
        self.embed_doc_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_doc_calls += 1
        return super().embed_documents(texts)


def test_lazy_hydration_and_lru_eviction_across_restart(tmp_path: Path) -> None:
    qdrant_dir = tmp_path / "qdrant"
    doc1 = tmp_path / "d1.md"
    doc2 = tmp_path / "d2.md"
    doc3 = tmp_path / "d3.md"
    doc1.write_text("华东区企业SaaS续费率达到97%。", encoding="utf-8")
    doc2.write_text("数据中台交付成本通过 Project-Bridge-25 压缩30%。", encoding="utf-8")
    doc3.write_text("华南跨境出海业务增长迅速。", encoding="utf-8")

    files = [
        FileMeta(file_id="doc_1", filename="d1.md", file_type="markdown", file_path=str(doc1)),
        FileMeta(file_id="doc_2", filename="d2.md", file_type="markdown", file_path=str(doc2)),
        FileMeta(file_id="doc_3", filename="d3.md", file_type="markdown", file_path=str(doc3)),
    ]

    emb1 = _CountingEmbedding()
    rag1 = HybridRAGService(qdrant_path=qdrant_dir, embedding_provider=emb1, enable_rerank=False)
    try:
        assert rag1.index_files(files) >= 3
        assert emb1.embed_doc_calls == 1
    finally:
        rag1.close()

    # Cold start must NOT eagerly load the collection into memory
    emb2 = _CountingEmbedding()
    rag2 = HybridRAGService(
        qdrant_path=qdrant_dir,
        embedding_provider=emb2,
        enable_rerank=False,
        max_cached_files=2,
    )
    try:
        assert len(rag2._chunks_by_id) == 0
        # Re-indexing identical content skips embedding via O(1) Qdrant hash check
        assert rag2.index_files(files) == 0
        assert emb2.embed_doc_calls == 0
        assert len(rag2._chunks_by_id) == 0

        # Scoped retrieval hydrates only requested file_id
        hits1 = rag2.retrieve("SaaS续费率", file_ids=["doc_1"], top_k=2)
        assert hits1 and all(h.file_id == "doc_1" for h in hits1)
        assert list(rag2._file_lru.keys()) == ["doc_1"]

        rag2.retrieve("Project-Bridge-25", file_ids=["doc_2"], top_k=2)
        assert list(rag2._file_lru.keys()) == ["doc_1", "doc_2"]

        # Loading a 3rd file evicts the least-recently-used file (doc_1)
        hits3 = rag2.retrieve("跨境出海", file_ids=["doc_3"], top_k=2)
        assert hits3 and all(h.file_id == "doc_3" for h in hits3)
        assert list(rag2._file_lru.keys()) == ["doc_2", "doc_3"]
        assert all(ch.file_id != "doc_1" for ch in rag2._chunks_by_id.values())

        # Accessing evicted doc_1 again transparently re-hydrates it from Qdrant
        hits1_again = rag2.retrieve("SaaS续费率", file_ids=["doc_1"], top_k=2)
        assert hits1_again and all(h.file_id == "doc_1" for h in hits1_again)
        assert list(rag2._file_lru.keys()) == ["doc_3", "doc_1"]
    finally:
        rag2.close()


def test_delete_files_cleans_qdrant_memory_and_parse_cache(tmp_path: Path) -> None:
    from deep_research.services.doc_parser import DocumentParser

    qdrant_dir = tmp_path / "qdrant"
    cache_dir = tmp_path / "parsed_cache"
    doc1 = tmp_path / "report_a.md"
    doc2 = tmp_path / "report_b.md"
    doc1.write_text("Alpha 财报显示 SaaS 毛利率提升至 78%。", encoding="utf-8")
    doc2.write_text("Beta 财报显示跨境出海收入增长 40%。", encoding="utf-8")

    files = [
        FileMeta(file_id="doc_alpha", filename="report_a.md", file_type="markdown", file_path=str(doc1)),
        FileMeta(file_id="doc_beta", filename="report_b.md", file_type="markdown", file_path=str(doc2)),
    ]

    rag = HybridRAGService(
        qdrant_path=qdrant_dir,
        embedding_provider=_FakeSemanticEmbedding(),
        enable_rerank=False,
        doc_parser=DocumentParser(cache_dir=cache_dir),
    )
    try:
        assert rag.index_files(files) >= 2
        assert rag.is_file_indexed("doc_alpha")
        assert rag.is_file_indexed("doc_beta")
        assert len(list(cache_dir.glob("*.json"))) == 2

        deleted = rag.delete_files(["doc_alpha"])
        assert deleted >= 1
        assert not rag.is_file_indexed("doc_alpha")
        assert rag.is_file_indexed("doc_beta")
        assert all(ch.file_id != "doc_alpha" for ch in rag._chunks_by_id.values())
        assert len(list(cache_dir.glob("*.json"))) == 1
        assert rag.retrieve("Alpha SaaS", file_ids=["doc_alpha"], top_k=2) == []
    finally:
        rag.close()

    # Verify deletion persisted across restart
    rag2 = HybridRAGService(
        qdrant_path=qdrant_dir,
        embedding_provider=_FakeSemanticEmbedding(),
        enable_rerank=False,
        doc_parser=DocumentParser(cache_dir=cache_dir),
    )
    try:
        assert not rag2.is_file_indexed("doc_alpha")
        assert rag2.is_file_indexed("doc_beta")
        assert rag2.retrieve("Alpha SaaS", file_ids=["doc_alpha"], top_k=2) == []
        beta_hits = rag2.retrieve("跨境出海", file_ids=["doc_beta"], top_k=2)
        assert beta_hits and beta_hits[0].file_id == "doc_beta"
    finally:
        rag2.close()
