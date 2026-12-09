"""Query 侧优化（多文件目录、章节软降级补齐、迭代多跳追查）与强溯源 Distill 单元测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from deep_research.core.config import AppSettings
from deep_research.core.schemas import (
    FileMeta,
    RAGClaimDraft,
    RAGClaimReview,
    RAGClaimVerificationOutput,
    RAGDistillOutput,
    RAGEvidenceCheckOutput,
    RAGQueryRewriteOutput,
    RAGSubQuery,
    SubTask,
)
from deep_research.graph.subgraphs.rag_researcher import build_rag_researcher_subgraph
from deep_research.services.doc_parser import DocumentParser
from deep_research.services.interfaces import RetrievedChunk, ServiceContainer
from deep_research.services.rag import HybridRAGService, fuse_multi_query_results
from deep_research.services.stubs import StubCodeSandboxService, StubSearchService


def test_list_sections_supports_multiple_files_and_counts_parent_chunks(tmp_path: Path) -> None:
    """验证 list_sections 支持多文件，准确返回 file_id、filename、section_path 与父块数 chunk_count。"""
    p1 = tmp_path / "paper_a.md"
    p1.write_text(
        "# III. METHOD\n\n"
        + ("Stage-aware attribution method details. " * 15)
        + "\n\n## B. Temporal Attribution\n\n"
        + "Temporal attention alignment across frames.\n\n"
        + "# IV. EXPERIMENTS\n\n"
        + "Precision improved by 34.58% on R2R.\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "paper_b.md"
    p2.write_text("# 1. Financial Overview\n\nAnnual revenue grew 25% YoY.\n", encoding="utf-8")

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        parent_chunk_size=400,
        child_chunk_size=180,
        doc_parser=DocumentParser(cache_dir=None),
    )
    rag.index_files(
        [
            FileMeta(file_id="paper_001", filename="paper_a.md", file_type="markdown", file_path=str(p1)),
            FileMeta(file_id="paper_002", filename="paper_b.md", file_type="markdown", file_path=str(p2)),
        ]
    )

    all_sections = rag.list_sections()
    by_key = {(s.file_id, s.section_path): s for s in all_sections}

    assert ("paper_001", "III. METHOD") in by_key
    assert by_key[("paper_001", "III. METHOD")].chunk_count >= 1
    assert by_key[("paper_001", "III. METHOD")].filename == "paper_a.md"
    assert ("paper_001", "III. METHOD > B. Temporal Attribution") in by_key
    assert ("paper_001", "IV. EXPERIMENTS") in by_key
    assert ("paper_002", "1. Financial Overview") in by_key

    # 限定单文件过滤时只返回该文件的章节
    only_p2 = rag.list_sections(file_ids=["paper_002"])
    assert len(only_p2) == 1
    assert only_p2[0].file_id == "paper_002"


class _RealWorldScoringReranker:
    """模拟精排器：给仅含可视化图注的真机小节打低分（0.22），给附录/实验里的定量真机数据打高分（0.94）。"""

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            if "86.7%" in doc or "success rate" in doc.lower():
                scored.append((idx, 0.94))
            elif "qualitative visualization" in doc.lower():
                scored.append((idx, 0.22))
            else:
                scored.append((idx, 0.35))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n]


def test_section_filter_soft_backfill_triggers_on_low_count_and_low_relevance(tmp_path: Path) -> None:
    """验证章节过滤在【召回数量不足】或【相关性低于阈值】时自动全库补齐，避免漏掉附录/其他章节的定量数据。"""
    doc_path = tmp_path / "vln_robot.md"
    doc_path.write_text(
        "# V. Real-World Evaluation\n\n"
        "In real-world robot tests on Unitree G1, we only present qualitative visualization overlays.\n\n"
        "Another qualitative visualization snapshot on Unitree G1 shows smooth heatmaps.\n\n"
        "# Appendix A. Supplementary Real-World Quantitative Results\n\n"
        "Quantitative real-world Unitree G1 robot evaluation achieved 86.7% navigation success rate "
        "across 15 indoor trials.\n",
        encoding="utf-8",
    )

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        reranker=_RealWorldScoringReranker(),
        section_min_rerank_score=0.45,
        parent_chunk_size=120,  # 让 Real-World 切出 2 个独立父块，专门测试“数量够了但相关性低于 0.45”
        child_chunk_size=120,
        doc_parser=DocumentParser(cache_dir=None),
    )
    rag.index_files(
        [
            FileMeta(
                file_id="robot_paper",
                filename="vln_robot.md",
                file_type="markdown",
                file_path=str(doc_path),
            )
        ]
    )

    # 1. 硬过滤（allow_section_backfill=False）只返回 Real-World 章节
    strict_hits = rag.retrieve(
        "real-world Unitree G1 quantitative results",
        section_filter="V. Real-World",
        top_k=2,
        allow_section_backfill=False,
    )
    assert strict_hits
    assert all("V. Real-World" in h.section_path for h in strict_hits)
    assert all("86.7%" not in h.content for h in strict_hits)

    # 2. 开启软降级补齐（allow_section_backfill=True）：因最高精排分 0.22 < 0.45，自动全库补齐并把附录里的 86.7% 排到第 1！
    soft_hits = rag.retrieve(
        "real-world Unitree G1 quantitative results",
        section_filter="V. Real-World",
        top_k=2,
        allow_section_backfill=True,
    )
    assert soft_hits
    assert "86.7%" in soft_hits[0].content
    assert "Appendix A" in soft_hits[0].section_path
    assert soft_hits[0].score == 0.94


def test_fuse_multi_query_results_deduplicates_and_tracks_best_source_query() -> None:
    """验证跨查询 RRF 融合去重并保留最佳召回查询词 source_query。"""
    c_shared = RetrievedChunk(
        chunk_id="p1_par1", file_id="f1", filename="a.pdf", page=2, content="shared", score=0.70
    )
    c_shared_better = RetrievedChunk(
        chunk_id="p1_par1", file_id="f1", filename="a.pdf", page=2, content="shared", score=0.95
    )
    c_only_q1 = RetrievedChunk(
        chunk_id="p1_par2", file_id="f1", filename="a.pdf", page=3, content="q1", score=0.80
    )

    fused = fuse_multi_query_results(
        [
            ("query_one", [c_only_q1, c_shared]),
            ("query_two", [c_shared_better]),
        ],
        top_k=5,
    )
    assert len(fused) == 2
    assert fused[0][0].chunk_id == "p1_par1"  # 双查询共同命中排第 1
    assert fused[0][1] == "query_two"         # 记录得分更高的那条 source_query
    assert fused[0][0].score == 0.95


class _MultiHopScriptedLLM:
    """模拟迭代多跳 LLM：第 1 轮查真机节发现只有可视化 + 实体 Unitree G1，第 2 轮追查定量指标，最后严格提炼并混入 1 条伪造 chunk_id 测防幻觉。"""

    def __init__(self) -> None:
        self.rewrite_calls = 0
        self.eval_calls = 0
        self.distill_calls = 0
        self.captured_chunk_ids: list[str] = []

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        llm = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                user_msg = messages[-1][1]

                if schema is RAGQueryRewriteOutput:
                    llm.rewrite_calls += 1
                    assert "paper_vln" in user_msg
                    return RAGQueryRewriteOutput(
                        sub_queries=[
                            RAGSubQuery(
                                query="real-world robot evaluation visualization",
                                target_file_ids=["paper_vln"],
                                section_filter="V. Real-World",
                            )
                        ],
                        reasoning="先定位真机评估章节",
                    )

                if schema is RAGEvidenceCheckOutput:
                    llm.eval_calls += 1
                    # 首轮只看到可视化描述，未见 86.7% 指标 -> 触发第 2 轮追查 Unitree G1 定量结果！
                    if "86.7%" not in user_msg:
                        return RAGEvidenceCheckOutput(
                            is_sufficient=False,
                            missing_aspects=["缺少 Unitree G1 真机定量成功率指标"],
                            followup_queries=[
                                RAGSubQuery(
                                    query="Unitree G1 quantitative navigation success rate",
                                    target_file_ids=["paper_vln"],
                                    section_filter="V. Real-World",  # 代码应自动强制放开为 None
                                )
                            ],
                        )
                    return RAGEvidenceCheckOutput(is_sufficient=True)

                if schema is RAGDistillOutput:
                    llm.distill_calls += 1
                    import re

                    real_ids = re.findall(r"\[chunk_id=([^\s|\]]+)", user_msg)
                    llm.captured_chunk_ids = real_ids
                    # 找出包含 86.7% 的真实 chunk_id
                    target_cid = real_ids[0]
                    for block in user_msg.split("[chunk_id=")[1:]:
                        cid = block.split(" ")[0].strip()
                        if "86.7%" in block:
                            target_cid = cid
                            break
                    return RAGDistillOutput(
                        claims=[
                            RAGClaimDraft(
                                claim="在 15 次室内真机测试中，Unitree G1 达到了 86.7% 的导航成功率。",
                                evidence_text="Quantitative Unitree G1 deployment achieved 86.7% success rate across 15 indoor trials.",
                                chunk_id=target_cid,
                            ),
                            # 故意混入 1 条伪造 chunk_id，验证代码侧防幻觉拦截！
                            RAGClaimDraft(
                                claim="幻觉结论：模型速度提升了 100 倍。",
                                evidence_text="fabricated quote",
                                chunk_id="hallucinated_chunk_999",
                            ),
                        ],
                        key_findings="Unitree G1 室内真机导航成功率达到 86.7%（15 次测试）。",
                        status="found",
                    )

                if schema is RAGClaimVerificationOutput:
                    assert "86.7% success rate" in user_msg
                    return RAGClaimVerificationOutput(
                        reviews=[RAGClaimReview(claim_index=0, verdict="supported")]
                    )

                raise AssertionError(f"Unexpected schema: {schema}")

        return _Runner()


def test_rag_researcher_iterative_multihop_and_grounded_distill(tmp_path: Path) -> None:
    """端到端验证迭代多跳子图 + 强溯源 GroundedClaim（claim 与 evidence_text 分离 + 防幻觉丢弃伪造 chunk_id）。"""
    md_path = tmp_path / "vln_multihop.md"
    md_path.write_text(
        "# V. Real-World Visualization\n\n"
        "We deploy our diagnostic overlay on a Unitree G1 humanoid robot for qualitative visualization.\n\n"
        "# Appendix B. Quantitative Hardware Trials\n\n"
        "Quantitative Unitree G1 deployment achieved 86.7% success rate across 15 indoor trials.\n",
        encoding="utf-8",
    )

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        doc_parser=DocumentParser(cache_dir=None),
    )
    rag.index_files(
        [
            FileMeta(
                file_id="paper_vln",
                filename="vln_multihop.md",
                file_type="markdown",
                file_path=str(md_path),
            )
        ]
    )

    settings = AppSettings()
    settings.rag.enable_query_rewrite = True
    settings.rag.max_retrieval_hops = 2
    settings.rag.final_top_k = 1  # 让首轮仅聚焦 V. Real-World 1 块，迫使第 2 轮触发迭代追查！

    llm = _MultiHopScriptedLLM()
    services = ServiceContainer(
        settings=settings,
        strong_llm=llm,  # type: ignore[arg-type]
        fast_llm=llm,    # type: ignore[arg-type]
        search=StubSearchService(),
        rag=rag,
        sandbox=StubCodeSandboxService(),
    )

    subgraph = build_rag_researcher_subgraph(services)
    result = subgraph.invoke(
        {
            "task": SubTask(
                task_id="T_VLN",
                section_title="真机实验评估",
                query="真机实验结果怎么样？有哪些定量指标？",
                agent_type="rag",
                target_file_ids=["paper_vln"],
            )
        }
    )

    # 验证确实执行了：改写 1 次 -> 第 1 轮召回 -> 反思发现缺口 -> 第 2 轮追查 -> Distill 1 次
    assert llm.rewrite_calls == 1
    assert llm.eval_calls == 1
    assert llm.distill_calls == 1

    notes = result["research_notes"]
    assert len(notes) == 1
    note = notes[0]
    assert note.status == "partial"  # 伪造声明被丢弃，任务只剩部分已核实结论

    # 伪造 chunk_id 已被拦截丢弃，只保留真实可溯源的 1 条 GroundedClaim
    assert len(note.grounded_claims) == 1
    gc = note.grounded_claims[0]
    assert "86.7%" in gc.claim
    assert "86.7% success rate" in gc.evidence_text
    assert gc.claim != gc.evidence_text  # claim 与 evidence_text 严格分离
    assert gc.file_id == "paper_vln"
    assert gc.chunk_id in llm.captured_chunk_ids
    assert gc.section_path == "Appendix B. Quantitative Hardware Trials"
    assert gc.page_number == 1
    assert "Unitree G1" in gc.source_query
    assert gc.relevance_score is not None


def test_rag_rewrite_receives_all_ten_documents_without_three_doc_truncation(tmp_path: Path) -> None:
    """验证上传 10 份文档时，查询改写与检索基于全部 10 份文档的名录和章节，绝不前置截断为 3 份。"""
    file_metas: list[FileMeta] = []
    for idx in range(1, 11):
        p = tmp_path / f"report_{idx:02d}.md"
        p.write_text(
            f"# Company {idx:02d} Annual Report\n\n"
            f"Company {idx:02d} overview.\n\n"
            f"## Key Metric {idx:02d}\n\n"
            f"Company {idx:02d} special metric value is {idx * 10}%.\n",
            encoding="utf-8",
        )
        file_metas.append(
            FileMeta(
                file_id=f"doc_{idx:02d}",
                filename=f"report_{idx:02d}.md",
                file_type="markdown",
                file_path=str(p),
            )
        )

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        doc_parser=DocumentParser(cache_dir=None),
    )
    rag.index_files(file_metas)

    # 记录每次 rag.retrieve 实际传入的 file_ids，验证每条子查询都检索全部 10 份文档
    captured_retrieve_file_ids: list[list[str] | None] = []
    orig_retrieve = rag.retrieve

    def _spy_retrieve(*args: Any, **kwargs: Any) -> list[RetrievedChunk]:
        captured_retrieve_file_ids.append(kwargs.get("file_ids"))
        return orig_retrieve(*args, **kwargs)

    rag.retrieve = _spy_retrieve  # type: ignore[method-assign]

    captured_rewrite_prompt: list[str] = []

    class _FullCatalogCheckLLM:
        def invoke(self, messages: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
            class _Runner:
                def invoke(self, messages: Any) -> Any:
                    user_msg = messages[-1][1]
                    if schema is RAGQueryRewriteOutput:
                        captured_rewrite_prompt.append(user_msg)
                        # 即使模型误填了 ["doc_01"]，代码也必须忽略该收缩，仍对全部 10 份文档执行检索
                        return RAGQueryRewriteOutput(
                            sub_queries=[
                                RAGSubQuery(
                                    query="Company 10 special metric value",
                                    target_file_ids=["doc_01"],
                                    section_filter=None,
                                )
                            ],
                            reasoning="验证每条子查询均覆盖全部 10 份文档",
                        )
                    if schema is RAGEvidenceCheckOutput:
                        return RAGEvidenceCheckOutput(is_sufficient=True)
                    if schema is RAGDistillOutput:
                        import re

                        real_ids = re.findall(r"\[chunk_id=([^\s|\]]+)", user_msg)
                        target_cid = real_ids[0]
                        for block in user_msg.split("[chunk_id=")[1:]:
                            cid = block.split(" ")[0].strip()
                            if "100%" in block:
                                target_cid = cid
                                break
                        return RAGDistillOutput(
                            claims=[
                                RAGClaimDraft(
                                    claim="Company 10 的指标为 100%。",
                                    evidence_text="Company 10 special metric value is 100%.",
                                    chunk_id=target_cid,
                                )
                            ],
                            key_findings="Company 10 的指标为 100%。",
                            status="found",
                        )
                    if schema is RAGClaimVerificationOutput:
                        return RAGClaimVerificationOutput(
                            reviews=[RAGClaimReview(claim_index=0, verdict="supported")]
                        )
                    raise AssertionError(f"Unexpected schema (no pre-routing LLM expected): {schema}")

            return _Runner()

    settings = AppSettings()
    settings.rag.enable_query_rewrite = True
    settings.rag.max_retrieval_hops = 1
    settings.rag.final_top_k = 5

    llm = _FullCatalogCheckLLM()
    services = ServiceContainer(
        settings=settings,
        strong_llm=llm,  # type: ignore[arg-type]
        fast_llm=llm,    # type: ignore[arg-type]
        search=StubSearchService(),
        rag=rag,
        sandbox=StubCodeSandboxService(),
    )

    all_ids = [fm.file_id for fm in file_metas]
    subgraph = build_rag_researcher_subgraph(services)
    result = subgraph.invoke(
        {
            "task": SubTask(
                task_id="T_10DOCS",
                section_title="多文档综合",
                query="汇总全部 10 份报告，重点查 Company 10 的指标是多少？",
                agent_type="rag",
                target_file_ids=all_ids,
            )
        }
    )

    assert len(captured_rewrite_prompt) == 1
    prompt_text = captured_rewrite_prompt[0]
    # 全部 10 份文档的 ID、文件名和章节信息都必须完整呈现给改写模型
    for idx in range(1, 11):
        assert f"doc_{idx:02d}" in prompt_text
        assert f"report_{idx:02d}.md" in prompt_text
        assert f"Key Metric {idx:02d}" in prompt_text

    # 每一次实际检索都必须覆盖全部 10 份文档，不允许任何子查询被裁剪为单文件子集
    assert captured_retrieve_file_ids
    for fids in captured_retrieve_file_ids:
        assert fids == all_ids

    # 且第 10 份文档的证据能够被正常召回并提炼
    notes = result["research_notes"]
    assert len(notes) == 1
    assert notes[0].status == "found"
    assert any(gc.file_id == "doc_10" and "100%" in gc.evidence_text for gc in notes[0].grounded_claims)


def test_comparison_query_detection_and_file_diversity_cap() -> None:
    """验证跨公司/跨年份对比问句识别与 Top-5 多文档多样性保底逻辑，且不误伤单文档多指标查询。"""
    from deep_research.graph.subgraphs.rag_researcher import (
        _apply_page_diversity_cap,
        looks_like_comparison_query,
    )

    # 单文档多指标查询不应被误判为跨文档对比
    assert not looks_like_comparison_query(
        "根据金山办公2025年年度报告，该公司2025年的营业收入、归母净利润以及经营现金流分别是多少？"
    )
    # 跨公司 / 跨年份对比应准确识别
    assert looks_like_comparison_query(
        "横向对比金山办公、用友网络与科大讯飞三家企业2025年的研发费用与营收水平。"
    )
    assert looks_like_comparison_query(
        "宁德时代2023年至2025年营业收入与归母净利润呈现怎样的变化轨迹？"
    )

    # 模拟 3 份年报进入精排池：f1 占 3 槽、f2 占 2 槽，f3 高相关块排在第 6
    ranked = [
        (RetrievedChunk(chunk_id="c1", file_id="f1", filename="2025.pdf", page=7, content="2025", score=0.90), "q1"),
        (RetrievedChunk(chunk_id="c2", file_id="f2", filename="2024.pdf", page=7, content="2024", score=0.82), "q2"),
        (RetrievedChunk(chunk_id="c3", file_id="f2", filename="2024.pdf", page=124, content="2024b", score=0.81), "q2"),
        (RetrievedChunk(chunk_id="c4", file_id="f1", filename="2025.pdf", page=118, content="2025b", score=0.80), "q1"),
        (RetrievedChunk(chunk_id="c5", file_id="f1", filename="2025.pdf", page=119, content="2025c", score=0.79), "q1"),
        (RetrievedChunk(chunk_id="c6", file_id="f3", filename="2023.pdf", page=9, content="2023", score=0.77), "q3"),
    ]
    diversified = _apply_page_diversity_cap(ranked, top_k=5, max_per_page=2, ensure_file_diversity=True)
    top5_files = {ch.file_id for ch, _ in diversified}
    assert top5_files == {"f1", "f2", "f3"}
    assert [ch.chunk_id for ch, _ in diversified[:3]] == ["c1", "c2", "c6"]

