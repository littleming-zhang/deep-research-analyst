"""Comprehensive unit & integration tests for the RAG quantitative evaluation & ablation engine."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from deep_research.core.schemas import (
    FileMeta,
    RAGEvidenceCheckOutput,
    RAGQueryRewriteOutput,
    RAGSubQuery,
)
from deep_research.eval import (
    AblationRunner,
    CachedEmbeddingProvider,
    CachedRerankerProvider,
    EvalSample,
    EvidenceMatcher,
    GoldEvidence,
    aggregate_by_field,
    aggregate_results,
    compute_bad_case_diff,
    compute_query_metrics,
    render_markdown_report,
    save_report_artifacts,
)
from deep_research.services.interfaces import RetrievedChunk

# ---------------------------------------------------------------------------
# 1. EvidenceMatcher & Deduplicated First-Hit Attribution Tests
# ---------------------------------------------------------------------------


def test_evidence_matcher_handles_tables_page_window_and_wrong_file() -> None:
    matcher = EvidenceMatcher(page_tolerance=1)
    ev = GoldEvidence(
        evidence_id="ev_1",
        file_id="fin_02",
        filename="amd_10k.pdf",
        page_range=[56, 56],
        evidence_text="Cash and cash equivalents $ 4,835 $ 2,535 Short-term investments 1,020 Total assets $ 67,580",
        key_facts=["4,835", "67,580", "Cash and cash equivalents"],
        relevance=2,
    )

    # Markdown-reformatted table chunk within +/-1 page tolerance -> MUST MATCH
    good_chunk = RetrievedChunk(
        chunk_id="c1",
        file_id="fin_02",
        filename="amd_10k.pdf",
        page=57,
        content="| Metric | 2022 | 2021 |\n| --- | --- | --- |\n| Cash and cash equivalents | $4,835 | $2,535 |\n| Total assets | $67,580 | $12,419 |",
    )
    res_good = matcher.match(good_chunk, ev)
    assert res_good.matched is True

    # Wrong file_id -> MUST REJECT even if text is identical
    wrong_file = RetrievedChunk(
        chunk_id="c2",
        file_id="fin_01",
        filename="amex_10k.pdf",
        page=56,
        content=good_chunk.content,
    )
    assert matcher.match(wrong_file, ev).matched is False

    # Page outside tolerance window -> MUST REJECT
    wrong_page = RetrievedChunk(
        chunk_id="c3",
        file_id="fin_02",
        filename="amd_10k.pdf",
        page=60,
        content=good_chunk.content,
    )
    assert matcher.match(wrong_page, ev).matched is False


def test_attribute_hits_prevents_duplicate_chunk_inflation() -> None:
    matcher = EvidenceMatcher()
    ev1 = GoldEvidence(
        evidence_id="ev_1",
        file_id="doc_1",
        evidence_text="Project-Bridge-25 reduced enterprise onboarding delivery days by 30 percent.",
        key_facts=["Project-Bridge-25", "30 percent"],
        relevance=2,
    )
    ev2 = GoldEvidence(
        evidence_id="ev_2",
        file_id="doc_1",
        evidence_text="East China SaaS renewal rate reached a peak of 97% in Q4 2024.",
        key_facts=["97%", "Q4 2024"],
        relevance=1,
    )

    # Rank 1 & Rank 2 BOTH contain ev_1 (simulating overlapping chunks); Rank 3 contains ev_2
    retrieved = [
        RetrievedChunk(chunk_id="c1", file_id="doc_1", filename="d.md", page=1, content=ev1.evidence_text, score=0.95),
        RetrievedChunk(chunk_id="c2", file_id="doc_1", filename="d.md", page=1, content=ev1.evidence_text + " extra", score=0.90),
        RetrievedChunk(chunk_id="c3", file_id="doc_1", filename="d.md", page=2, content=ev2.evidence_text, score=0.80),
    ]
    attr = matcher.attribute_hits(retrieved, [ev1, ev2])

    assert attr.ranks[0].newly_matched_ids == ("ev_1",)
    assert attr.ranks[0].rank_relevance == 2
    # Rank 2 must NOT re-claim ev_1!
    assert attr.ranks[1].newly_matched_ids == ()
    assert attr.ranks[1].duplicate_matched_ids == ("ev_1",)
    assert attr.ranks[1].rank_relevance == 0
    # Rank 3 claims ev_2
    assert attr.ranks[2].newly_matched_ids == ("ev_2",)
    assert attr.ranks[2].rank_relevance == 1


# ---------------------------------------------------------------------------
# 2. Pure-Math Metrics (Hit@K, Recall@K, MRR@K, Graded NDCG@K, Bad-Case Diff)
# ---------------------------------------------------------------------------


def test_ir_metrics_exact_math_and_graded_ndcg() -> None:
    matcher = EvidenceMatcher()
    ev_core = GoldEvidence(
        evidence_id="ev_core",
        file_id="d1",
        evidence_text="Core fact alpha-99 confirms net margin reached 24.5 percent.",
        key_facts=["alpha-99", "24.5 percent"],
        relevance=2,
    )
    ev_aux = GoldEvidence(
        evidence_id="ev_aux",
        file_id="d1",
        evidence_text="Auxiliary context notes supply chain stabilization in Q3.",
        key_facts=["supply chain stabilization", "Q3"],
        relevance=1,
    )
    sample = EvalSample(
        sample_id="q1",
        domain="academic",
        category="multi_hop",
        query="What was the net margin and Q3 context?",
        gold_evidences=[ev_core, ev_aux],
    )

    irrelevant = RetrievedChunk(chunk_id="c0", file_id="d1", filename="a.md", page=1, content="Unrelated filler text.", score=0.5)
    core_chunk = RetrievedChunk(chunk_id="c1", file_id="d1", filename="a.md", page=1, content=ev_core.evidence_text, score=0.9)
    aux_chunk = RetrievedChunk(chunk_id="c2", file_id="d1", filename="a.md", page=2, content=ev_aux.evidence_text, score=0.8)

    # Case A: Ideal order [core (rel=2), aux (rel=1)] -> NDCG@5 == 1.0, MRR == 1.0, Recall@1 == 0.5
    attr_ideal = matcher.attribute_hits([core_chunk, aux_chunk], sample.gold_evidences)
    m_ideal = compute_query_metrics(sample, attr_ideal, ks=(1, 3, 5))
    assert m_ideal.hit_at_k[1] == 1.0
    assert m_ideal.recall_at_k[1] == 0.5
    assert m_ideal.recall_at_k[3] == 1.0
    assert m_ideal.mrr_at_k[5] == 1.0
    assert math.isclose(m_ideal.ndcg_at_k[5], 1.0, rel_tol=1e-6)

    # Case B: Suboptimal order [irrelevant, aux (rel=1), core (rel=2)]
    attr_sub = matcher.attribute_hits([irrelevant, aux_chunk, core_chunk], sample.gold_evidences)
    m_sub = compute_query_metrics(sample, attr_sub, ks=(1, 3, 5))
    assert m_sub.hit_at_k[1] == 0.0
    assert m_sub.hit_at_k[3] == 1.0
    assert math.isclose(m_sub.mrr_at_k[5], 0.5, rel_tol=1e-6)  # First hit at rank 2 -> 1/2
    expected_dcg = (2**1 - 1) / math.log2(3) + (2**2 - 1) / math.log2(4)
    expected_idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert math.isclose(m_sub.ndcg_at_k[5], expected_dcg / expected_idcg, rel_tol=1e-6)
    assert 0.0 <= m_sub.ndcg_at_k[5] < 1.0

    # Bad-case diff: ideal rescued sub!
    diff = compute_bad_case_diff("sub", [m_sub], "ideal", [m_ideal], k=5)
    assert len(diff.rescued) == 1
    assert diff.rescued[0]["sample_id"] == "q1"
    assert len(diff.regressed) == 0

    # Aggregation & slice breakdown
    agg = aggregate_results([m_ideal, m_sub], ks=(1, 3, 5))
    assert agg.count == 2
    assert math.isclose(agg.mrr_at_k[5], 0.75, rel_tol=1e-6)
    by_cat = aggregate_by_field([m_ideal, m_sub], "category", ks=(1, 3, 5))
    assert "multi_hop" in by_cat and by_cat["multi_hop"].count == 2


def test_packed_parent_chunk_ndcg_and_subquery_null_coercion() -> None:
    """Verify coherent parent chunk packing 2 evidences at Rank 1 gets NDCG@5=1.0, and RAGSubQuery handles null."""
    # 1. RAGSubQuery null coercion (DeepSeek function calling sometimes emits null for list fields)
    sq_null = RAGSubQuery.model_validate({"query": "RFC 9114 frame", "target_file_ids": None, "section_filter": None})
    assert sq_null.target_file_ids == []
    sq_str = RAGSubQuery.model_validate({"query": "RFC 9114 frame", "target_file_ids": "std_03"})
    assert sq_str.target_file_ids == ["std_03"]

    # 2. Packed parent chunk at Rank 1 covering BOTH evidences -> NDCG@5 == 1.0 (not unfairly penalized!)
    matcher = EvidenceMatcher()
    ev1 = GoldEvidence(evidence_id="ev_1", file_id="d1", evidence_text="Fact one alpha-100.", key_facts=["alpha-100"], relevance=2)
    ev2 = GoldEvidence(evidence_id="ev_2", file_id="d1", evidence_text="Fact two beta-200.", key_facts=["beta-200"], relevance=2)
    sample = EvalSample(sample_id="q_pack", domain="academic", category="multi_hop", query="q", gold_evidences=[ev1, ev2])

    packed = RetrievedChunk(chunk_id="p1", file_id="d1", filename="a.md", page=1, content=ev1.evidence_text + " " + ev2.evidence_text)
    filler = RetrievedChunk(chunk_id="f", file_id="d1", filename="a.md", page=2, content="Unrelated filler text.")

    m_rank1 = compute_query_metrics(sample, matcher.attribute_hits([packed, filler], [ev1, ev2]), ks=(1, 3, 5))
    assert math.isclose(m_rank1.ndcg_at_k[5], 1.0, rel_tol=1e-6)
    assert math.isclose(m_rank1.ndcg_at_k[1], 1.0, rel_tol=1e-6)

    # Same packed chunk buried at Rank 4 -> still heavily discounted!
    m_rank4 = compute_query_metrics(sample, matcher.attribute_hits([filler, filler, filler, packed], [ev1, ev2]), ks=(1, 3, 5))
    assert m_rank4.ndcg_at_k[5] < 0.55


def test_looks_like_multi_part_query_protects_multihop_from_early_exit() -> None:
    from deep_research.graph.subgraphs.rag_researcher import looks_like_multi_part_query

    assert looks_like_multi_part_query("Compare the Fed's 2024 and 2025 inflation outlook.") is True
    assert looks_like_multi_part_query("结合个人信息保护法与数据安全法，出境需要什么审批？") is True
    assert looks_like_multi_part_query("什么是A？另外B是多少？") is True
    assert looks_like_multi_part_query("What is the HTTP/3 frame definition in RFC 9114?") is False


# ---------------------------------------------------------------------------
# 3. Persistent SQLite Embedding & Rerank Cache Tests
# ---------------------------------------------------------------------------


class _CountingEmbedding:
    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(t)), 1.0, 0.5, 0.25] for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]


class _CountingReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        self.calls += 1
        return [(i, 1.0 - 0.1 * i) for i in range(min(top_n, len(documents)))]


def test_sqlite_embedding_and_rerank_caches_persist_across_restarts(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.sqlite"

    emb1_inner = _CountingEmbedding()
    emb1 = CachedEmbeddingProvider(emb1_inner, cache_path=db_path, model_tag="test-emb")
    vecs_a = emb1.embed_documents(["hello world", "second text", "hello world"])
    assert len(vecs_a) == 3
    assert emb1_inner.calls == 1
    assert emb1.stats.misses == 3
    emb1.close()

    # Fresh instance reopening the same SQLite DB -> 100% cache hit, ZERO inner calls!
    emb2_inner = _CountingEmbedding()
    emb2 = CachedEmbeddingProvider(emb2_inner, cache_path=db_path, model_tag="test-emb")
    vecs_b = emb2.embed_documents(["hello world", "second text"])
    assert vecs_b[0] == vecs_a[0]
    assert emb2_inner.calls == 0
    assert emb2.stats.hits == 2
    emb2.close()

    # Reranker cache persistence
    rr1_inner = _CountingReranker()
    rr1 = CachedRerankerProvider(rr1_inner, cache_path=db_path, model_tag="test-rr")
    r_a = rr1.rerank("q", ["doc A", "doc B"], top_n=2)
    assert rr1_inner.calls == 1
    rr1.close()

    rr2_inner = _CountingReranker()
    rr2 = CachedRerankerProvider(rr2_inner, cache_path=db_path, model_tag="test-rr")
    r_b = rr2.rerank("q", ["doc A", "doc B"], top_n=2)
    assert r_b == r_a
    assert rr2_inner.calls == 0
    assert rr2.stats.hits == 1
    rr2.close()


# ---------------------------------------------------------------------------
# 4. End-to-End Offline Ablation Runner + Reporter Integration Test
# ---------------------------------------------------------------------------


class _FakeStructuredModel:
    """Minimal mock ChatModelProtocol for testing Layer B Agentic ablation offline."""

    def __init__(self, schema: type[Any]) -> None:
        self._schema = schema

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        if self._schema is RAGQueryRewriteOutput:
            return RAGQueryRewriteOutput(
                sub_queries=[
                    RAGSubQuery(query="Project-Bridge-25 delivery cost reduction", target_file_ids=[], section_filter=None),
                    RAGSubQuery(query="East China SaaS renewal rate 97%", target_file_ids=[], section_filter=None),
                ],
                reasoning="Expanded bilingual queries",
            )
        if self._schema is RAGEvidenceCheckOutput:
            return RAGEvidenceCheckOutput(
                is_sufficient=False,
                missing_aspects=["check 2025 priorities"],
                followup_queries=[
                    RAGSubQuery(query="2025 strategic priorities AI Agent", target_file_ids=[], section_filter=None)
                ],
            )
        raise AssertionError(f"Unexpected schema {self._schema}")


class _FakeLLM:
    def invoke(self, input: Any, **kwargs: Any) -> Any:
        return input

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        return _FakeStructuredModel(schema)


def test_ablation_runner_end_to_end_offline_and_report_artifacts(tmp_path: Path) -> None:
    doc_path = tmp_path / "company_report.md"
    doc_path.write_text(
        "# 2024 Annual Report\n\n"
        "## Section 1. Delivery Transformation\n\n"
        "Management launched Project-Bridge-25 to cut data platform delivery days by 30 percent.\n\n"
        "## Section 2. Regional Renewal\n\n"
        "East China enterprise SaaS renewal rate reached 97% in Q4 2024 due to FDE deployment teams.\n\n"
        "## Section 3. 2025 Priorities\n\n"
        "The 2025 strategy prioritizes rolling out AI Agent workflows for supply chain alerts.\n",
        encoding="utf-8",
    )
    corpus_files = [
        FileMeta(
            file_id="doc_1",
            filename="company_report.md",
            file_type="markdown",
            file_path=str(doc_path),
        )
    ]
    samples = [
        EvalSample(
            sample_id="s1",
            domain="finance_macro",
            language="en",
            category="exact_code",
            query="How much does Project-Bridge-25 cut delivery days?",
            target_file_ids=["doc_1"],
            gold_evidences=[
                GoldEvidence(
                    evidence_id="ev_1",
                    file_id="doc_1",
                    filename="company_report.md",
                    evidence_text="Management launched Project-Bridge-25 to cut data platform delivery days by 30 percent.",
                    key_facts=["Project-Bridge-25", "30 percent"],
                    relevance=2,
                )
            ],
        ),
        EvalSample(
            sample_id="s2",
            domain="finance_macro",
            language="en",
            category="multi_hop",
            query="What were the East China SaaS renewal rate and the 2025 AI Agent priority?",
            target_file_ids=["doc_1"],
            gold_evidences=[
                GoldEvidence(
                    evidence_id="ev_1",
                    file_id="doc_1",
                    filename="company_report.md",
                    evidence_text="East China enterprise SaaS renewal rate reached 97% in Q4 2024 due to FDE deployment teams.",
                    key_facts=["97%", "Q4 2024"],
                    relevance=2,
                ),
                GoldEvidence(
                    evidence_id="ev_2",
                    file_id="doc_1",
                    filename="company_report.md",
                    evidence_text="The 2025 strategy prioritizes rolling out AI Agent workflows for supply chain alerts.",
                    key_facts=["AI Agent", "supply chain"],
                    relevance=2,
                ),
            ],
        ),
    ]

    runner = AblationRunner(
        offline=True,
        parsed_cache_dir=tmp_path / "parsed_cache",
        api_cache_path=tmp_path / "api_cache.sqlite",
        fast_llm=_FakeLLM(),
    )
    try:
        # Run retrieval suite + agentic suite
        ret_report = runner.run_suite(
            samples=samples,
            corpus_files=corpus_files,
            suite="retrieval",
            scope="global",
        )
        assert len(ret_report.variants) == 4
        assert ret_report.variants[-1].overall.hit_at_k[5] == 1.0

        ag_report = runner.run_suite(
            samples=samples,
            corpus_files=corpus_files,
            suite="agentic",
            scope="global",
        )
        assert len(ag_report.variants) == 3
        # A2_multi_hop executed 2 hops via our mock LLM!
        assert ag_report.variants[-1].overall.avg_hops >= 1.5
        assert ag_report.variants[-1].api_delta["llm_calls"] > 0

        md = render_markdown_report(ag_report)
        assert "RAG 量化评测与消融对比实验报告" in md
        assert "A2_multi_hop" in md

        out_dir = save_report_artifacts(ag_report, out_root=tmp_path / "eval_out")
        assert (out_dir / "report.md").is_file()
        assert (out_dir / "summary.json").is_file()
        assert (out_dir / "details.json").is_file()
    finally:
        runner.close()


def test_p0_p1_two_level_navigation_anchor_inheritance_and_section_reads(tmp_path: Path) -> None:
    """Verify P0 anchor inheritance + P1 list_documents / compact TOC / read_section / read_pages."""
    from qdrant_client import QdrantClient

    from deep_research.core.schemas import RAGSectionReadRequest
    from deep_research.graph.subgraphs.rag_researcher import (
        _format_section_catalog,
        execute_section_reads,
        merge_and_rerank_pool,
        resolve_anchor_file_ids,
    )
    from deep_research.services.doc_parser import DocumentParser
    from deep_research.services.interfaces import SectionInfo
    from deep_research.services.rag import HybridRAGService

    # 1. Anchor inheritance: unanimous LLM target_file_ids -> anchor inherits fin_01 (no cross-company leak!)
    sqs = [
        RAGSubQuery(query="AMEX gross margin", target_file_ids=["fin_01"]),
        RAGSubQuery(query="AMEX Consolidated Statements of Income", target_file_ids=["fin_01"]),
    ]
    assert resolve_anchor_file_ids(sqs, routed_file_ids=["fin_01"], allowed_file_ids=None) == ["fin_01"]
    assert resolve_anchor_file_ids([], routed_file_ids=["fin_01", "fin_02"], allowed_file_ids=None) == [
        "fin_01",
        "fin_02",
    ]
    assert resolve_anchor_file_ids(sqs, routed_file_ids=["fin_01"], allowed_file_ids=["fin_04"]) == ["fin_04"]

    # 2. Compact section catalog: balanced across many files + preserves high-signal sections with page numbers
    many_sections = [
        SectionInfo(file_id=f"doc_{i:02d}", filename=f"f{i}.pdf", section_path=f"Misc Sub {j}", chunk_count=2, page_start=j + 1)
        for i in range(10)
        for j in range(25)
    ]
    many_sections.append(
        SectionInfo(
            file_id="doc_09",
            filename="f9.pdf",
            section_path="Item 3. Legal Proceedings",
            chunk_count=1,
            page_start=26,
        )
    )
    cat_txt = _format_section_catalog(many_sections, max_lines=60)
    assert "doc_00" in cat_txt and "doc_09" in cat_txt
    assert "Item 3. Legal Proceedings" in cat_txt
    assert "p.26" in cat_txt

    # 3. Real HybridRAGService: list_documents, read_section, read_pages, authorization guard & merge_and_rerank_pool
    doc_a = tmp_path / "fin_04_pepsi.md"
    doc_a.write_text(
        "# PepsiCo, Inc. Form 10-K\n\nPepsiCo global beverage and food leader.\n\n"
        "# Item 3. Legal Proceedings\n\nWe are not currently a party to any material pending legal proceedings.\n\n"
        "# Item 8. Note 14 Contingencies\n\nGeneral legal risk factors and routine litigation disclosures.\n",
        encoding="utf-8",
    )
    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        doc_parser=DocumentParser(cache_dir=None),
    )
    rag.index_files(
        [FileMeta(file_id="fin_04", filename="fin_04_pepsi.md", file_type="markdown", file_path=str(doc_a))]
    )

    docs = rag.list_documents()
    assert len(docs) == 1
    assert docs[0].file_id == "fin_04"
    assert "PepsiCo" in docs[0].title_hint

    sec_chunks = rag.read_section("fin_04", "Item 3 Legal Proceedings", max_chunks=4)
    assert len(sec_chunks) == 1
    assert "material pending legal proceedings" in sec_chunks[0].content

    # Authorization boundary: requesting fin_04 when allowed_file_ids=['fin_01'] returns empty
    blocked = execute_section_reads(
        rag,
        [RAGSectionReadRequest(file_id="fin_04", section_filter="Item 3")],
        allowed_file_ids=["fin_01"],
    )
    assert blocked == []

    allowed = execute_section_reads(
        rag,
        [RAGSectionReadRequest(file_id="fin_04", section_filter="Item 3")],
        allowed_file_ids=None,
    )
    assert len(allowed) == 1
    merged, _ = merge_and_rerank_pool(
        rag,
        "Does PepsiCo have material legal proceedings?",
        query_hits=[],
        direct_read_hits=allowed,
        top_k=5,
        rrf_k=60,
    )
    assert any("material pending legal proceedings" in ch.content for ch, _ in merged)


def test_page_diversity_cap_sandbox_calculation_and_inference_layering() -> None:
    """Verify multi-page diversity cap (skipping single-page docs), safe sandbox calculation, and derived_reasoning."""
    from deep_research.core.schemas import GroundedClaim, RAGClaimDraft, RAGEvidenceCheckOutput
    from deep_research.graph.subgraphs.rag_researcher import (
        _apply_page_diversity_cap,
        _run_safe_calculation,
    )
    from deep_research.services.interfaces import CodeExecutionResult

    # 1. Multi-page PDF: p.5 appears 4 times at top, p.155 at rank 5 -> diversity cap promotes p.155 into Top-3!
    pdf_ranked = [
        (RetrievedChunk(chunk_id=f"c{i}", file_id="fin_01", filename="a.pdf", page=5, content=f"p5_{i}", score=0.9 - i * 0.02), "q")
        for i in range(4)
    ] + [
        (RetrievedChunk(chunk_id="c_gold", file_id="fin_01", filename="a.pdf", page=155, content="EMEA APAC LACC", score=0.6), "q"),
    ]
    diversified = _apply_page_diversity_cap(pdf_ranked, top_k=3, max_per_page=2)
    assert [ch.page for ch, _ in diversified] == [5, 5, 155]

    # Single-page Markdown doc: never capped even when all chunks have page=1!
    md_ranked = [
        (RetrievedChunk(chunk_id=f"m{i}", file_id="law_01", filename="law.md", page=1, content=f"art_{i}", score=0.9 - i * 0.01), "q")
        for i in range(5)
    ]
    md_out = _apply_page_diversity_cap(md_ranked, top_k=4, max_per_page=2)
    assert [ch.chunk_id for ch, _ in md_out] == ["m0", "m1", "m2", "m3"]

    # 2. Safe sandbox calculation: allows pure math, blocks unsafe imports
    class _MiniSandbox:
        def execute(self, code: str, input_files=None, workdir=None) -> CodeExecutionResult:
            ns: dict[str, object] = {}
            out: list[str] = []
            ns["print"] = lambda *args: out.append(" ".join(str(a) for a in args))
            exec(code, {"__builtins__": {"round": round, "abs": abs}}, ns)  # noqa: S102
            return CodeExecutionResult(success=True, stdout="\n".join(out))

    calc_out = _run_safe_calculation(_MiniSandbox(), "qr = (4835 + 4126) / 6369\nprint(f'quick_ratio={round(qr, 2)}')")
    assert "quick_ratio=1.41" in calc_out
    assert _run_safe_calculation(_MiniSandbox(), "import os\nprint(os.listdir('.'))") == ""

    # 3. Physical layering schema validation
    chk = RAGEvidenceCheckOutput.model_validate(
        {"is_sufficient": True, "needs_calculation": True, "calculation_code": "print(1+1)", "requires_inference": True}
    )
    assert chk.needs_calculation is True and chk.requires_inference is True
    draft = RAGClaimDraft.model_validate(
        {"claim": "AMEX does not report gross margin.", "evidence_text": "Non-interest revenues ...", "derived_reasoning": "Financial issuer has no COGS.", "chunk_id": "c1"}
    )
    gc = GroundedClaim(claim=draft.claim, evidence_text=draft.evidence_text, derived_reasoning=draft.derived_reasoning)
    assert gc.derived_reasoning == "Financial issuer has no COGS."


def test_rerank_contextual_header_boilerplate_penalty_page_hit_and_section_guides(tmp_path: Path) -> None:
    """Verify Rerank contextual header, boilerplate footer downweighting, PageHit@5, and cached Section Guide Cards."""
    from qdrant_client import QdrantClient

    from deep_research.services.chunker import StructuredChunk
    from deep_research.services.doc_parser import DocumentParser
    from deep_research.services.rag import HybridRAGService
    from deep_research.services.section_guide import (
        SectionGuideOutput,
        TopicPageEntry,
        build_section_guide_chunks,
    )

    # 1. Rerank contextual header + boilerplate footer downweight
    seen_docs: list[list[str]] = []

    class _SpyReranker:
        def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
            seen_docs.append(list(documents))
            # Give boilerplate footer slightly higher raw score (0.60) vs Balance Sheet (0.55)
            # Post-rerank boilerplate penalty (0.55x -> 0.33) must ensure Balance Sheet wins!
            out = []
            for idx, doc in enumerate(documents):
                raw = 0.60 if "See accompanying notes" in doc else 0.55
                out.append((idx, raw))
            out.sort(key=lambda x: x[1], reverse=True)
            return out[:top_n]

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        reranker=_SpyReranker(),
        doc_parser=DocumentParser(cache_dir=None),
        enable_contextual_prefix=True,
    )
    bs_chunk = RetrievedChunk(
        chunk_id="fin_02_p56_par323",
        file_id="fin_02",
        filename="fin_02_amd_2022_10k.pdf",
        page=56,
        content="| Cash and cash equivalents | $4,835 |\n| Current liabilities | $6,369 |",
        section_path="ITEM 8 > Consolidated Balance Sheets",
        chunk_kind="table",
    )
    footer_chunk = RetrievedChunk(
        chunk_id="fin_02_p56_par324",
        file_id="fin_02",
        filename="fin_02_amd_2022_10k.pdf",
        page=56,
        content="See accompanying notes to consolidated financial statements. Advanced Micro Devices, Inc.",
        section_path="ITEM 8 > Consolidated Balance Sheets",
        chunk_kind="text",
    )
    reranked, used_rr = rag.rerank_chunks("AMD quick ratio liquidity", [footer_chunk, bs_chunk], top_k=2)
    assert used_rr is True
    assert reranked[0].chunk_id == "fin_02_p56_par323"  # Real Balance Sheet beats boilerplate footer!
    assert seen_docs and any("文档: fin_02_amd_2022_10k.pdf" in d and "Consolidated Balance Sheets" in d for d in seen_docs[0])
    # Short non-table transition stub (<180 chars) should NOT receive contextual header amplification
    stub_chunk = RetrievedChunk(
        chunk_id="fin_04_p78_par378",
        file_id="fin_04",
        filename="pepsico_10k.pdf",
        page=78,
        content="The total plan pre-tax charges are expected to be incurred by division as follows:",
        section_path="Note 3 — Restructuring and Impairment Charges",
        chunk_kind="text",
    )
    assert not rag._format_rerank_doc(stub_chunk).startswith("[文档:")
    assert rag._format_rerank_doc(bs_chunk).startswith("[文档:")

    # 2. PageHit@5 distinguishes exact-page hit from cross-chunk text mismatch
    matcher = EvidenceMatcher()
    ev = GoldEvidence(
        evidence_id="ev1",
        file_id="fin_04",
        page_range=(78, 78),
        evidence_text="Note 3 Productivity Plan $2.9 billion 55% 411",
        key_facts=["411", "$2.9 billion", "55%", "10%"],
    )
    sample = EvalSample(sample_id="fb_024", domain="finance_macro", category="table_qa", query="q", gold_evidences=[ev])
    same_page_chunk = RetrievedChunk(
        chunk_id="fin_04_p78_par379",
        file_id="fin_04",
        filename="pepsi.pdf",
        page=78,
        content="| FLNA | 411 |",
    )
    qm = compute_query_metrics(sample, matcher.attribute_hits([same_page_chunk], [ev]), ks=(1, 3, 5))
    assert qm.hit_at_k[5] == 0.0
    assert qm.page_hit_at_k[5] == 1.0

    # 3. Cached Section Guide Cards for mega-sections (>= 5 pages)
    call_count = [0]

    class _FakeGuideLLM:
        def with_structured_output(self, schema, **kwargs):
            class _Runner:
                def invoke(self, messages):
                    call_count[0] += 1
                    return SectionGuideOutput(
                        summary="Covers Boeing risk factors including customer concentration.",
                        entries=[
                            TopicPageEntry(
                                topic="Primary customers & commercial airlines",
                                keywords=["primary customers", "commercial airlines", "U.S. government", "40%"],
                                pages=[8, 10, 14, 999],  # 999 is invalid and must be filtered out!
                            )
                        ],
                    )
            return _Runner()

    mega_chunks = [
        StructuredChunk(
            chunk_id=f"fin_03_p{p}_par{p}_c1",
            parent_id=f"fin_03_p{p}_par{p}",
            file_id="fin_03",
            filename="boeing_10k.pdf",
            page=p,
            content=f"Risk factor text on page {p}.",
            parent_content=f"Risk factor text on page {p}.",
            contextual_text=f"Risk factor text on page {p}.",
            file_hash="boeing_h1",
            section_path="Item 1A. Risk Factors",
        )
        for p in range(8, 16)
    ]
    guides1 = build_section_guide_chunks(
        mega_chunks,
        _FakeGuideLLM(),  # type: ignore[arg-type]
        min_pages=5,
        min_parents=5,
        cache_dir=tmp_path,
    )
    assert len(guides1) == 1
    assert call_count[0] == 1
    assert "[章节主题-页码导览卡" in guides1[0].content
    assert "p.8, p.10, p.14" in guides1[0].content
    assert "p.999" not in guides1[0].content

    # Second call hits disk cache -> 0 LLM calls!
    guides2 = build_section_guide_chunks(
        mega_chunks,
        _FakeGuideLLM(),  # type: ignore[arg-type]
        min_pages=5,
        min_parents=5,
        cache_dir=tmp_path,
    )
    assert len(guides2) == 1
    assert call_count[0] == 1



