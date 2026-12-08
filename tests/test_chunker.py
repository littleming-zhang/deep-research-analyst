"""结构感知分块器与父子块（Small-to-Big）检索单元测试。"""

from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient

from deep_research.core.schemas import FileMeta
from deep_research.services.chunker import (
    StructureAwareChunker,
    split_markdown_table_by_rows,
)
from deep_research.services.doc_parser import (
    DocumentParser,
    ParsedDocument,
    ParsedElement,
    ParsedPage,
)
from deep_research.services.rag import HybridRAGService


def test_section_hard_boundary_never_mixes_chapters() -> None:
    """验证不同章节之间严格硬切，绝不把上一章末尾与下一章开头混进同一个块。"""
    doc = ParsedDocument(
        file_id="paper_1",
        filename="vln.pdf",
        file_hash="abc123",
        pages=[
            ParsedPage(
                page_num=2,
                markdown="",
                elements=[
                    ParsedElement(
                        kind="heading",
                        content="# II. RELATED WORKS",
                        page=2,
                        section_path=("II. RELATED WORKS",),
                        heading_level=1,
                    ),
                    ParsedElement(
                        kind="text",
                        content="RELATED_WORK_SENTENCE: Grad-CAM and TAM explain vision-language models.",
                        page=2,
                        section_path=("II. RELATED WORKS",),
                    ),
                    ParsedElement(
                        kind="heading",
                        content="# III. METHOD",
                        page=2,
                        section_path=("III. METHOD",),
                        heading_level=1,
                    ),
                    ParsedElement(
                        kind="text",
                        content="METHOD_SENTENCE: We construct stage-aware temporal attributions across frames.",
                        page=2,
                        section_path=("III. METHOD",),
                    ),
                ],
            )
        ],
    )

    chunker = StructureAwareChunker(parent_chunk_size=1100, child_chunk_size=320)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].section_path == "II. RELATED WORKS"
    assert "RELATED_WORK_SENTENCE" in chunks[0].content
    assert "METHOD_SENTENCE" not in chunks[0].content

    assert chunks[1].section_path == "III. METHOD"
    assert "METHOD_SENTENCE" in chunks[1].content
    assert "RELATED_WORK_SENTENCE" not in chunks[1].content
    # 验证零成本上下文前缀包含文档名与章节路径
    assert "文档: vln.pdf" in chunks[1].contextual_text
    assert "章节: III. METHOD" in chunks[1].contextual_text


def test_oversized_markdown_table_splits_by_rows_with_repeated_headers() -> None:
    """验证超大 Markdown 表格按行切分，且每一块都自动保留完整表头与分隔线。"""
    header = "| Model | R2R Precision | RxR Precision | F1-Score |"
    sep = "| --- | --- | --- | --- |"
    rows = [f"| Method_{i:02d} | {50 + i}.1% | {45 + i}.2% | {48 + i}.3% |" for i in range(12)]
    big_table = "\n".join([header, sep, *rows])

    pieces = split_markdown_table_by_rows(big_table, max_chunk_size=260)
    assert len(pieces) >= 3
    for piece in pieces:
        lines = piece.splitlines()
        assert lines[0] == header
        assert lines[1] == sep
        assert len(lines) >= 3  # 至少包含 1 行数据


def test_chunker_attaches_table_title_and_units_to_every_split_table_piece() -> None:
    """验证分块器自动将表格正上方的表名/单位/年份粘连到表格块头部（且超大表拆块每块均保留表名+表头）。"""
    header = "| Line Item | 2022 | 2021 |"
    sep = "| --- | --- | --- |"
    rows = [f"| Financial Metric Row {i:02d} | ${1000 + i * 10} | ${900 + i * 10} |" for i in range(18)]
    big_table = "\n".join([header, sep, *rows])

    doc = ParsedDocument(
        file_id="fin_01",
        filename="amex_10k.pdf",
        file_hash="abc999",
        pages=[
            ParsedPage(
                page_num=98,
                markdown="",
                elements=[
                    ParsedElement(
                        kind="text",
                        content="CONSOLIDATED BALANCE SHEETS",
                        page=98,
                        section_path=("ITEM 8. FINANCIAL STATEMENTS",),
                    ),
                    ParsedElement(
                        kind="text",
                        content="December 31 (Millions, except share data) 2022 2021",
                        page=98,
                        section_path=("ITEM 8. FINANCIAL STATEMENTS",),
                    ),
                    ParsedElement(
                        kind="table",
                        content=big_table,
                        page=98,
                        section_path=("ITEM 8. FINANCIAL STATEMENTS",),
                    ),
                ],
            )
        ],
    )
    chunker = StructureAwareChunker(parent_chunk_size=1100, child_chunk_size=320, max_table_chunk_size=480)
    chunks = chunker.chunk_document(doc)
    table_chunks = [c for c in chunks if c.chunk_kind == "table"]

    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert "CONSOLIDATED BALANCE SHEETS" in tc.content
        assert "December 31 (Millions" in tc.content
        assert header in tc.content



def test_atomic_figure_and_footnote_isolation() -> None:
    """验证图表与脚注作为独立原子块入库，绝不与正文混拼，且类型标记准确。"""
    doc = ParsedDocument(
        file_id="paper_2",
        filename="vln.pdf",
        file_hash="def456",
        pages=[
            ParsedPage(
                page_num=1,
                markdown="",
                elements=[
                    ParsedElement(
                        kind="text",
                        content="MAIN_BODY_TEXT: Stage-aware attribution resolves cross-stage interference.",
                        page=1,
                        section_path=("I. INTRODUCTION",),
                    ),
                    ParsedElement(
                        kind="figure",
                        content="[图表 | Fig. 1: Visual explanation challenges in VLN.]",
                        page=1,
                        section_path=("I. INTRODUCTION",),
                    ),
                    ParsedElement(
                        kind="footnote",
                        content="∗Corresponding author: Xinpeng Ding. Xidian University.",
                        page=1,
                        section_path=("I. INTRODUCTION",),
                    ),
                ],
            )
        ],
    )

    chunks = StructureAwareChunker().chunk_document(doc)
    by_kind = {c.chunk_kind: c for c in chunks}
    assert set(by_kind.keys()) == {"text", "figure", "footnote"}
    assert by_kind["figure"].parent_content == by_kind["figure"].content
    assert by_kind["footnote"].section_path == "I. INTRODUCTION"


def test_parent_child_small_to_big_deduplication_and_section_filter(tmp_path: Path) -> None:
    """端到端验证：子块精准命中 -> 父块折叠去重返回完整上下文 -> 支持按章节过滤。"""
    md_path = tmp_path / "research_paper.md"
    # 构造一个 ~920 字的长章节（会生成 1 个父块 + 3~4 个子块）+ 另一个独立实验章节
    method_p1 = (
        "METHOD_INTRO_CONTEXT: Our Stage-Aware Temporal Refinement (TR) module aggregates "
        "historical visual attributions based on instruction stage proximity. " * 2
    )
    method_p2 = (
        "UNIQUE_ANCHOR_NEEDLE: Specifically, the Spatial Filter (SF) suppresses isolated noise "
        "patches while preserving compact instruction-relevant visual regions. " * 2
    )
    method_p3 = (
        "METHOD_TAIL_CONTEXT: Combining TR and SF yields coherent explanations across long horizons "
        "without repeated policy perturbation overhead. " * 2
    )
    exp_body = (
        "EXPERIMENTS_RESULT: On R2R and RxR benchmarks, our framework improves Precision by 34.58% "
        "and F1-Score by 25.72% over DEX-AR baselines."
    )

    md_path.write_text(
        f"# III. METHOD\n\n{method_p1}\n\n{method_p2}\n\n{method_p3}\n\n"
        f"# IV. EXPERIMENTS\n\n{exp_body}\n",
        encoding="utf-8",
    )

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        parent_chunk_size=1200,
        child_chunk_size=300,
        child_chunk_overlap=50,
        enable_parent_child=True,
        enable_contextual_prefix=True,
        doc_parser=DocumentParser(cache_dir=None),
    )
    meta = FileMeta(
        file_id="vln_md",
        filename="research_paper.md",
        file_type="markdown",
        file_path=str(md_path),
    )
    num_child_chunks = rag.index_files([meta])
    # Method 章节应当被拆成了多个子块 + Experiments 1 块
    assert num_child_chunks >= 4

    # 1. 搜中间子块里的关键词：应该命中并展开返回完整父块（同时包含首尾上下文 METHOD_INTRO_CONTEXT 和 METHOD_TAIL_CONTEXT！）
    hits = rag.retrieve("UNIQUE_ANCHOR_NEEDLE Spatial Filter", top_k=3)
    assert hits
    top = hits[0]
    assert top.section_path == "III. METHOD"
    assert "UNIQUE_ANCHOR_NEEDLE" in top.content
    assert "METHOD_INTRO_CONTEXT" in top.content
    assert "METHOD_TAIL_CONTEXT" in top.content

    # 验证同一父块下的多个命中子块已折叠去重，不会重复出现在结果中
    parent_ids = [h.chunk_id for h in hits]
    assert len(parent_ids) == len(set(parent_ids))

    # 2. 按章节过滤：只搜 EXPERIMENTS 章节，绝不返回 METHOD 章节
    exp_hits = rag.retrieve("framework", section_filter="EXPERIMENTS", top_k=5)
    assert len(exp_hits) == 1
    assert exp_hits[0].section_path == "IV. EXPERIMENTS"
    assert "34.58%" in exp_hits[0].content


def test_role_and_footnote_downweighting_prefers_body_but_keeps_footnote_searchable(
    tmp_path: Path,
) -> None:
    """验证正文优先级高于致辞/脚注，但直接查通讯作者时脚注依然能精准召回。"""
    dummy_file = tmp_path / "dummy.md"
    dummy_file.write_text("placeholder", encoding="utf-8")

    # 通过自定义 Stub Parser 直接注入 body + front_matter + footnote 三种角色元素
    class _FixedParser(DocumentParser):
        def parse_file(self, file_meta: FileMeta) -> ParsedDocument:
            return ParsedDocument(
                file_id=file_meta.file_id,
                filename=file_meta.filename,
                file_hash="hash_role_test",
                pages=[
                    ParsedPage(
                        page_num=1,
                        page_role="front_matter",
                        markdown="",
                        elements=[
                            ParsedElement(
                                kind="text",
                                content="董事长致辞：公司 2024 年围绕 QuantumCore 推进战略愿景。",
                                page=1,
                                section_path=("董事长致辞",),
                                page_role="front_matter",
                            ),
                            ParsedElement(
                                kind="footnote",
                                content="∗Corresponding author: Dr. Lin Wei (QuantumCore Lab).",
                                page=1,
                                section_path=("董事长致辞",),
                                page_role="front_matter",
                            ),
                        ],
                    ),
                    ParsedPage(
                        page_num=4,
                        page_role="body",
                        markdown="",
                        elements=[
                            ParsedElement(
                                kind="text",
                                content="核心技术架构：QuantumCore 引擎实现 3.4 倍吞吐量提升与低延迟推理。",
                                page=4,
                                section_path=("第三章 技术架构",),
                                page_role="body",
                            ),
                        ],
                    ),
                ],
            )

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        doc_parser=_FixedParser(cache_dir=None),
    )
    meta = FileMeta(
        file_id="role_doc",
        filename="report.pdf",
        file_type="pdf",
        file_path=str(dummy_file),
    )
    rag.index_files([meta])

    # 查通用技术词 "QuantumCore"：正文（body, 权重1.0）排在致辞（0.85）和脚注（0.65）前面
    tech_hits = rag.retrieve("QuantumCore", top_k=3)
    assert tech_hits[0].page_role == "body"
    assert tech_hits[0].section_path == "第三章 技术架构"

    # 明确查通讯作者：脚注依然可被精准召回！
    author_hits = rag.retrieve("Corresponding author Dr. Lin Wei", top_k=2)
    assert author_hits[0].chunk_kind == "footnote"
    assert "Lin Wei" in author_hits[0].content


class _TinyEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0 if "METHOD" in t else 0.1, 1.0 if "EXPERIMENTS" in t else 0.1] for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0 if "method" in query.lower() else 0.1, 1.0 if "exp" in query.lower() else 0.1]


def test_qdrant_persistence_hydrates_parent_child_and_section_metadata(tmp_path: Path) -> None:
    """验证重启后从本地 Qdrant 恢复内存表时，父块原文、章节路径与块类型完整保留。"""
    md_path = tmp_path / "persist.md"
    md_path.write_text(
        "# III. METHOD\n\n"
        + ("Stage-aware attribution aggregates temporal visual evidence cleanly. " * 12)
        + "\n",
        encoding="utf-8",
    )
    qdrant_dir = tmp_path / "qdrant_store"
    meta = FileMeta(
        file_id="p_doc",
        filename="persist.md",
        file_type="markdown",
        file_path=str(md_path),
    )

    rag1 = HybridRAGService(
        qdrant_path=qdrant_dir,
        embedding_provider=_TinyEmbedder(),
        parent_chunk_size=1000,
        child_chunk_size=260,
        doc_parser=DocumentParser(cache_dir=None),
    )
    indexed = rag1.index_files([meta])
    assert indexed >= 2
    rag1.close()

    # 模拟进程重启：用新的 HybridRAGService 实例连接同一个 Qdrant 目录
    rag2 = HybridRAGService(
        qdrant_path=qdrant_dir,
        embedding_provider=_TinyEmbedder(),
        doc_parser=DocumentParser(cache_dir=None),
    )
    hits = rag2.retrieve("method attribution", section_filter="METHOD", top_k=3)
    rag2.close()

    assert len(hits) == 1  # 多子块已折叠成 1 个父块
    assert hits[0].section_path == "III. METHOD"
    assert hits[0].page_role == "body"
    assert hits[0].chunk_kind == "text"
    assert len(hits[0].content) > 400  # 返回的是完整父块而非短子块


def test_table_caption_prefix_attaches_title_and_year_line_with_abbreviations() -> None:
    """验证表前标题与带 'vs.' / 'Inc.' 缩写的年份行会贴到每个拆分表格块，而多句正文不会被误吸。"""
    rows = "\n".join(
        f"| Metric Row {i} | $ | {100 + i} | {90 + i} | {80 + i} |" for i in range(1, 35)
    )
    doc = ParsedDocument(
        file_id="fin_01",
        filename="amex_2022_10k.pdf",
        file_hash="amex_cap",
        pages=[
            ParsedPage(
                page_num=44,
                markdown="",
                elements=[
                    ParsedElement(
                        kind="text",
                        content="Net income rose in 2022. Expenses also increased. Margins remained strong.",
                        page=44,
                        section_path=("Item 7. MD&A",),
                    ),
                    ParsedElement(
                        kind="text",
                        content="TABLE 1: SUMMARY OF FINANCIAL PERFORMANCE",
                        page=44,
                        section_path=("Item 7. MD&A",),
                    ),
                    ParsedElement(
                        kind="text",
                        content=(
                            "Years Ended December 31, (Millions, except percentages) "
                            "2022 2021 2020 2022 vs. 2021 2021 vs. 2020"
                        ),
                        page=44,
                        section_path=("Item 7. MD&A",),
                    ),
                    ParsedElement(
                        kind="table",
                        content=f"| Item | Unit | C1 | C2 | C3 |\n| --- | --- | --- | --- | --- |\n{rows}",
                        page=44,
                        section_path=("Item 7. MD&A",),
                    ),
                ],
            )
        ],
    )

    chunks = StructureAwareChunker(max_table_chunk_size=600).chunk_document(doc)
    table_chunks = [c for c in chunks if c.chunk_kind == "table"]
    text_chunks = [c for c in chunks if c.chunk_kind == "text"]

    assert len(table_chunks) >= 2
    assert len(text_chunks) == 1
    assert "Net income rose in 2022." in text_chunks[0].content
    for tc in table_chunks:
        assert "TABLE 1: SUMMARY OF FINANCIAL PERFORMANCE" in tc.content
        assert "2022 vs. 2021" in tc.content
        assert "Net income rose in 2022." not in tc.content


def test_large_table_parent_child_separation_and_small_table_leadin() -> None:
    """Verify large tables split into row child chunks sharing one intact parent_content, and small tables link lead-in prose."""
    # 1. Large Balance Sheet (~1,900 chars): should emit >= 2 child chunks sharing 1 full parent_content!
    top_rows = "\n".join(
        f"| Cash & Asset Item {i} | ${1000 + i} | ${900 + i} |" for i in range(1, 22)
    )
    bottom_rows = "\n".join(
        f"| Current Liability Item {i} | ${500 + i} | ${450 + i} |" for i in range(1, 22)
    )
    bs_table = f"| Line Item | 2022 | 2021 |\n| --- | --- | --- |\n{top_rows}\n{bottom_rows}"

    small_tbl = (
        "| Segment | 2022 | 2021 |\n| --- | --- | --- |\n"
        "| Data Center | $6,043 | $3,694 |\n| Client | $6,201 | $6,887 |"
    )
    doc = ParsedDocument(
        file_id="fin_02",
        filename="amd_10k.pdf",
        file_hash="amd_tbl_pc",
        pages=[
            ParsedPage(
                page_num=56,
                markdown="",
                elements=[
                    ParsedElement(
                        kind="heading",
                        content="## Consolidated Balance Sheets",
                        page=56,
                        section_path=("Consolidated Balance Sheets",),
                    ),
                    ParsedElement(
                        kind="table",
                        content=bs_table,
                        page=56,
                        section_path=("Consolidated Balance Sheets",),
                    ),
                ],
            ),
            ParsedPage(
                page_num=48,
                markdown="",
                elements=[
                    ParsedElement(
                        kind="text",
                        content="We report our financial performance across four reportable segments: Data Center, Client, Gaming, and Embedded.",
                        page=48,
                        section_path=("Results of Operations",),
                    ),
                    ParsedElement(
                        kind="table",
                        content=small_tbl,
                        page=48,
                        section_path=("Results of Operations",),
                    ),
                ],
            ),
        ],
    )

    chunks = StructureAwareChunker(
        max_table_chunk_size=1200,
        max_table_parent_size=3200,
        enable_parent_child=True,
    ).chunk_document(doc)

    bs_chunks = [c for c in chunks if c.page == 56 and c.chunk_kind == "table"]
    assert len(bs_chunks) >= 2
    # All row child chunks share ONE intact parent_id & full Balance Sheet parent_content!
    assert len({c.parent_id for c in bs_chunks}) == 1
    for c in bs_chunks:
        assert "Consolidated Balance Sheets" in c.content
        assert "Cash & Asset Item 1" in c.parent_content
        assert "Current Liability Item 21" in c.parent_content

    # Small segment table keeps clean child content while parent_content inherits same-page lead-in!
    seg_tbl = next(c for c in chunks if c.page == 48 and c.chunk_kind == "table")
    assert "$6,043" in seg_tbl.content
    assert "four reportable segments" in seg_tbl.parent_content
    assert "four reportable segments" not in seg_tbl.content


def test_small_table_short_leadin_looks_back_to_previous_same_page_prose() -> None:
    """When a short transition line (<180ch) sits before a small table, look back to prior flushed prose on same page."""
    long_intro = (
        "We publicly announced the 2019 Multi-Year Productivity Plan with expected pre-tax charges of $2.9 billion "
        "across divisions, including 55% severance and 10% asset impairments. " * 6
    )
    doc = ParsedDocument(
        file_id="fin_04",
        filename="pepsico_10k.pdf",
        file_hash="pepsi_lookback",
        pages=[
            ParsedPage(
                page_num=78,
                markdown="",
                elements=[
                    ParsedElement(
                        kind="text",
                        content=long_intro,
                        page=78,
                        section_path=("Note 3 — Restructuring",),
                    ),
                    ParsedElement(
                        kind="text",
                        content="The total plan pre-tax charges are expected to be incurred by division as follows:",
                        page=78,
                        section_path=("Note 3 — Restructuring",),
                    ),
                    ParsedElement(
                        kind="table",
                        content="| FLNA | PBNA | Total |\n| --- | --- | --- |\n| 411 | 520 | 2,900 |",
                        page=78,
                        section_path=("Note 3 — Restructuring",),
                    ),
                ],
            )
        ],
    )
    chunks = StructureAwareChunker(parent_chunk_size=900, enable_parent_child=True).chunk_document(doc)
    tbl = next(c for c in chunks if c.chunk_kind == "table")
    assert "411" in tbl.parent_content
    assert "expected to be incurred by division" in tbl.parent_content
    assert "$2.9 billion" in tbl.parent_content


