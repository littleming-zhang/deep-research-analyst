"""Unit & integration tests for Hybrid DocumentParser (XY-Cut, tables, section tracking, page roles, VLM)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pymupdf as fitz
from qdrant_client import QdrantClient

from deep_research.core.schemas import FileMeta
from deep_research.services.doc_parser import (
    DashScopeVisionParser,
    DocumentParser,
    _detect_heading_level,
    _fix_hyphenation,
    _is_continuation_pair,
    _join_line_spans,
    _stitch_texts,
)
from deep_research.services.rag import HybridRAGService


def _draw_bordered_table(
    page: fitz.Page,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
) -> None:
    """Helper to draw a clean bordered table on a PyMuPDF page."""
    total_w = sum(col_widths)
    total_h = row_height * len(rows)

    shape = page.new_shape()
    # Horizontal lines
    for r in range(len(rows) + 1):
        y = y0 + r * row_height
        shape.draw_line(fitz.Point(x0, y), fitz.Point(x0 + total_w, y))
    # Vertical lines
    cx = x0
    for c in range(len(col_widths) + 1):
        shape.draw_line(fitz.Point(cx, y0), fitz.Point(cx, y0 + total_h))
        if c < len(col_widths):
            cx += col_widths[c]
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()

    # Cell text
    for r_idx, row in enumerate(rows):
        cx = x0
        for c_idx, text in enumerate(row):
            rect = fitz.Rect(
                cx + 4,
                y0 + r_idx * row_height + 4,
                cx + col_widths[c_idx] - 4,
                y0 + (r_idx + 1) * row_height - 2,
            )
            page.insert_textbox(rect, text, fontsize=10, fontname="helv")
            cx += col_widths[c_idx]


def test_fix_hyphenation_repairs_linebreaks_without_breaking_codes() -> None:
    raw = "Gradient opti-\nmization uses bge-m3 and project-bridge-25 models."
    fixed = _fix_hyphenation(raw)
    assert "optimization" in fixed
    assert "bge-m3" in fixed
    assert "project-bridge-25" in fixed


def test_two_column_paper_reading_order_hyphenation_and_section_tracking(tmp_path: Path) -> None:
    pdf_path = tmp_path / "two_col_paper.pdf"
    doc = fitz.open()

    for page_i in range(2):
        page = doc.new_page(width=595, height=842)  # A4
        # Repeated header & page number footer (should be stripped)
        page.insert_text((45, 30), "Proceedings of Hybrid RAG Conference 2026", fontsize=9)
        page.insert_text((290, 815), str(page_i + 1), fontsize=9)

        if page_i == 0:
            # Full-width spanning title at top
            rc = page.insert_textbox(
                fitz.Rect(45, 75, 550, 135),
                "A Unified Study on Dual-Column Layout Recovery for Scientific Papers",
                fontsize=16,
                fontname="hebo",
            )
            assert rc >= 0
            # Left column (x: 45..280)
            page.insert_text((45, 150), "1. Introduction", fontsize=12, fontname="hebo")
            page.insert_textbox(
                fitz.Rect(45, 168, 280, 320),
                "LEFT_COL_TOP_MARKER: Modern retrieval pipelines require accurate opti-\n"
                "mization of document layout before chunking. Left column continues smoothly.",
                fontsize=10,
                fontname="helv",
            )
            page.insert_textbox(
                fitz.Rect(45, 340, 280, 480),
                "LEFT_COL_BOTTOM_MARKER: This second paragraph stays at the bottom of the left column.",
                fontsize=10,
                fontname="helv",
            )

            # Right column (x: 315..550)
            page.insert_text((315, 150), "2. Methodology", fontsize=12, fontname="hebo")
            page.insert_textbox(
                fitz.Rect(315, 168, 550, 280),
                "RIGHT_COL_TOP_MARKER: Our XY-Cut algorithm separates columns before reading right side.",
                fontsize=10,
                fontname="helv",
            )
            page.insert_text((315, 300), "2.1 Attention Design", fontsize=11, fontname="hebo")
            page.insert_textbox(
                fitz.Rect(315, 320, 550, 450),
                "RIGHT_COL_SUBSEC_MARKER: Subsections track parent headings automatically.",
                fontsize=10,
                fontname="helv",
            )
        else:
            # Page 2 inherits section path from Page 1 until a new heading appears
            page.insert_textbox(
                fitz.Rect(45, 100, 550, 220),
                "PAGE2_CONTINUATION_MARKER: This paragraph continues section 2.1 across the page break.",
                fontsize=10,
                fontname="helv",
            )

    doc.save(pdf_path)
    doc.close()

    meta = FileMeta(
        file_id="paper_1",
        filename="two_col_paper.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parser = DocumentParser(cache_dir=None, skip_page_roles=("cover", "toc"))
    parsed = parser.parse_file(meta)

    assert len(parsed.pages) == 2
    p1 = parsed.pages[0]
    md1 = p1.markdown

    # Repeated header should be removed
    assert "Proceedings of Hybrid RAG Conference 2026" not in md1
    # Hyphenation repaired
    assert "optimization" in md1

    # Strict reading order: Title -> Left Top -> Left Bottom -> Right Top -> Right Subsec
    pos_title = md1.index("A Unified Study")
    pos_left_top = md1.index("LEFT_COL_TOP_MARKER")
    pos_left_bot = md1.index("LEFT_COL_BOTTOM_MARKER")
    pos_right_top = md1.index("RIGHT_COL_TOP_MARKER")
    pos_right_sub = md1.index("RIGHT_COL_SUBSEC_MARKER")
    assert pos_title < pos_left_top < pos_left_bot < pos_right_top < pos_right_sub

    # Section path tracking across columns AND across page boundary
    subsec_el = next(el for el in p1.elements if "RIGHT_COL_SUBSEC_MARKER" in el.content)
    assert subsec_el.section_path == ("2. Methodology", "2.1 Attention Design")

    p2_el = next(el for el in parsed.pages[1].elements if "PAGE2_CONTINUATION_MARKER" in el.content)
    assert p2_el.section_path == ("2. Methodology", "2.1 Attention Design")


def test_cross_page_table_header_propagation_and_dedup(tmp_path: Path) -> None:
    pdf_path = tmp_path / "financial_tables.pdf"
    doc = fitz.open()

    # Page 1: prose + table near bottom
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 80), "1. Financial Overview", fontsize=14, fontname="hebo")
    p1.insert_textbox(
        fitz.Rect(50, 110, 540, 200),
        "Below is the consolidated revenue and cost summary for fiscal years 2023 and 2024.",
        fontsize=10,
        fontname="helv",
    )
    _draw_bordered_table(
        p1,
        x0=50,
        y0=620,
        col_widths=[180, 150, 150],
        row_height=30,
        rows=[
            ["Metric", "FY2023", "FY2024"],
            ["Total Revenue", "$100M", "$135M"],
            ["Gross Profit", "$62M", "$88M"],
        ],
    )

    # Page 2: continuation table near top WITHOUT header row
    p2 = doc.new_page(width=595, height=842)
    _draw_bordered_table(
        p2,
        x0=50,
        y0=70,
        col_widths=[180, 150, 150],
        row_height=30,
        rows=[
            ["R&D Expense", "$20M", "$31M"],
            ["Net Income", "$15M", "$24M"],
        ],
    )
    p2.insert_textbox(
        fitz.Rect(50, 200, 540, 280),
        "Operating leverage improved significantly in FY2024 due to automation.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(pdf_path)
    doc.close()

    meta = FileMeta(
        file_id="fin_1",
        filename="financial_tables.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parser = DocumentParser(cache_dir=None, skip_page_roles=("cover", "toc"))
    parsed = parser.parse_file(meta)

    assert len(parsed.pages) == 2
    p1_tables = [el for el in parsed.pages[0].elements if el.kind == "table"]
    p2_tables = [el for el in parsed.pages[1].elements if el.kind == "table"]
    assert len(p1_tables) == 1
    assert len(p2_tables) == 1

    # Table text should not be duplicated as prose on page 1
    assert parsed.pages[0].markdown.count("Total Revenue") == 1

    # Page 2 continuation table should automatically carry Page 1's headers
    assert p2_tables[0].table_headers == ("Metric", "FY2023", "FY2024")
    assert "| Metric | FY2023 | FY2024 |" in p2_tables[0].content
    assert "| R&D Expense | $20M | $31M |" in p2_tables[0].content


def test_page_role_classification_skips_cover_toc_references_and_keeps_front_matter(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "annual_report.pdf"
    doc = fitz.open()

    # Page 1: Cover page
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((120, 250), "2024 Annual Report", fontsize=22, fontname="hebo")
    p1.insert_text((180, 310), "Acme Cloud Technologies", fontsize=14, fontname="helv")

    # Page 2: Table of Contents
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 70), "Table of Contents", fontsize=16, fontname="hebo")
    toc_lines = [
        "Letter to Shareholders ............................ 3",
        "1. Financial Performance .......................... 4",
        "2. R&D Investments ................................ 4",
        "References ........................................ 5",
    ]
    for idx, line in enumerate(toc_lines):
        p2.insert_text((50, 120 + idx * 24), line, fontsize=11, fontname="helv")

    # Page 3: Front matter (Letter to Shareholders / Executive intro)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 70), "Letter to Shareholders", fontsize=15, fontname="hebo")
    p3.insert_textbox(
        fitz.Rect(50, 110, 540, 320),
        "Dear shareholders, our CEO Jane Doe led the transition to AI-native cloud platforms in 2024. "
        "This foreword outlines our leadership vision and strategic priorities for the coming decade.",
        fontsize=10,
        fontname="helv",
    )

    # Page 4: Main Body
    p4 = doc.new_page(width=595, height=842)
    p4.insert_text((50, 70), "1. Financial Performance", fontsize=15, fontname="hebo")
    p4.insert_textbox(
        fitz.Rect(50, 110, 540, 300),
        "Core SaaS ARR grew 38% year-over-year to $420M while net dollar retention reached 122%. "
        "Project-Bridge-25 reduced enterprise onboarding costs by 30 percent across all regions.",
        fontsize=10,
        fontname="helv",
    )

    # Page 5: References
    p5 = doc.new_page(width=595, height=842)
    p5.insert_text((50, 70), "References", fontsize=15, fontname="hebo")
    p5.insert_textbox(
        fitz.Rect(50, 110, 540, 300),
        "[1] Cormack et al., Reciprocal Rank Fusion outperforms Condorcet, SIGIR 2009.\n"
        "[2] Robertson & Zaragoza, The Probabilistic Relevance Framework: BM25, 2009.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(pdf_path)
    doc.close()

    meta = FileMeta(
        file_id="rep_1",
        filename="annual_report.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parser = DocumentParser(cache_dir=None)
    parsed = parser.parse_file(meta)

    roles_by_page = {p.page_num: p.page_role for p in parsed.pages}
    assert roles_by_page == {
        1: "cover",
        2: "toc",
        3: "front_matter",
        4: "body",
        5: "references",
    }

    # cover, toc, references skipped by default; front_matter and body kept!
    assert parsed.skipped_pages == [(1, "cover"), (2, "toc"), (5, "references")]
    kept_pages = [p.page_num for p in parsed.indexable_pages()]
    assert kept_pages == [3, 4]

    # Ensure TOC page did not pollute body section_path
    p4_body = next(el for el in parsed.pages[3].elements if "Project-Bridge-25" in el.content)
    assert p4_body.section_path == ("1. Financial Performance",)
    assert p4_body.page_role == "body"


class _FakeVisionProvider:
    def __init__(self) -> None:
        self.page_calls = 0
        self.figure_calls = 0

    def parse_page_image(self, image_bytes: bytes, page_num: int) -> str:
        self.page_calls += 1
        assert image_bytes.startswith(b"\x89PNG")
        return f"## Scanned Slide {page_num}\n\nRevenue grew from 50M to 95M in Q4."

    def describe_figure(self, image_bytes: bytes, caption: str = "") -> str:
        self.figure_calls += 1
        return f"Line chart showing upward growth ({caption})."


def test_scanned_pdf_triggers_vision_budget_and_disk_cache(tmp_path: Path) -> None:
    # Create a tiny valid PNG via PyMuPDF Pixmap
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 240, 180), 0)
    pix.clear_with(220)
    img_bytes = pix.tobytes("png")

    pdf_path = tmp_path / "scanned_slides.pdf"
    doc = fitz.open()
    for _ in range(2):
        page = doc.new_page(width=595, height=400)
        page.insert_image(fitz.Rect(20, 20, 575, 380), stream=img_bytes)
    doc.save(pdf_path)
    doc.close()

    vision = _FakeVisionProvider()
    cache_dir = tmp_path / "cache"
    parser = DocumentParser(
        vision_provider=vision,
        enable_vision=True,
        vision_max_calls_per_doc=1,
        skip_page_roles=("cover", "toc"),
        cache_dir=cache_dir,
    )
    meta = FileMeta(
        file_id="scan_1",
        filename="scanned_slides.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )

    first = parser.parse_file(meta)
    assert vision.page_calls == 1  # Budget capped at 1 call
    assert first.pages[0].used_vision is True
    assert "Revenue grew from 50M to 95M" in first.pages[0].markdown

    # Second call should load directly from disk cache with zero new VLM calls
    second = parser.parse_file(meta)
    assert vision.page_calls == 1
    assert second.pages[0].markdown == first.pages[0].markdown


def test_dashscope_vision_parser_mock_transport() -> None:
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_models.append(body["model"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "## Parsed Slide\n\nKey metric: 42%"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = DashScopeVisionParser(api_key="test-key", model="qwen-vl-plus", http_client=client)
    out_page = provider.parse_page_image(b"\x89PNGfake", page_num=1)
    out_fig = provider.describe_figure(b"\x89PNGfake", caption="Fig 1: Growth")

    assert captured_models == ["qwen-vl-plus", "qwen-vl-plus"]
    assert "Key metric: 42%" in out_page
    assert "42%" in out_fig


def test_markdown_parser_extracts_sections_and_tables(tmp_path: Path) -> None:
    md_path = tmp_path / "notes.md"
    md_path.write_text(
        "# 2024 Report\n\n"
        "## Financial Summary\n\n"
        "| Quarter | Revenue |\n"
        "| --- | --- |\n"
        "| Q1 | 25M |\n"
        "| Q2 | 31M |\n\n"
        "Strong sequential acceleration in Q2.\n",
        encoding="utf-8",
    )
    meta = FileMeta(file_id="md_1", filename="notes.md", file_type="markdown", file_path=str(md_path))
    parsed = DocumentParser(cache_dir=None).parse_file(meta)

    assert parsed.toc_outline == [(1, "2024 Report", 1), (2, "Financial Summary", 1)]
    tbl = next(el for el in parsed.pages[0].elements if el.kind == "table")
    assert tbl.section_path == ("2024 Report", "Financial Summary")
    assert tbl.table_headers == ("Quarter", "Revenue")


def test_hybrid_rag_with_doc_parser_excludes_toc_from_retrieval(tmp_path: Path) -> None:
    pdf_path = tmp_path / "report_with_toc.pdf"
    doc = fitz.open()

    # Page 1: TOC packed with target keyword "QuantumCore"
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 70), "Table of Contents", fontsize=16, fontname="hebo")
    for idx, title in enumerate(
        [
            "1. QuantumCore Architecture ........................ 2",
            "2. QuantumCore Benchmarks .......................... 2",
            "3. QuantumCore Deployment .......................... 2",
            "4. QuantumCore Pricing ............................. 2",
        ]
    ):
        p1.insert_text((50, 120 + idx * 24), title, fontsize=11, fontname="helv")

    # Page 2: Actual body content
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 70), "1. QuantumCore Architecture", fontsize=15, fontname="hebo")
    p2.insert_textbox(
        fitz.Rect(50, 110, 540, 260),
        "QuantumCore achieves 3.4x throughput improvement by fusing sparse and dense attention kernels.",
        fontsize=10,
        fontname="helv",
    )
    doc.save(pdf_path)
    doc.close()

    rag = HybridRAGService(
        qdrant_client=QdrantClient(":memory:"),
        doc_parser=DocumentParser(cache_dir=None),
    )
    meta = FileMeta(
        file_id="qc_pdf",
        filename="report_with_toc.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    indexed = rag.index_files([meta])
    assert indexed >= 1

    hits = rag.retrieve("QuantumCore throughput", top_k=3)
    assert hits
    # Must retrieve real body page 2, never TOC page 1
    assert all(h.page == 2 for h in hits)
    assert "3.4x throughput" in hits[0].content


def test_join_line_spans_preserves_whitespace_and_infers_bbox_gaps() -> None:
    # Simulates LaTeX PDFs with explicit space spans AND tight kerning bbox gaps
    spans = [
        {"text": "To", "size": 10.0, "flags": 0, "font": "CMR10", "bbox": (50.0, 100.0, 62.0, 110.0)},
        {"text": " ", "size": 10.0, "flags": 0, "font": "CMR10", "bbox": (62.0, 100.0, 65.0, 110.0)},
        {"text": "address", "size": 10.0, "flags": 0, "font": "CMR10", "bbox": (65.0, 100.0, 98.0, 110.0)},
        # No space span, only horizontal gap of 3.0pt (> 10 * 0.14)
        {"text": "this", "size": 10.0, "flags": 0, "font": "CMR10", "bbox": (101.0, 100.0, 118.0, 110.0)},
        {"text": "issue,", "size": 10.0, "flags": 0, "font": "CMR10", "bbox": (121.0, 100.0, 146.0, 110.0)},
    ]
    line_text, _, _, _ = _join_line_spans(spans, 10.0)
    assert line_text == "To address this issue,"


def test_heading_detection_handles_ieee_sections_and_rejects_numbers_and_arxiv() -> None:
    assert _detect_heading_level("I. INTRODUCTION", 10.0, False, 10.0) == 1
    assert _detect_heading_level("A. Stage-Aware Attribution", 10.0, True, 10.0) == 2
    assert _detect_heading_level("B. Temporal Instruction–Visual Attribution", 10.0, True, 10.0) == 2
    assert _detect_heading_level("arXiv:2610.34028v1 [cs.CV] 25 Oct 2026", 20.0, True, 10.0) is None
    assert _detect_heading_level("96.8 57.4 13.5 43.4", 11.5, True, 10.0) is None
    assert _detect_heading_level("0.02 0.33", 11.5, True, 10.0) is None
    assert _detect_heading_level("…", 14.0, True, 10.0) is None


def test_ieee_paper_composite_vector_figure_arxiv_stamp_and_column_order(tmp_path: Path) -> None:
    """Reproduces a real IEEE/arXiv page: vertical stamp, 2-line title, 2-col text + vector Fig. 1."""
    pdf_path = tmp_path / "ieee_vln_paper.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # 1. Rotated vertical arXiv left-margin watermark (must be stripped, never H1!)
    page.insert_text(
        (20, 560),
        "arXiv:2610.34028v1 [cs.CV] 25 Oct 2026",
        fontsize=18,
        rotate=90,
        fontname="helv",
    )

    # 2. Two-line spanning title + TWO NARROW CENTERED AUTHOR LINES (< 50% width, straddling center!)
    page.insert_text(
        (75, 65),
        "Explaining Navigation Decisions: Stage-Aware Attribution for",
        fontsize=16,
        fontname="hebo",
    )
    page.insert_text(
        (170, 87),
        "Vision-Language Navigation",
        fontsize=16,
        fontname="hebo",
    )
    page.insert_text((165, 110), "Yiyuan Yao, Xinpeng Ding, Minglei Chen,", fontsize=11, fontname="helv")
    page.insert_text((190, 126), "Jie Yuan, Aijun Li, and Xinbo Gao", fontsize=11, fontname="helv")

    # 3. Left column (x: 48..288) — note Abstract starts slightly BELOW Fig. 1, and bottom para starts BELOW right prose!
    page.insert_textbox(
        fitz.Rect(48, 155, 288, 290),
        "Abstract—LEFT_PARA_1: To address this issue, we propose a stage-aware attribution framework.",
        fontsize=10,
        fontname="helv",
    )
    page.insert_textbox(
        fitz.Rect(48, 305, 288, 430),
        "LEFT_PARA_2: We further demonstrate our diagnostic tool on a Unitree G1 robot.",
        fontsize=10,
        fontname="helv",
    )
    page.insert_text((110, 460), "I. INTRODUCTION", fontsize=11, fontname="hebo")
    page.insert_textbox(
        fitz.Rect(48, 480, 288, 620),
        "LEFT_INTRO_PARA: Advances in Vision-Language Models have accelerated VLN progress.",
        fontsize=10,
        fontname="helv",
    )
    page.insert_textbox(
        fitz.Rect(48, 640, 288, 780),
        "LEFT_BOTTOM_WHILE_NUMEROUS: While numerous explainability methods have been developed.",
        fontsize=10,
        fontname="helv",
    )

    # 4. Right column (x: 304..548): composite vector diagram Fig. 1 (starts at y=145, ABOVE Abstract!) + caption + prose
    shape = page.new_shape()
    shape.draw_rect(fitz.Rect(306, 145, 545, 240))
    shape.draw_rect(fitz.Rect(306, 250, 545, 345))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    # Scattered internal diagram text labels (must be suppressed from prose!)
    page.insert_text((320, 175), "A dog sits beside a cat", fontsize=8, fontname="helv")
    page.insert_text((320, 220), "(a) VLM: explaining a generated token", fontsize=8, fontname="helv")
    page.insert_text((320, 280), "VLN Policy STOP", fontsize=8, fontname="helv")
    page.insert_text((320, 330), "(b) VLN: explaining a decision action", fontsize=8, fontname="helv")

    # Figure 1 caption directly below the vector diagram
    page.insert_textbox(
        fitz.Rect(304, 360, 548, 455),
        "Fig. 1: Visual explanation challenges in VLN. Colored boxes indicate stage-related regions.",
        fontsize=9,
        fontname="helv",
    )

    # Right column prose below Fig. 1 (starts at y=475, ABOVE LEFT_BOTTOM_WHILE_NUMEROUS!)
    page.insert_textbox(
        fitz.Rect(304, 475, 548, 620),
        "RIGHT_COL_PROSE: As illustrated in Fig. 1(b), evidence is temporally distributed across history.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(pdf_path)
    doc.close()

    vision = _FakeVisionProvider()
    parser = DocumentParser(
        vision_provider=vision,
        enable_vision=True,
        cache_dir=None,
        skip_page_roles=("cover", "toc"),
    )
    meta = FileMeta(
        file_id="ieee_1",
        filename="ieee_vln_paper.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parsed = parser.parse_file(meta)
    p1 = parsed.pages[0]
    md = p1.markdown

    # 1. Vertical arXiv stamp completely removed
    assert "arXiv:2610.34028v1" not in md
    # 2. Two-line title merged into one H1
    assert "# Explaining Navigation Decisions: Stage-Aware Attribution for Vision-Language Navigation" in md
    # 3. Scattered diagram internal words suppressed from prose
    assert "A dog sits beside a cat" not in md
    assert "VLN Policy STOP" not in md
    # 4. Composite figure + caption united into one `figure` element AND VLM called once for whole Fig. 1
    assert vision.figure_calls == 1
    fig_els = [el for el in p1.elements if el.kind == "figure"]
    assert len(fig_els) == 1
    assert "Fig. 1: Visual explanation challenges in VLN" in fig_els[0].content
    assert "[图表解读]" in fig_els[0].content
    # 5. Strict 2-column reading order: Authors -> ALL left column (even bottom para!) -> right column Fig. 1 & prose!
    pos_authors = md.index("Yiyuan Yao")
    pos_l1 = md.index("LEFT_PARA_1")
    pos_l2 = md.index("LEFT_PARA_2")
    pos_intro = md.index("LEFT_INTRO_PARA")
    pos_l_bot = md.index("LEFT_BOTTOM_WHILE_NUMEROUS")
    pos_fig1 = md.index("Fig. 1: Visual explanation challenges")
    pos_right = md.index("RIGHT_COL_PROSE")
    assert pos_authors < pos_l1 < pos_l2 < pos_intro < pos_l_bot < pos_fig1 < pos_right
    # 6. IEEE Roman numeral section tracked cleanly into right column!
    right_el = next(el for el in p1.elements if "RIGHT_COL_PROSE" in el.content)
    assert right_el.section_path == ("I. INTRODUCTION",)


def test_prose_stitching_across_footnotes_floating_figures_and_page_breaks(tmp_path: Path) -> None:
    """Mid-sentence prose interrupted by column-bottom footnote + top-of-column Fig. 1 & cross-page Fig. 2."""
    assert _is_continuation_pair("...navigation history [18]. Re-", "cent VLM-based approaches")
    assert _stitch_texts("...navigation history [18]. Re-", "cent VLM-based approaches") == (
        "...navigation history [18]. Recent VLM-based approaches"
    )
    assert not _is_continuation_pair("This sentence is finished.", "next starts lowercase")

    pdf_path = tmp_path / "float_stitching.pdf"
    doc = fitz.open()

    # Page 1: Left column ends mid-sentence + footnote at bottom; Right column starts with Fig. 1 then continuation!
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((110, 80), "I. INTRODUCTION", fontsize=11, fontname="hebo")
    p1.insert_textbox(
        fitz.Rect(48, 110, 288, 300),
        "Although emerging methods such as ISS have begun to address embodied action "
        "explainability through visual input perturbations [15], they",
        fontsize=10,
        fontname="helv",
    )
    # Footnote at bottom of left column (smaller font, asterisk + affiliation hint)
    p1.insert_textbox(
        fitz.Rect(48, 760, 288, 810),
        "*Corresponding author: Xinpeng Ding. Yiyuan Yao is with Xidian University, China.",
        fontsize=8,
        fontname="helv",
    )

    # Right column top: Floating Fig. 1
    shape = p1.new_shape()
    shape.draw_rect(fitz.Rect(306, 90, 545, 230))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()
    p1.insert_text((330, 150), "VLN Policy STOP", fontsize=8, fontname="helv")
    p1.insert_textbox(
        fitz.Rect(304, 240, 548, 300),
        "Fig. 1: Visual explanation challenges in VLN.",
        fontsize=9,
        fontname="helv",
    )
    # Right column continuation of left column's unfinished sentence!
    p1.insert_textbox(
        fitz.Rect(304, 320, 548, 430),
        "do not explicitly associate the attributed visual evidence with instruction stages.",
        fontsize=10,
        fontname="helv",
    )
    # Second paragraph on right column ends mid-sentence across the page break
    p1.insert_textbox(
        fitz.Rect(304, 450, 548, 560),
        "As illustrated in Fig. 1(b), evidence for the current action may correspond to different",
        fontsize=10,
        fontname="helv",
    )

    # Page 2: Top floating Fig. 2, followed by the continuation of Page 1's unfinished sentence!
    p2 = doc.new_page(width=595, height=842)
    shape2 = p2.new_shape()
    shape2.draw_rect(fitz.Rect(60, 70, 530, 210))
    shape2.finish(color=(0, 0, 0), width=1)
    shape2.commit()
    p2.insert_textbox(
        fitz.Rect(60, 220, 530, 265),
        "Fig. 2: Overview of our stage-aware framework.",
        fontsize=9,
        fontname="helv",
    )
    p2.insert_textbox(
        fitz.Rect(60, 290, 530, 380),
        "parts of the instruction across multiple historical observations.",
        fontsize=10,
        fontname="helv",
    )
    p2.insert_textbox(
        fitz.Rect(60, 400, 530, 480),
        "Next complete paragraph on page 2 remains on page 2.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(pdf_path)
    doc.close()

    meta = FileMeta(
        file_id="stitch_1",
        filename="float_stitching.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parsed = DocumentParser(cache_dir=None, skip_page_roles=("cover", "toc")).parse_file(meta)
    assert len(parsed.pages) == 2

    page1, page2 = parsed.pages[0], parsed.pages[1]

    # 1. Mid-sentence prose across column + footnote + Fig. 1 is stitched cleanly!
    assert (
        "visual input perturbations [15], they do not explicitly associate the attributed visual evidence"
        in page1.markdown
    )
    # 2. Footnote is tagged as kind='footnote' and moved to the very end of Page 1
    assert page1.elements[-1].kind == "footnote"
    assert "Corresponding author" in page1.elements[-1].content
    # 3. Fig. 1 sits cleanly AFTER the stitched paragraph and BEFORE the next paragraph
    pos_stitched = page1.markdown.index("they do not explicitly associate")
    pos_fig1 = page1.markdown.index("[图表 | Fig. 1:")
    pos_next_para = page1.markdown.index("As illustrated in Fig. 1(b)")
    pos_footnote = page1.markdown.index("Corresponding author")
    assert pos_stitched < pos_fig1 < pos_next_para < pos_footnote
    # 4. Cross-page sentence stitched across Page 2's top floating Fig. 2!
    assert (
        "correspond to different parts of the instruction across multiple historical observations."
        in page1.markdown
    )
    assert "[图表 | Fig. 2:" in page2.markdown
    assert "Next complete paragraph on page 2" in page2.markdown


def test_running_toc_header_does_not_misclassify_10k_body_pages(tmp_path: Path) -> None:
    """Regression: SEC 10-K PDFs put a 'Table of Contents' nav header on every body page."""
    pdf_path = tmp_path / "sec_10k_sample.pdf"
    doc = fitz.open()

    # Page 1: Real TOC page
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 30), "Table of Contents", fontsize=9, fontname="helv")
    p1.insert_text((50, 75), "Table of Contents", fontsize=15, fontname="hebo")
    for idx, line in enumerate(
        [
            "Item 1. Business ........................................ 2",
            "Item 1A. Risk Factors ................................... 3",
            "Item 7. MD&A ............................................ 4",
            "Item 8. Financial Statements ............................ 5",
        ]
    ):
        p1.insert_text((50, 115 + idx * 24), line, fontsize=10, fontname="helv")

    # Pages 2-5: Real body pages that ALSO carry the top-of-page "Table of Contents" nav link
    sections = [
        ("1. Business", "Our semiconductor division designs high-performance CPUs and GPUs for data centers. Total revenue grew 44% in fiscal year 2022 driven by enterprise adoption."),
        ("2. Risk Factors", "Supply chain disruptions and foundry capacity constraints could materially affect our gross margins. We rely on third-party wafer fabrication partners across Asia."),
        ("3. MD&A", "Gross margin expanded by 320 basis points year-over-year due to higher-margin data center product mix. Operating cash flow reached $3.56 billion."),
        ("4. Financial Statements", "Consolidated net revenue for 2022 was $23,601 million compared to $16,434 million in 2021. Research and development expenses totaled $5,005 million."),
    ]
    for title, body in sections:
        pg = doc.new_page(width=595, height=842)
        pg.insert_text((50, 30), "Table of Contents", fontsize=9, fontname="helv")
        pg.insert_text((50, 85), title, fontsize=14, fontname="hebo")
        pg.insert_textbox(fitz.Rect(50, 120, 540, 360), body, fontsize=10, fontname="helv")

    doc.save(pdf_path)
    doc.close()

    meta = FileMeta(
        file_id="sec_1",
        filename="sec_10k_sample.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parsed = DocumentParser(cache_dir=None).parse_file(meta)
    roles = {p.page_num: p.page_role for p in parsed.pages}

    # Page 1 is genuinely TOC; Pages 2-5 must ALL be kept as body with proper section_path!
    assert roles[1] == "toc"
    for pno in (2, 3, 4, 5):
        assert roles[pno] == "body", f"Page {pno} wrongly classified as {roles[pno]}"

    kept_nums = [p.page_num for p in parsed.indexable_pages()]
    assert kept_nums == [2, 3, 4, 5]
    p5_text = parsed.pages[4].markdown
    assert "$23,601 million" in p5_text


def test_per_chapter_references_does_not_swallow_subsequent_chapters(tmp_path: Path) -> None:
    """Regression: Manuals like OWASP ASVS have a 'References' section at the end of every chapter."""
    pdf_path = tmp_path / "manual_per_chapter_refs.pdf"
    doc = fitz.open()

    # Page 1: Cover page
    p0 = doc.new_page(width=595, height=842)
    p0.insert_text((120, 240), "Security Standard 4.0", fontsize=20, fontname="hebo")

    # Page 2: Chapter 1 body
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 75), "1. Authentication", fontsize=15, fontname="hebo")
    p1.insert_textbox(
        fitz.Rect(50, 110, 540, 320),
        "Passwords must be at least 12 characters long and checked against breached password lists. "
        "Multi-factor authentication should be enforced for all privileged accounts across enterprise environments. "
        "Rate limiting and account lockout controls mitigate credential stuffing attacks.",
        fontsize=10,
        fontname="helv",
    )

    # Page 3: End-of-Chapter 1 pure References page (page_num=3 >= 45% of 5 pages!)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 75), "References", fontsize=15, fontname="hebo")
    p2.insert_textbox(
        fitz.Rect(50, 110, 540, 300),
        "[1] NIST SP 800-63B Digital Identity Guidelines.\n[2] OWASP Authentication Cheat Sheet.",
        fontsize=10,
        fontname="helv",
    )

    # Page 4: Brand new Chapter 2 body — must BREAK OUT of sticky in_references!
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 75), "2. Session Management", fontsize=15, fontname="hebo")
    p3.insert_textbox(
        fitz.Rect(50, 110, 540, 300),
        "Session tokens must be generated with at least 64 bits of entropy and invalidated on logout.",
        fontsize=10,
        fontname="helv",
    )

    # Page 5: Mixed page — Chapter 2 subsection + trailing References at bottom -> keep as body!
    p4 = doc.new_page(width=595, height=842)
    p4.insert_text((50, 75), "2.1 Token Binding", fontsize=13, fontname="hebo")
    p4.insert_textbox(
        fitz.Rect(50, 105, 540, 220),
        "Verify that session cookies have Secure, HttpOnly, and SameSite attributes properly configured.",
        fontsize=10,
        fontname="helv",
    )
    p4.insert_text((50, 260), "References", fontsize=15, fontname="hebo")
    p4.insert_textbox(
        fitz.Rect(50, 290, 540, 380),
        "[1] RFC 6265 HTTP State Management Mechanism.",
        fontsize=10,
        fontname="helv",
    )

    doc.save(pdf_path)
    doc.close()

    meta = FileMeta(
        file_id="asvs_1",
        filename="manual_per_chapter_refs.pdf",
        file_type="pdf",
        file_path=str(pdf_path),
    )
    parsed = DocumentParser(cache_dir=None).parse_file(meta)
    roles = {p.page_num: p.page_role for p in parsed.pages}

    assert roles == {
        1: "cover",
        2: "body",
        3: "references",
        4: "body",
        5: "body",
    }
    kept_nums = [p.page_num for p in parsed.indexable_pages()]
    assert kept_nums == [2, 4, 5]


def test_consolidated_financial_statement_with_toc_link_and_years_is_not_skipped(
    tmp_path: Path,
) -> None:
    """Regression: PepsiCo 10-K financial statements have 'Table of Contents' + years 2022/2021/2020."""
    from deep_research.services.doc_parser import _is_toc_page

    statement_text = (
        "Table of Contents\n"
        "Consolidated Statement of Income\n"
        "PepsiCo, Inc. and Subsidiaries\n"
        "Fiscal years ended December 31, 2022, December 25, 2021 and December 26, 2020\n"
        "(in millions except per share amounts)\n"
        "2022\n2021\n2020\n"
        "Net Revenue\n$ 86,392\n$ 79,474\n$ 70,372\n"
        "Operating Profit\n$ 11,512\n$ 11,162\n$ 10,080\n"
    )
    assert _is_toc_page(statement_text, page_num=62, total_pages=503) is False


def test_clean_table_rows_compacts_currency_and_percent_columns() -> None:
    """P0-2: Standalone '$', '%', and empty spacer columns should merge cleanly into value cells."""
    from deep_research.services.doc_parser import _clean_table_rows, _format_markdown_table

    raw_rows = [
        ["Total revenues", "$", "52,862", "", "$", "42,380", "", "", ""],
        ["Effective tax rate", "", "21.6", "", "", "24.6", "", "%", ""],
        ["Net margin", "", "14.2", "%", "", "19.0", "", "%", ""],
    ]
    cleaned = _clean_table_rows(raw_rows)
    md, headers = _format_markdown_table(cleaned)

    assert len(headers) == 3  # Shrunk from 9 noisy columns down to 3 clean columns!
    assert "| Total revenues | $52,862 | $42,380 |" in md
    assert "| Effective tax rate | 21.6 | 24.6% |" in md
    assert "| Net margin | 14.2% | 19.0% |" in md


def test_detect_heading_level_recognizes_same_size_bold_sec_and_note_headings() -> None:
    """Layer 2 & 3 heading detection: catch same-size bold Item/Note/Statement headings without false positives."""
    from deep_research.services.doc_parser import _detect_heading_level

    # Same font size as body (10.8 / 9.0), bold, including trailing period on SEC Item 3!
    assert _detect_heading_level("Item\xa03. Legal Proceedings.", 10.8, True, 10.8) == 1
    assert _detect_heading_level("Item\xa01A. Risk Factors", 9.0, True, 9.0) == 1
    assert _detect_heading_level("PART II", 10.0, True, 10.0) == 1
    assert _detect_heading_level("Note 3 — Restructuring and Impairment Charges", 10.8, True, 10.8) == 2
    assert _detect_heading_level("CONSOLIDATED STATEMENTS OF INCOME", 9.0, True, 9.0) == 2
    assert _detect_heading_level("BUSINESS ENVIRONMENT", 9.0, True, 9.0) == 3

    # Must NOT misclassify prose sentences or table labels as headings
    assert _detect_heading_level("Total revenues increased by 10% in 2022.", 10.0, True, 10.0) is None
    assert _detect_heading_level("Years Ended December 31", 10.0, True, 10.0) is None
    assert _detect_heading_level("Net revenue:", 10.0, True, 10.0) is None
    assert _detect_heading_level("TOTAL", 10.0, True, 10.0) is None






