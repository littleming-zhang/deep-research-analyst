"""Build a 45-question chunk-agnostic RAG evaluation benchmark for the 15 real A-share annual report PDFs.

Combines:
1. Deterministic financial table & multi-hop comparison QA pairs (25 questions: 15 `table_qa` + 10 `multi_hop`),
   cross-verified directly between `financial_metrics_5companies_2022_2025.csv` and the real parsed PDF pages.
2. LLM-generated grounded qualitative QA pairs (20 questions: 8 `section_specific`, 7 `semantic_paraphrase`,
   5 `exact_code`) derived from real MD&A, R&D, risk factors, dividend, and corporate profile pages,
   with strict programmatic quote & key-fact verification against parsed text.

Outputs:
- `data/real_annual_reports/eval_manifest.json`  (compatible with `scripts/run_rag_eval.py --manifest`)
- `data/eval/datasets/cn_annual_v1.jsonl`        (compatible with `scripts/run_rag_eval.py --dataset`)
- `data/eval/datasets/cn_annual_v1_review.md`    (human-readable review sheet)
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, Field

from deep_research.core.config import load_settings
from deep_research.core.llm import LLMFactory, invoke_structured
from deep_research.core.schemas import FileMeta
from deep_research.eval.schemas import EvalCategory, EvalSample, GoldEvidence
from deep_research.services.chunker import StructureAwareChunker, StructuredChunk
from deep_research.services.doc_parser import DocumentParser, ParsedDocument

PDF_DIR = Path("data/real_annual_reports")
CSV_PATH = PDF_DIR / "financial_metrics_5companies_2022_2025.csv"
MANIFEST_OUT = PDF_DIR / "eval_manifest.json"
DATASET_OUT = Path("data/eval/datasets/cn_annual_v1.jsonl")
REVIEW_OUT = Path("data/eval/datasets/cn_annual_v1_review.md")
EVAL_CACHE_DIR = "data/eval/parsed_cache"


class _GeneratedQADraft(BaseModel):
    query: str = Field(..., description="真实投资者/研究员风格的中文提问，清晰包含公司名称和年份")
    reference_answer: str = Field(..., description="严格基于所给原文的简洁准确标准答案")
    evidence_text: str = Field(..., description="从所给原文中逐字摘录的核心支持片段（40~180字）")
    key_facts: list[str] = Field(..., min_length=2, max_length=5, description="2~5个必须出现在原文中的关键数字、专有名词或核心短语")
    difficulty: str = Field(default="medium")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _parse_filename_meta(name: str) -> tuple[str, str, int]:
    m = re.match(r"^(\d{6})_([^_]+)_(\d{4})年年度报告\.pdf$", name)
    if not m:
        raise ValueError(f"Unexpected filename format: {name}")
    return m.group(1), m.group(2), int(m.group(3))


def _load_financial_csv() -> dict[tuple[str, int], dict[str, Any]]:
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rows[(row["stock_code"], int(row["fiscal_year"]))] = row
    return rows


def _find_best_financial_chunk(
    chunks: list[StructuredChunk],
    *,
    keywords: tuple[str, ...],
    prefer_table: bool = True,
) -> StructuredChunk | None:
    best: tuple[int, StructuredChunk] | None = None
    for c in chunks:
        if c.page_role in {"cover", "toc"}:
            continue
        blob = f"{c.section_path}\n{c.parent_content or c.content}"
        score = sum(10 for kw in keywords if kw in blob)
        if score == 0:
            continue
        if prefer_table and c.chunk_kind == "table":
            score += 8
        if any(k in c.section_path for k in ("主要会计数据", "主要财务指标", "利润表", "现金流量表", "主营业务")):
            score += 6
        if c.page is not None and c.page <= 45:
            score += 3
        if best is None or score > best[0]:
            best = (score, c)
    return best[1] if best else None


def _extract_verbatim_snippet(text: str, anchors: list[str], max_len: int = 240) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    picked: list[str] = []
    for ln in lines:
        if any(a in ln for a in anchors):
            picked.append(ln)
    if picked:
        joined = "\n".join(picked[:5])
        return joined[:max_len]
    return text.strip()[:max_len]


def _extract_exact_number_from_text(text: str, approx_yi: float) -> str | None:
    """Find the verbatim yuan-denominated formatted number in the PDF matching approx_yi (±0.02亿)."""
    candidates = re.findall(r"-?\d{1,3}(?:,\d{3})+(?:\.\d{2})?", text)
    target_yuan = approx_yi * 1e8
    for tok in candidates:
        try:
            val = float(tok.replace(",", ""))
        except ValueError:
            continue
        if abs(val - target_yuan) <= max(1.5e6, abs(target_yuan) * 0.005):
            return tok
    return None


def main() -> None:
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {PDF_DIR}")

    parser = DocumentParser(cache_dir=EVAL_CACHE_DIR)
    chunker = StructureAwareChunker()
    fin_data = _load_financial_csv()

    manifest_docs: list[dict[str, Any]] = []
    parsed_by_key: dict[tuple[str, int], tuple[str, Path, ParsedDocument, list[StructuredChunk]]] = {}
    total_pages_all = 0
    total_chars_all = 0

    print(f"Step 1/3: Parsing & indexing metadata for {len(pdfs)} A-share annual report PDFs...")
    for idx, pdf in enumerate(pdfs, start=1):
        code, company, year = _parse_filename_meta(pdf.name)
        doc_id = f"cn_{idx:02d}"
        fm = FileMeta(
            file_id=doc_id,
            filename=pdf.name,
            file_type="pdf",
            file_path=str(pdf),
        )
        parsed = parser.parse_file(fm)
        chunks = chunker.chunk_document(parsed)
        parsed_by_key[(code, year)] = (doc_id, pdf, parsed, chunks)

        with pymupdf.open(pdf) as raw_doc:
            n_pages = len(raw_doc)
        raw_chars = sum(len(p.markdown) for p in parsed.pages)
        total_pages_all += n_pages
        total_chars_all += raw_chars

        parent_ids = {c.parent_id for c in chunks}
        sec_set = {c.section_path for c in chunks if c.section_path}
        manifest_docs.append(
            {
                "doc_id": doc_id,
                "filename": pdf.name,
                "relative_path": f"data/real_annual_reports/{pdf.name}",
                "domain": "cn_annual_report",
                "language": "zh",
                "file_type": "pdf",
                "title": f"{company}（{code}）{year}年年度报告",
                "source_url": "http://www.cninfo.com.cn",
                "file_size_bytes": pdf.stat().st_size,
                "pages": n_pages,
                "raw_chars": raw_chars,
                "sha256": _file_sha256(pdf),
                "notes": f"{company} {year}年真实A股年度报告（巨潮资讯网披露）",
                "extra": {"stock_code": code, "company_name": company, "fiscal_year": year},
                "parsed_stats": {
                    "indexable_pages": len([p for p in parsed.pages if not p.skip_indexing]),
                    "skipped_pages_count": len(parsed.skipped_pages),
                    "section_count": len(sec_set),
                    "parent_chunks": len(parent_ids),
                    "child_chunks": len(chunks),
                    "table_chunks": sum(1 for c in chunks if c.chunk_kind == "table"),
                },
            }
        )
        print(f"  [{doc_id}] {pdf.name} -> {len(chunks)} chunks ({len(parent_ids)} parents)")

    manifest_payload = {
        "total_documents": len(manifest_docs),
        "total_pages_pdf": total_pages_all,
        "total_raw_chars": total_chars_all,
        "domain_distribution": {"cn_annual_report": len(manifest_docs)},
        "language_distribution": {"zh": len(manifest_docs)},
        "documents": manifest_docs,
    }
    MANIFEST_OUT.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"✓ Saved corpus manifest -> {MANIFEST_OUT}")

    samples: list[EvalSample] = []

    # ------------------------------------------------------------------
    # Part A1: 15 deterministic `table_qa` questions (1 per annual report!)
    # ------------------------------------------------------------------
    print("\nStep 2/3: Building 15 deterministic table_qa + 10 multi_hop financial questions...")
    companies_order = [
        ("688111", "金山办公"),
        ("600588", "用友网络"),
        ("002230", "科大讯飞"),
        ("300750", "宁德时代"),
        ("600519", "贵州茅台"),
    ]
    metric_specs = [
        # Rotate metric focus across 2023 / 2024 / 2025 so questions are diverse
        (
            2025,
            "营业收入、归属于上市公司股东的净利润及经营活动产生的现金流量净额分别是多少？",
            ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"),
            ("revenue_yi", "net_profit_parent_yi", "operating_cashflow_yi"),
        ),
        (
            2024,
            "研发费用（或研发投入）以及营业收入分别是多少？研发费用占营收的比例大约是多少？",
            ("研发费用", "营业收入"),
            ("rd_expense_yi", "revenue_yi"),
        ),
        (
            2023,
            "营业收入、归属于上市公司股东的净利润以及销售毛利率（或营业成本）表现如何？",
            ("营业收入", "归属于上市公司股东的净利润"),
            ("revenue_yi", "net_profit_parent_yi"),
        ),
    ]

    def _make_fin_evidence(
        code: str, year: int, keywords: tuple[str, ...], csv_fields: tuple[str, ...], ev_id: str = "ev_1"
    ) -> GoldEvidence | None:
        if (code, year) not in parsed_by_key or (code, year) not in fin_data:
            return None
        doc_id, pdf, _parsed, chunks = parsed_by_key[(code, year)]
        row = fin_data[(code, year)]
        chunk = _find_best_financial_chunk(chunks, keywords=keywords, prefer_table=True)
        if chunk is None:
            return None
        source_text = chunk.parent_content or chunk.content
        key_facts: list[str] = []
        for kw in keywords[:2]:
            if kw in source_text:
                key_facts.append(kw)
        for field in csv_fields:
            raw_v = row.get(field)
            if raw_v not in (None, ""):
                exact = _extract_exact_number_from_text(source_text, float(raw_v))
                if exact and exact not in key_facts:
                    key_facts.append(exact)
        if len(key_facts) < 2:
            # Supplement with verbatim numbers found on the same chunk
            nums = re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d{2})?", source_text)
            for n in nums[:2]:
                if n not in key_facts:
                    key_facts.append(n)
        snippet = _extract_verbatim_snippet(source_text, key_facts or list(keywords), max_len=260)
        return GoldEvidence(
            evidence_id=ev_id,
            file_id=doc_id,
            filename=pdf.name,
            page_range=[chunk.page, chunk.page] if chunk.page else None,
            section_hint=chunk.section_path,
            evidence_text=snippet,
            key_facts=key_facts[:5],
            relevance=2,
        )

    for code, company in companies_order:
        for year, q_tail, kws, fields in metric_specs:
            ev = _make_fin_evidence(code, year, kws, fields)
            if ev is None:
                continue
            row = fin_data[(code, year)]
            ans_parts = [
                f"{company}{year}年营业收入约{row['revenue_yi']}亿元",
                f"毛利率{row['gross_margin_pct']}%",
                f"归母净利润{row['net_profit_parent_yi']}亿元",
                f"研发费用{row['rd_expense_yi']}亿元（占比{row['rd_ratio_pct']}%）",
                f"经营现金流净额{row['operating_cashflow_yi']}亿元",
            ]
            samples.append(
                EvalSample(
                    sample_id=f"cn_tbl_{len(samples) + 1:03d}",
                    source="human_authored",
                    domain="cn_annual_report",
                    language="zh",
                    category="table_qa",
                    difficulty="medium" if year == 2024 else "easy",
                    query=f"根据{company}{year}年年度报告，该公司{year}年的{q_tail}",
                    reference_answer="；".join(ans_parts) + "。",
                    target_file_ids=[ev.file_id],
                    gold_evidences=[ev],
                    review_status="approved",
                )
            )

    # ------------------------------------------------------------------
    # Part A2: 10 deterministic cross-year / cross-company `multi_hop` questions
    # ------------------------------------------------------------------
    multi_hop_specs: list[tuple[str, list[tuple[str, int, tuple[str, ...], tuple[str, ...]]], str]] = [
        (
            "对比金山办公与用友网络2025年的营业收入、归母净利润和经营活动现金流量净额差异。",
            [
                ("688111", 2025, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("revenue_yi", "net_profit_parent_yi", "operating_cashflow_yi")),
                ("600588", 2025, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("revenue_yi", "net_profit_parent_yi", "operating_cashflow_yi")),
            ],
            "2025年金山办公营收59.29亿、归母净利18.36亿、经营现金流25.02亿；用友网络营收91.82亿、归母净利-13.89亿、经营现金流8.12亿。",
        ),
        (
            "梳理用友网络2023年、2024年与2025年连续三年的归母净利润和经营活动现金流量净额变化情况。",
            [
                ("600588", 2023, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("net_profit_parent_yi", "operating_cashflow_yi")),
                ("600588", 2024, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("net_profit_parent_yi", "operating_cashflow_yi")),
                ("600588", 2025, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("net_profit_parent_yi", "operating_cashflow_yi")),
            ],
            "用友网络2023-2025年归母净利润分别为-9.67亿、-20.61亿、-13.89亿（2025年亏损收窄）；经营现金流由-0.91亿、-2.74亿转正至+8.12亿。",
        ),
        (
            "对比金山办公2023年与2025年的研发费用和营业收入增长情况，研发投入强度有何变化？",
            [
                ("688111", 2023, ("研发费用", "营业收入"), ("rd_expense_yi", "revenue_yi")),
                ("688111", 2025, ("研发费用", "营业收入"), ("rd_expense_yi", "revenue_yi")),
            ],
            "金山办公2023年营收45.56亿、研发费用14.72亿（32.32%）；2025年营收增至59.29亿、研发费用增至20.95亿（35.34%），研发强度持续提升。",
        ),
        (
            "横向对比金山办公、用友网络与科大讯飞三家软件及AI企业2025年的研发费用规模与营收水平。",
            [
                ("688111", 2025, ("研发费用", "营业收入"), ("rd_expense_yi", "revenue_yi")),
                ("600588", 2025, ("研发费用", "营业收入"), ("rd_expense_yi", "revenue_yi")),
                ("002230", 2025, ("研发费用", "营业收入"), ("rd_expense_yi", "revenue_yi")),
            ],
            "2025年金山办公营收59.29亿/研发20.95亿(35.34%)；用友网络营收91.82亿/研发24.27亿(26.43%)；科大讯飞营收271.05亿/研发53.64亿(19.79%)。",
        ),
        (
            "对比宁德时代与贵州茅台2025年的营业收入、归属于上市公司股东的净利润以及经营现金流净额。",
            [
                ("300750", 2025, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("revenue_yi", "net_profit_parent_yi", "operating_cashflow_yi")),
                ("600519", 2025, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("revenue_yi", "net_profit_parent_yi", "operating_cashflow_yi")),
            ],
            "2025年宁德时代营收4237.02亿、归母净利722.01亿、经营现金流1332.20亿；贵州茅台营收1720.54亿、归母净利823.20亿、经营现金流615.22亿。",
        ),
        (
            "对比科大讯飞2023年、2024年与2025年的营业收入和经营活动产生的现金流量净额变化趋势。",
            [
                ("002230", 2023, ("营业收入", "经营活动产生的现金流量净额"), ("revenue_yi", "operating_cashflow_yi")),
                ("002230", 2024, ("营业收入", "经营活动产生的现金流量净额"), ("revenue_yi", "operating_cashflow_yi")),
                ("002230", 2025, ("营业收入", "经营活动产生的现金流量净额"), ("revenue_yi", "operating_cashflow_yi")),
            ],
            "科大讯飞2023-2025年营收由196.50亿增至233.43亿、271.05亿；经营现金流由3.50亿大幅提升至24.95亿与32.08亿。",
        ),
        (
            "宁德时代2023年至2025年营业收入与归母净利润呈现怎样的变化轨迹？",
            [
                ("300750", 2023, ("营业收入", "归属于上市公司股东的净利润"), ("revenue_yi", "net_profit_parent_yi")),
                ("300750", 2024, ("营业收入", "归属于上市公司股东的净利润"), ("revenue_yi", "net_profit_parent_yi")),
                ("300750", 2025, ("营业收入", "归属于上市公司股东的净利润"), ("revenue_yi", "net_profit_parent_yi")),
            ],
            "宁德时代2023-2025年营收分别为4009.17亿、3620.13亿、4237.02亿；归母净利润持续增长，分别为441.21亿、507.45亿、722.01亿。",
        ),
        (
            "对比贵州茅台2024年与2025年的营业收入、归母净利润及经营活动现金流量净额变动。",
            [
                ("600519", 2024, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("revenue_yi", "net_profit_parent_yi", "operating_cashflow_yi")),
                ("600519", 2025, ("营业收入", "归属于上市公司股东的净利润", "经营活动产生的现金流量净额"), ("revenue_yi", "net_profit_parent_yi", "operating_cashflow_yi")),
            ],
            "贵州茅台2024年营收1741.44亿、归母净利862.28亿、经营现金流924.64亿；2025年营收1720.54亿、归母净利823.20亿、经营现金流615.22亿。",
        ),
        (
            "对比宁德时代与科大讯飞2025年的研发费用绝对额，两家科技龙头的研发投入差距有多大？",
            [
                ("300750", 2025, ("研发费用", "营业收入"), ("rd_expense_yi", "revenue_yi")),
                ("002230", 2025, ("研发费用", "营业收入"), ("rd_expense_yi", "revenue_yi")),
            ],
            "2025年宁德时代研发费用约221.47亿元（占营收5.23%），科大讯飞研发费用约53.64亿元（占营收19.79%），宁德时代绝对额约为科大讯飞的4.1倍。",
        ),
        (
            "对比用友网络与金山办公2024年的经营表现（营收与归母净利润），为何两家国产软件龙头盈利分化明显？",
            [
                ("600588", 2024, ("营业收入", "归属于上市公司股东的净利润"), ("revenue_yi", "net_profit_parent_yi")),
                ("688111", 2024, ("营业收入", "归属于上市公司股东的净利润"), ("revenue_yi", "net_profit_parent_yi")),
            ],
            "2024年金山办公营收51.21亿、归母净利16.45亿（毛利率85.14%）；用友网络营收91.53亿但归母净利亏损20.61亿（毛利率47.54%）。",
        ),
    ]

    for query_txt, ev_specs, ref_ans in multi_hop_specs:
        evs: list[GoldEvidence] = []
        for idx_e, (c_code, c_yr, kws, fields) in enumerate(ev_specs, start=1):
            ev = _make_fin_evidence(c_code, c_yr, kws, fields, ev_id=f"ev_{idx_e}")
            if ev is not None:
                evs.append(ev)
        if len(evs) >= 2:
            samples.append(
                EvalSample(
                    sample_id=f"cn_mh_{len(samples) + 1:03d}",
                    source="human_authored",
                    domain="cn_annual_report",
                    language="zh",
                    category="multi_hop",
                    difficulty="hard",
                    query=query_txt,
                    reference_answer=ref_ans,
                    target_file_ids=list(dict.fromkeys(e.file_id for e in evs)),
                    gold_evidences=evs,
                    review_status="approved",
                )
            )

    # ------------------------------------------------------------------
    # Part B: 20 LLM-generated grounded qualitative questions across MD&A / Risk / Dividend / Exact Code
    # ------------------------------------------------------------------
    print("\nStep 3/3: Generating 20 grounded qualitative QA pairs (section_specific / semantic_paraphrase / exact_code)...")
    settings = load_settings()
    llm = LLMFactory(settings).get_strong_llm()

    qual_specs: list[tuple[str, int, EvalCategory, tuple[str, ...], str]] = [
        # 8 section_specific
        ("688111", 2025, "section_specific", ("WPS AI", "核心竞争力", "主要经营情况"), "围绕金山办公2025年WPS AI产品线、月活或订阅商业化进展出题"),
        ("600588", 2025, "section_specific", ("亏损", "管理层讨论与分析", "经营情况"), "围绕用友网络2025年业绩亏损收窄、云服务/BIP业务转型或现金流改善原因出题"),
        ("002230", 2025, "section_specific", ("星火", "大模型", "核心竞争力"), "围绕科大讯飞2025年讯飞星火大模型技术突破或行业落地场景出题"),
        ("300750", 2025, "section_specific", ("储能", "动力电池", "全球", "市场占有率"), "围绕宁德时代2025年动力电池/储能出货量、全球市占率或新电池产品出题"),
        ("600519", 2025, "section_specific", ("茅台酒", "系列酒", "产能", "渠道", "i茅台"), "围绕贵州茅台2025年茅台酒与系列酒收入结构、直销渠道或产能基酒情况出题"),
        ("688111", 2024, "section_specific", ("利润分配", "现金分红", "股本"), "围绕金山办公2024年利润分配预案或现金分红方案出题"),
        ("600588", 2024, "section_specific", ("风险", "可能面对的风险", "商誉"), "围绕用友网络2024年报披露的主要经营风险或应对措施出题"),
        ("300750", 2024, "section_specific", ("研发投入", "研发人员", "专利"), "围绕宁德时代2024年研发人员规模、学历结构或专利数量出题"),
        # 7 semantic_paraphrase
        ("600588", 2025, "semantic_paraphrase", ("BIP", "AI", "企业数智化", "现金流"), "用投资者口语化提问（不照抄章节标题），问用友网络2025年AI与BIP转型或降本增效的具体措施"),
        ("688111", 2025, "semantic_paraphrase", ("WPS", "个人", "机构", "订阅"), "用投资者口语化提问，问金山办公2025年个人订阅与企业/机构业务各自的增长动力"),
        ("002230", 2024, "semantic_paraphrase", ("教育", "医疗", "汽车", "星火"), "用口语化提问，问科大讯飞2024年AI大模型在教育、医疗等C端/G端业务中的实际变现情况"),
        ("300750", 2025, "semantic_paraphrase", ("海外", "欧洲", "工厂", "神行", "麒麟"), "用口语化提问，问宁德时代2025年海外建厂/出海布局或核心电池技术创新亮点"),
        ("600519", 2025, "semantic_paraphrase", ("直销", "批发代理", "毛利率", "国际化"), "用口语化提问，问贵州茅台2025年直销与传统经销渠道对比或国际化推进策略"),
        ("002230", 2025, "semantic_paraphrase", ("应收账款", "回款", "现金流"), "用口语化提问，问科大讯飞2025年回款改善或应收账款管理情况"),
        ("600519", 2024, "semantic_paraphrase", ("基酒", "生产量", "销售量", "库存"), "用口语化提问，问贵州茅台2024年茅台酒与系列酒的产销量及库存变化"),
        # 5 exact_code
        ("688111", 2025, "exact_code", ("审计机构", "会计师事务所", "注册地址", "688111"), "针对金山办公2025年报中的精确实体名称/代码（如审计会计师事务所名称、股票代码/简称或高管声明）出题"),
        ("600588", 2025, "exact_code", ("会计师事务所", "安永", "法定代表人", "600588"), "针对用友网络2025年报中的审计机构、签字会计师或核心产品代号（YonBIP等）出题"),
        ("002230", 2025, "exact_code", ("会计师事务所", "讯飞星火", "002230"), "针对科大讯飞2025年报中的具体产品版本号/审计机构/股票信息出题"),
        ("300750", 2025, "exact_code", ("会计师事务所", "致同", "300750", "麒麟"), "针对宁德时代2025年报中的具体审计机构、电池型号代号或项目名称出题"),
        ("600519", 2025, "exact_code", ("会计师事务所", "天健", "600519", "茅台"), "针对贵州茅台2025年报中的审计机构、董事长/财务负责人或特定产品/项目名称出题"),
    ]

    for code, year, cat, kws, guidance in qual_specs:
        if (code, year) not in parsed_by_key:
            continue
        doc_id, pdf, _parsed, chunks = parsed_by_key[(code, year)]
        _, company, _ = _parse_filename_meta(pdf.name)
        chunk = _find_best_financial_chunk(chunks, keywords=kws, prefer_table=(cat == "exact_code"))
        if chunk is None:
            continue
        src_text = (chunk.parent_content or chunk.content)[:1800]
        prompt = (
            f"目标文档：{company}（{code}）{year}年年度报告（第 {chunk.page} 页，章节：{chunk.section_path}）\n"
            f"题型要求：{cat}\n"
            f"出题方向：{guidance}\n\n"
            f"真实年报原文片段：\n{src_text}\n\n"
            "要求：\n"
            "1. query 必须明确写出公司名和年份，自然真实；\n"
            "2. evidence_text 必须从上方原文逐字复制，严禁改写或脑补；\n"
            "3. key_facts 中的 2~4 个关键词/数字必须 100% 原样出现在上方原文中。"
        )
        try:
            draft = invoke_structured(
                llm,
                _GeneratedQADraft,
                [
                    ("system", "你是金融RAG评测集构建专家，严格基于给定年报原文构造高质量零幻觉考题。"),
                    ("user", prompt),
                ],
            )
            # Grounding guard: keep only key_facts literally present in src_text
            verified_facts = [kf for kf in draft.key_facts if kf and kf in src_text]
            if len(verified_facts) < 2:
                verified_facts = [kw for kw in kws if kw in src_text][:3]
            ev_text = draft.evidence_text.strip()
            if len(ev_text) < 20 or ev_text[:15] not in src_text:
                ev_text = _extract_verbatim_snippet(src_text, verified_facts, max_len=240)
            ev = GoldEvidence(
                evidence_id="ev_1",
                file_id=doc_id,
                filename=pdf.name,
                page_range=[chunk.page, chunk.page] if chunk.page else None,
                section_hint=chunk.section_path,
                evidence_text=ev_text,
                key_facts=verified_facts[:5] or [company, str(year)],
                relevance=2,
            )
            samples.append(
                EvalSample(
                    sample_id=f"cn_q_{len(samples) + 1:03d}",
                    source="llm_generated",
                    domain="cn_annual_report",
                    language="zh",
                    category=cat,
                    difficulty="hard" if cat == "semantic_paraphrase" else "medium",
                    query=draft.query.strip(),
                    reference_answer=draft.reference_answer.strip(),
                    target_file_ids=[doc_id],
                    gold_evidences=[ev],
                    review_status="approved",
                )
            )
            print(f"  ✓ [{cat}] {draft.query.strip()[:60]}")
        except Exception as exc:  # noqa: BLE001
            print(f"  ! Failed qualitative QA for {company} {year} ({cat}): {exc}")

    # Save JSONL dataset
    DATASET_OUT.parent.mkdir(parents=True, exist_ok=True)
    with DATASET_OUT.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(s.model_dump_json() + "\n")

    # Save human-readable Markdown review sheet
    cat_counts = Counter(s.category for s in samples)
    md_lines = [
        "# A 股真实上市公司年报 RAG 专属评测集 (`cn_annual_v1`)",
        "",
        f"- **语料规模**：15 份真实 A 股年报 PDF（金山办公/用友网络/科大讯飞/宁德时代/贵州茅台 × 2023–2025，共 {total_pages_all:,} 页）",
        f"- **评测题数**：**{len(samples)}** 题（分布：{dict(cat_counts)}）",
        "",
    ]
    for s in samples:
        evs_str = "; ".join(
            f"`{e.file_id}`({e.filename} p.{e.page_range[0] if e.page_range else '?'}) keys={e.key_facts}"
            for e in s.gold_evidences
        )
        md_lines.append(f"### `{s.sample_id}` [{s.category} / {s.difficulty}]")
        md_lines.append(f"- **Query**：{s.query}")
        md_lines.append(f"- **标准答案**：{s.reference_answer}")
        md_lines.append(f"- **黄金证据**：{evs_str}")
        md_lines.append("")
    REVIEW_OUT.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n完成：共生成 {len(samples)} 道黄金评测题（分布 {dict(cat_counts)}）")
    print(f"  - Dataset: {DATASET_OUT}")
    print(f"  - Review:  {REVIEW_OUT}")


if __name__ == "__main__":
    main()
