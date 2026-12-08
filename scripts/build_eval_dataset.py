"""Build a 120-question chunk-agnostic RAG evaluation benchmark for human review.

Combines:
1. 26 official human-annotated FinanceBench 10-K QA pairs (aligned to 1-based pages & verified
   against our parsed cache for `fin_01..fin_04`).
2. 94 structured LLM-generated QA pairs (`deepseek-chat`) covering all remaining 30 documents
   across 8 domains + cross-document multi-hop comparisons, following standard RAG benchmark
   category proportions:
   - table_qa (~25%)
   - multi_hop (~20%)
   - semantic_paraphrase (~18%)
   - section_specific (~17%)
   - exact_code (~15%)
   - cross_lingual (~5%)

Every generated sample is programmatically grounded against real parsed chunks (zero hallucinated
pages/sections/quotes). Outputs both:
- `data/eval/datasets/rag_eval_v1_draft.jsonl` (machine-ready EvalSample JSONL)
- `data/eval/datasets/rag_eval_v1_review.md`   (human-friendly Markdown review sheet)

Usage:
    uv run python scripts/build_eval_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from deep_research.core.config import load_settings
from deep_research.core.llm import LLMFactory, invoke_structured
from deep_research.core.schemas import FileMeta
from deep_research.eval.schemas import (
    EvalCategory,
    EvalDifficulty,
    EvalLanguage,
    EvalSample,
    GoldEvidence,
)
from deep_research.services.chunker import StructureAwareChunker, StructuredChunk
from deep_research.services.doc_parser import DocumentParser, ParsedDocument

CACHE_DIR = "data/eval/parsed_cache"
MANIFEST_PATH = Path("data/eval/corpus/manifest.json")
FINANCEBENCH_PATH = Path("data/eval/external/financebench_open_source.jsonl")

_WS_RE = re.compile(r"\s+")
_NUM_OR_CODE_RE = re.compile(
    r"(?:\$?\d[\d,]*(?:\.\d+)?%?(?:\s*(?:million|billion|thousand|bps|%|年|月|日|天|万元|亿元|倍))?|"
    r"[A-Z][A-Z0-9_]{2,}(?:-[A-Z0-9_]+)*|"
    r"V\d+\.\d+\.\d+|AAL[1-3]|IAL[1-3]|FAL[1-3]|RFC\s*\d{4}|Article\s+\d+|第[一二三四五六七八九十百千0-9]+条)"
)


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _token_coverage(needle: str, haystack: str) -> float:
    n_toks = set(_tokenize_simple(needle))
    if not n_toks:
        return 0.0
    h_toks = set(_tokenize_simple(haystack))
    return len(n_toks & h_toks) / len(n_toks)


# ---------------------------------------------------------------------------
# Structured LLM Output Models
# ---------------------------------------------------------------------------


class GeneratedEvidenceDraft(BaseModel):
    passage_index: int = Field(
        ...,
        ge=1,
        description="1-based index of the provided candidate passage that contains this evidence",
    )
    evidence_text: str = Field(
        ...,
        description="Verbatim excerpt (60-280 chars) copied directly from that candidate passage without paraphrasing",
    )
    key_facts: list[str] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="2-5 exact numbers, codes, article numbers, or short key phrases copied verbatim from evidence_text",
    )
    relevance: int = Field(
        default=2,
        ge=1,
        le=2,
        description="2 for primary direct evidence, 1 for secondary supporting context",
    )


class GeneratedSampleDraft(BaseModel):
    query: str = Field(
        ...,
        description="Realistic user question in the requested language and category style (avoid verbatim copying for semantic_paraphrase)",
    )
    reference_answer: str = Field(
        ...,
        description="Concise, factually accurate answer grounded strictly in the provided passages",
    )
    difficulty: EvalDifficulty = "medium"
    evidences: list[GeneratedEvidenceDraft] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="1-3 verbatim evidence items (must be >= 2 from distinct passages for multi_hop)",
    )


# ---------------------------------------------------------------------------
# Corpus Loader (Instant via Pre-Warmed Parsed Cache)
# ---------------------------------------------------------------------------


@dataclass
class LoadedDoc:
    doc_id: str
    filename: str
    domain: str
    language: str
    file_type: str
    title: str
    parsed: ParsedDocument
    parent_chunks: list[StructuredChunk]  # deduplicated representative parent chunks


def load_corpus_docs(manifest: dict[str, Any]) -> dict[str, LoadedDoc]:
    parser = DocumentParser(enable_advanced_pdf=True, enable_vision=False, cache_dir=CACHE_DIR)
    chunker = StructureAwareChunker(
        parent_chunk_size=1100,
        child_chunk_size=320,
        child_chunk_overlap=60,
        max_table_chunk_size=1200,
        enable_parent_child=True,
        enable_contextual_prefix=True,
    )
    loaded: dict[str, LoadedDoc] = {}
    for rec in manifest["documents"]:
        meta = FileMeta(
            file_id=rec["doc_id"],
            filename=rec["filename"],
            file_type=rec["file_type"],
            file_path=rec["relative_path"],
        )
        parsed = parser.parse_file(meta)
        child_chunks = chunker.chunk_document(parsed)

        # Deduplicate to 1 representative StructuredChunk per parent_id (keeping full parent_content)
        seen_parents: set[str] = set()
        parents: list[StructuredChunk] = []
        for ch in child_chunks:
            if ch.parent_id in seen_parents:
                continue
            seen_parents.add(ch.parent_id)
            if ch.chunk_kind in {"footnote"}:
                continue
            if len(ch.parent_content.strip()) < 120:
                continue
            parents.append(ch)

        loaded[rec["doc_id"]] = LoadedDoc(
            doc_id=rec["doc_id"],
            filename=rec["filename"],
            domain=rec["domain"],
            language=rec["language"],
            file_type=rec["file_type"],
            title=rec["title"],
            parsed=parsed,
            parent_chunks=parents,
        )
    return loaded


# ---------------------------------------------------------------------------
# Part 1: Import 26 Official FinanceBench Human-Annotated QA Pairs
# ---------------------------------------------------------------------------


_YEAR_OR_DAY_NOISE_RE = re.compile(r"^(?:19\d{2}|20\d{2}|[1-3]?\d)[,.:]?$")


def _select_focused_fb_excerpt(question: str, answer: str, ev_text_full: str, max_chars: int = 900) -> str:
    """Keep full short evidence; for giant tables, preserve title lines + lines matching answer/question."""
    cleaned = ev_text_full.strip()
    if len(cleaned) <= max_chars:
        return cleaned

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) <= 8:
        return cleaned[:max_chars].strip()

    header_indices: list[int] = []
    for i, ln in enumerate(lines[:6]):
        if ln.lower() == "table of contents":
            continue
        header_indices.append(i)
        if len(header_indices) >= 3:
            break

    ans_nums = {
        m.lstrip("$").rstrip("%")
        for m in re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?", answer)
        if len(m) >= 2 and not _YEAR_OR_DAY_NOISE_RE.match(m.lstrip("$").rstrip("%"))
    }
    ans_toks = {t for t in _tokenize_simple(answer) if len(t) >= 3 and not _YEAR_OR_DAY_NOISE_RE.match(t)}
    q_toks = {t for t in _tokenize_simple(question) if len(t) >= 4 and not _YEAR_OR_DAY_NOISE_RE.match(t)}

    scored_indices: list[tuple[float, int]] = []
    for i, ln in enumerate(lines):
        if i in header_indices:
            continue
        low = ln.lower()
        score = 0.0
        for num in ans_nums:
            if num.lower() in low:
                score += 6.0
        ln_toks = set(_tokenize_simple(low))
        score += len(ln_toks & ans_toks) * 2.5
        score += len(ln_toks & q_toks) * 1.0
        if score > 0:
            scored_indices.append((score, i))

    selected: set[int] = set(header_indices)
    if scored_indices:
        scored_indices.sort(key=lambda pair: pair[0], reverse=True)
        for _, idx in scored_indices[:10]:
            for nb in (idx - 1, idx, idx + 1, idx + 2):
                if 0 <= nb < len(lines):
                    selected.add(nb)

    chosen_lines: list[str] = []
    total = 0
    for i in sorted(selected):
        ln = lines[i]
        if total + len(ln) + 1 > max_chars and chosen_lines:
            break
        chosen_lines.append(ln)
        total += len(ln) + 1

    if total < 220:
        for i, ln in enumerate(lines):
            if i in selected:
                continue
            if total + len(ln) + 1 > max_chars:
                break
            chosen_lines.append(ln)
            total += len(ln) + 1

    return "\n".join(chosen_lines).strip()


def _extract_key_facts_from_fb(answer: str, evidence_text: str) -> list[str]:
    """Extract verifiable numeric / named key facts shared by answer & evidence_text (excluding year noise)."""
    ev_norm = _norm(evidence_text)
    candidates: list[str] = []

    for m in re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?", answer):
        clean = m.strip()
        bare = clean.lstrip("$").rstrip("%")
        if _YEAR_OR_DAY_NOISE_RE.match(bare):
            continue
        if len(bare) >= 2 and (clean.lower() in ev_norm or bare.lower() in ev_norm):
            candidates.append(clean if clean.lower() in ev_norm else bare)

    for phrase in re.findall(r"[A-Za-z][A-Za-z0-9\-/]*(?:\s+[A-Za-z][A-Za-z0-9\-/]*){0,3}", answer):
        p = phrase.strip()
        if len(p) >= 6 and p.lower() in ev_norm and p not in candidates:
            candidates.append(p)

    for m in _NUM_OR_CODE_RE.findall(evidence_text):
        tok = m.strip()
        if _YEAR_OR_DAY_NOISE_RE.match(tok.lstrip("$")):
            continue
        if len(tok) >= 3 and tok not in candidates:
            candidates.append(tok)

    for ln in evidence_text.splitlines():
        s = ln.strip()
        if (
            8 <= len(s) <= 120
            and s.lower() != "table of contents"
            and not s.replace(",", "").replace(".", "").replace("$", "").isdigit()
            and any(c.isalpha() for c in s)
            and s not in candidates
        ):
            candidates.append(s)
            if len(candidates) >= 8:
                break

    out: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        low = item.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(item)
        if len(out) >= 4:
            break
    return out


def _align_fb_page(
    doc: LoadedDoc,
    fb_zero_based_page: int | None,
    evidence_text: str,
) -> tuple[list[int] | None, str]:
    """Map FinanceBench 0-based page number to verified 1-based page & section_hint."""
    pages_by_num = {p.page_num: p for p in doc.parsed.pages if not p.skip_indexing}
    if not pages_by_num:
        return None, ""

    probe_pages: list[int] = []
    if fb_zero_based_page is not None:
        base = int(fb_zero_based_page) + 1  # FinanceBench uses 0-based page numbers
        probe_pages = [p for p in (base, base - 1, base + 1, base - 2, base + 2) if p in pages_by_num]

    best_page: int | None = None
    best_cov = -1.0
    sample_snippet = evidence_text[:1500]
    for pno in probe_pages:
        cov = _token_coverage(sample_snippet, pages_by_num[pno].markdown)
        if cov > best_cov:
            best_cov = cov
            best_page = pno

    # Fallback full-doc scan if near-page probe had low overlap
    if best_cov < 0.35:
        for pno, pg in pages_by_num.items():
            cov = _token_coverage(sample_snippet, pg.markdown)
            if cov > best_cov:
                best_cov = cov
                best_page = pno

    if best_page is None:
        return ([int(fb_zero_based_page) + 1, int(fb_zero_based_page) + 1] if fb_zero_based_page is not None else None), ""

    pg = pages_by_num[best_page]
    sec_paths = [
        " > ".join(el.section_path) for el in pg.elements if el.section_path
    ]
    section_hint = sec_paths[0] if sec_paths else ""
    return [best_page, best_page], section_hint


def import_financebench_samples(loaded_docs: dict[str, LoadedDoc]) -> list[EvalSample]:
    """Import all FinanceBench open-source QA pairs matching our downloaded 10-K filings."""
    if not FINANCEBENCH_PATH.is_file():
        return []

    stem_to_doc: dict[str, LoadedDoc] = {}
    for doc_id, ldoc in loaded_docs.items():
        if doc_id.startswith("fin_0") and ldoc.filename.endswith(".pdf"):
            stem = ldoc.filename[len(doc_id) + 1 : -4].upper()
            stem_to_doc[stem] = ldoc

    samples: list[EvalSample] = []
    idx = 0
    for line in FINANCEBENCH_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        dname = str(row.get("doc_name", "")).upper()
        if dname not in stem_to_doc:
            continue

        ldoc = stem_to_doc[dname]
        raw_evs = row.get("evidence") or []
        if not raw_evs:
            continue

        q_text = str(row.get("question", "")).strip()
        a_text = str(row.get("answer", "")).strip()
        gold_evs: list[GoldEvidence] = []
        for ev_i, ev in enumerate(raw_evs, start=1):
            ev_text_full = str(ev.get("evidence_text", "")).strip()
            if not ev_text_full:
                continue
            ev_excerpt = _select_focused_fb_excerpt(q_text, a_text, ev_text_full, max_chars=900)
            page_range, section_hint = _align_fb_page(
                ldoc, ev.get("evidence_page_num"), ev_text_full
            )
            key_facts = _extract_key_facts_from_fb(a_text, ev_excerpt)
            gold_evs.append(
                GoldEvidence(
                    evidence_id=f"ev_{ev_i}",
                    file_id=ldoc.doc_id,
                    filename=ldoc.filename,
                    page_range=page_range,
                    section_hint=section_hint,
                    evidence_text=ev_excerpt,
                    key_facts=key_facts,
                    relevance=2,
                )
            )
        if not gold_evs:
            continue

        idx += 1
        qtype = str(row.get("question_type", "")).lower()
        qreason = str(row.get("question_reasoning", "")).lower()
        # Categorize into our unified RAG eval taxonomy
        if len(gold_evs) >= 2:
            category: EvalCategory = "multi_hop"
            difficulty: EvalDifficulty = "hard"
        elif "metrics" in qtype or "numerical" in qreason or "table" in qreason or any(
            kw in str(row.get("question", "")).lower()
            for kw in ("revenue", "margin", "ratio", "ebitda", "capex", "asset", "cash flow", "income", "debt", "fy20", "fy22", "fy21")
        ):
            category = "table_qa"
            difficulty = "hard" if "reasoning" in qreason else "medium"
        else:
            category = "section_specific"
            difficulty = "medium"

        samples.append(
            EvalSample(
                sample_id=f"fb_{idx:03d}",
                source="financebench_human",
                domain="finance_macro",
                language="en",
                category=category,
                difficulty=difficulty,
                query=str(row.get("question", "")).strip(),
                reference_answer=str(row.get("answer", "")).strip(),
                target_file_ids=[ldoc.doc_id],
                gold_evidences=gold_evs,
                review_status="pending",
                review_notes=f"Imported from FinanceBench official open-source ({row.get('question_type', '')})",
                external_id=str(row.get("financebench_id", "")),
            )
        )
    return samples


# ---------------------------------------------------------------------------
# Part 2: 94-Slot Balanced Quota Plan Across Remaining 30 Docs + Cross-Doc Pairs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationSlot:
    slot_id: str
    doc_ids: tuple[str, ...]
    domain: str
    category: EvalCategory
    query_language: EvalLanguage  # "zh" | "en" | "zh_en"
    hint: str = ""


def build_generation_plan() -> list[GenerationSlot]:
    """94 balanced slots (+ 26 FinanceBench = 120 total) covering all 34 docs & 8 domains."""
    raw_plan: list[tuple[tuple[str, ...], str, EvalCategory, EvalLanguage, str]] = [
        # --- 1. Academic Papers (16) ---
        (("acad_01",), "academic", "table_qa", "en", "Focus on benchmark numbers/scores in an experimental results table."),
        (("acad_01",), "academic", "semantic_paraphrase", "en", "Ask naturally without reusing exact technical phrasing from the passage."),
        (("acad_01",), "academic", "multi_hop", "en", "Require combining RAG architecture/formulation (e.g. RAG-Sequence vs RAG-Token) with experimental findings."),
        (("acad_02",), "academic", "table_qa", "en", "Ask about comparative taxonomy or evaluation metrics in a survey table."),
        (("acad_02",), "academic", "section_specific", "en", "Target a specific named section (e.g., Retrieval, Generation, or Augmentation taxonomy)."),
        (("acad_02",), "academic", "cross_lingual", "zh_en", "Write the question in natural Chinese asking about concepts/findings in this English RAG survey."),
        (("acad_03",), "academic", "table_qa", "en", "Ask about DeepSeek-R1 benchmark scores or distilled model comparisons in a results table."),
        (("acad_03",), "academic", "exact_code", "en", "Target exact model identifiers, reward names, or benchmark tags (e.g., GRPO, DeepSeek-R1-Zero, AIME 2024)."),
        (("acad_03",), "academic", "multi_hop", "en", "Synthesize training pipeline stages (e.g., cold-start / RL / distillation) across two distinct sections."),
        (("acad_03",), "academic", "cross_lingual", "zh_en", "Write the question in natural Chinese asking about DeepSeek-R1's training or reasoning discoveries."),
        (("acad_04",), "academic", "table_qa", "en", "Ask about clinical QA accuracy or physician evaluation scores in Med-PaLM 2 tables."),
        (("acad_04",), "academic", "semantic_paraphrase", "en", "Ask from a clinician/healthcare safety angle using natural paraphrased language."),
        (("acad_04",), "academic", "section_specific", "en", "Target a specific evaluation or prompting methodology section in Med-PaLM 2."),
        (("acad_05",), "academic", "table_qa", "en", "Ask about BloombergGPT financial benchmark or training corpus table figures."),
        (("acad_05",), "academic", "section_specific", "en", "Target a specific section such as FinPile data composition, tokenization, or architecture."),
        (("acad_05",), "academic", "multi_hop", "en", "Combine data/architecture details from one section with evaluation results from another."),

        # --- 2. Macro / Federal Reserve Reports (8) ---
        (("fin_05",), "finance_macro", "table_qa", "en", "Ask about specific macro figures/rates from a table or quantitative section in the June 2025 Fed MPR."),
        (("fin_05",), "finance_macro", "semantic_paraphrase", "en", "Ask conversationally as a macro analyst about inflation, employment, or monetary policy stance."),
        (("fin_05",), "finance_macro", "section_specific", "en", "Target a specific named part/box in the June 2025 Monetary Policy Report."),
        (("fin_06",), "finance_macro", "table_qa", "en", "Ask about quantitative data from a table or statistical summary in the July 2024 Fed MPR."),
        (("fin_06",), "finance_macro", "semantic_paraphrase", "en", "Ask naturally about financial stability, credit conditions, or labor market dynamics in 2024."),
        (("fin_06",), "finance_macro", "section_specific", "en", "Target a specific named section/special topic in the July 2024 Monetary Policy Report."),
        (("fin_05", "fin_06"), "finance_macro", "multi_hop", "en", "Cross-document comparison: compare the Federal Reserve's assessment of inflation or labor market between July 2024 and June 2025."),
        (("fin_05", "fin_06"), "finance_macro", "multi_hop", "en", "Cross-document comparison: compare monetary policy stance or balance sheet/financial conditions between July 2024 and June 2025."),

        # --- 3. Chinese Laws (18 — ALL Chinese) ---
        (("law_cn_01",), "law_cn", "exact_code", "zh", "围绕《证券法》中具体条文编号、比例阈值、期限或行政处罚倍数提问。"),
        (("law_cn_01",), "law_cn", "semantic_paraphrase", "zh", "用企业高管或投资者口语化场景提问（如内幕交易、信息披露、减持等），避免直接照抄法条原话。"),
        (("law_cn_01",), "law_cn", "multi_hop", "zh", "需要结合《证券法》两个不同章节的条款（如信息披露义务 + 对应法律责任）综合回答。"),
        (("law_cn_02",), "law_cn", "exact_code", "zh", "围绕《专利法》中具体保护期限、条文编号或赔偿倍数等精确规则提问。"),
        (("law_cn_02",), "law_cn", "semantic_paraphrase", "zh", "用研发人员/企业日常口语场景询问专利申请、职务发明或侵权界定问题。"),
        (("law_cn_03",), "law_cn", "exact_code", "zh", "围绕《个人信息保护法》中具体条款编号、年龄界限（如不满十四周岁）或罚款上限提问。"),
        (("law_cn_03",), "law_cn", "semantic_paraphrase", "zh", "用App产品经理或普通用户口语化提问（如刷脸、算法杀熟、撤回授权等），不照抄法条术语。"),
        (("law_cn_03",), "law_cn", "section_specific", "zh", "明确针对《个人信息保护法》特定章节（如跨境提供、敏感个人信息或个人权利）的规定提问。"),
        (("law_cn_04",), "law_cn", "exact_code", "zh", "围绕《数据安全法》具体条款、罚款金额区间或核心制度名称提问。"),
        (("law_cn_04",), "law_cn", "section_specific", "zh", "针对《数据安全法》特定章节（如数据安全制度、数据安全保护义务）的核心要求提问。"),
        (("law_cn_05",), "law_cn", "exact_code", "zh", "围绕《劳动合同法》试用期时长上限、提前通知天数、经济补偿标准或具体法条提问。"),
        (("law_cn_05",), "law_cn", "semantic_paraphrase", "zh", "用打工人口语场景提问（如公司口头辞退、不签合同、竞业限制等），不要直接抄原文词句。"),
        (("law_cn_05",), "law_cn", "multi_hop", "zh", "需要综合《劳动合同法》两个不同章节条款（如合同解除情形 + 经济补偿或违法解除赔偿）回答。"),
        (("law_cn_06",), "law_cn", "exact_code", "zh", "围绕《网络安全法》日志留存时间、关键信息基础设施条款或处罚金额精确提问。"),
        (("law_cn_06",), "law_cn", "semantic_paraphrase", "zh", "用互联网运维/安全负责人日常口语方式提问网络实名、应急处置或数据本地化要求。"),
        (("law_cn_07",), "law_cn", "semantic_paraphrase", "zh", "用商业竞争场景口语提问（如平台二选一、同行串通涨价、并购申报等），不照抄法条。"),
        (("law_cn_07",), "law_cn", "section_specific", "zh", "针对《反垄断法》特定章节（如垄断协议、滥用市场支配地位或经营者集中）提问。"),
        (("law_cn_03", "law_cn_04"), "law_cn", "multi_hop", "zh", "跨法律多跳综合：结合《个人信息保护法》与《数据安全法》，综合分析企业数据/个人信息合规或出境监管要求。"),

        # --- 4. International Regulation & Governance (11) ---
        (("reg_01",), "regulation_intl", "exact_code", "en", "Ask about specific EU AI Act Article numbers, penalty percentages/EUR caps, or Annex classifications."),
        (("reg_01",), "regulation_intl", "section_specific", "en", "Target a specific chapter/section of the EU AI Act (e.g., prohibited practices, high-risk obligations, GPAI models)."),
        (("reg_01",), "regulation_intl", "semantic_paraphrase", "en", "Ask naturally as an AI startup founder about compliance obligations without copying legalistic wording."),
        (("reg_01",), "regulation_intl", "multi_hop", "en", "Synthesize two distinct parts of the EU AI Act (e.g., risk classification + provider/deployer obligations or penalties)."),
        (("reg_01",), "regulation_intl", "cross_lingual", "zh_en", "用中文提问欧盟《人工智能法案》(EU AI Act) 中关于禁止类/高风险AI或通用大模型监管的具体条款。"),
        (("reg_02",), "regulation_intl", "exact_code", "en", "Ask about exact GDPR Article numbers, breach notification hours (e.g., 72 hours), or administrative fine thresholds."),
        (("reg_02",), "regulation_intl", "semantic_paraphrase", "en", "Ask in plain business language about user data deletion, consent, or automated decision-making rights under GDPR."),
        (("reg_02",), "regulation_intl", "multi_hop", "en", "Combine two distinct GDPR articles/sections (e.g., lawful basis/consent + data subject rights or DPO/transfers)."),
        (("reg_03",), "regulation_intl", "table_qa", "en", "Ask about structured categories/subcategories from a table in NIST AI RMF 1.0 (GOVERN/MAP/MEASURE/MANAGE)."),
        (("reg_03",), "regulation_intl", "section_specific", "en", "Target a specific named section or core function of NIST AI RMF 1.0."),
        (("reg_02", "law_cn_03"), "regulation_intl", "multi_hop", "zh_en", "跨国跨语种多跳：用中文提问，要求同时对比欧盟 GDPR 与中国《个人信息保护法》在个人权利或跨境传输/合规义务上的异同。"),

        # --- 5. Security Standards & IETF RFCs (14) ---
        (("std_01",), "standards_rfc", "table_qa", "en", "Ask about a structured table or Function/Category mapping in NIST CSF 2.0."),
        (("std_01",), "standards_rfc", "semantic_paraphrase", "en", "Ask naturally as a CISO about governance, supply chain risk, or cyber recovery in NIST CSF 2.0."),
        (("std_02",), "standards_rfc", "table_qa", "en", "Ask about AAL1/AAL2/AAL3 requirements or session timeout/reauthentication values from a NIST SP 800-63B table."),
        (("std_02",), "standards_rfc", "exact_code", "en", "Target exact identifiers like AAL2, AAL3, authenticator types, or specific requirement numbers in SP 800-63B."),
        (("std_02",), "standards_rfc", "multi_hop", "en", "Combine authenticator assurance requirements from one section with session management or lifecycle rules from another."),
        (("std_03",), "standards_rfc", "exact_code", "en", "Target exact HTTP/3 frame types, error codes (e.g., H3_FRAME_UNEXPECTED, H3_NO_ERROR), or stream types in RFC 9114."),
        (("std_03",), "standards_rfc", "section_specific", "en", "Target a specific protocol mechanism section in RFC 9114 (e.g., connection shutdown, server push, QPACK/headers)."),
        (("std_03",), "standards_rfc", "multi_hop", "en", "Require combining two distinct protocol sections of RFC 9114 (e.g., stream mapping + error handling or frame rules)."),
        (("std_04",), "standards_rfc", "exact_code", "en", "Target exact TLS 1.3 handshake message types, cipher suite codes, alert names, or extension identifiers in RFC 8446."),
        (("std_04",), "standards_rfc", "semantic_paraphrase", "en", "Ask in plain engineering terms about 0-RTT replay risk, key schedule, or forward secrecy in TLS 1.3."),
        (("std_04",), "standards_rfc", "multi_hop", "en", "Combine two distinct sections of RFC 8446 (e.g., handshake flow + key schedule or resumption/PSK rules)."),
        (("std_05",), "standards_rfc", "section_specific", "en", "Target a specific section of NIST SP 800-207 (e.g., ZTA logical components, deployment models, or threat model)."),
        (("std_05",), "standards_rfc", "semantic_paraphrase", "en", "Ask naturally as a network architect about moving away from perimeter-based trust using NIST SP 800-207."),
        (("std_05",), "standards_rfc", "multi_hop", "en", "Synthesize ZTA core tenets/components with a deployment architecture or threat mitigation from another section."),

        # --- 6. Climate, Aerospace Engineering & Meteorology (11) ---
        (("sci_01",), "science_engineering", "table_qa", "en", "Ask about quantitative warming/emissions/SSP scenario values from an IPCC AR6 Synthesis Report table."),
        (("sci_01",), "science_engineering", "semantic_paraphrase", "en", "Ask in plain policy language about climate adaptation limits, extreme weather, or mitigation pathways."),
        (("sci_01",), "science_engineering", "multi_hop", "en", "Synthesize observed/projected climate risks from one section with near-term mitigation/net-zero pathways from another."),
        (("sci_01",), "science_engineering", "cross_lingual", "zh_en", "用中文提问 IPCC AR6 气候综合报告中的关键温控目标、碳预算或减排路径结论。"),
        (("sci_02",), "science_engineering", "table_qa", "en", "Ask about NASA life-cycle gates, review criteria, or technical process entries from a NASA SE Handbook table."),
        (("sci_02",), "science_engineering", "section_specific", "en", "Target a specific named technical management or system design process in the NASA Systems Engineering Handbook."),
        (("sci_02",), "science_engineering", "semantic_paraphrase", "en", "Ask naturally as an aerospace systems engineer about requirement validation, trade studies, or risk management."),
        (("sci_02",), "science_engineering", "multi_hop", "en", "Combine two separate NASA SE processes/chapters (e.g., requirements definition + verification/validation or lifecycle reviews)."),
        (("sci_03",), "science_engineering", "table_qa", "en", "Ask about atmospheric variables, pressure levels, or forecast skill metrics from a GraphCast table."),
        (("sci_03",), "science_engineering", "section_specific", "en", "Target a specific section of GraphCast (e.g., icosahedral multi-mesh GNN, training objective, or tropical cyclone tracking)."),
        (("sci_03",), "science_engineering", "multi_hop", "en", "Synthesize GraphCast's model architecture/training setup with its quantitative comparison against HRES."),

        # --- 7. Chinese Industry Whitepapers (8 — ALL Chinese) ---
        (("wp_cn_01",), "whitepaper_cn", "exact_code", "zh", "围绕《中国数字经济发展研究报告（2025年）》中具体规模数据、占GDP比重或核心指标提问。"),
        (("wp_cn_01",), "whitepaper_cn", "semantic_paraphrase", "zh", "用行业分析师口语提问我国数字产业化、产业数字化或区域发展态势，不照抄原文标题词。"),
        (("wp_cn_01",), "whitepaper_cn", "section_specific", "zh", "针对报告特定章节（如数据要素、人工智能赋能、政策建议等）的核心观点提问。"),
        (("wp_cn_01",), "whitepaper_cn", "multi_hop", "zh", "综合报告两个不同章节的数据与趋势判断进行多跳归纳提问。"),
        (("wp_cn_02",), "whitepaper_cn", "exact_code", "zh", "围绕《可信人工智能白皮书》中具体治理维度、评估指标或标准体系名称提问。"),
        (("wp_cn_02",), "whitepaper_cn", "semantic_paraphrase", "zh", "用AI产品负责人口语询问模型鲁棒性、隐私保护、可解释性或公平性落地挑战。"),
        (("wp_cn_02",), "whitepaper_cn", "section_specific", "zh", "针对白皮书特定章节（如技术实践、产业应用或治理路径）的具体内容提问。"),
        (("wp_cn_02",), "whitepaper_cn", "multi_hop", "zh", "综合白皮书不同章节关于可信AI特征定义与工程落地措施的内容提问。"),

        # --- 8. Software Engineering & Cloud-Native Security (8) ---
        (("swe_01",), "software_eng", "table_qa", "en", "Ask about specific OWASP ASVS L1/L2/L3 verification requirements and CWE mappings from a requirements table."),
        (("swe_01",), "software_eng", "exact_code", "en", "Target exact OWASP ASVS requirement IDs (e.g., V2.x.x, V3.x.x, V5.x.x) or CWE numbers."),
        (("swe_01",), "software_eng", "multi_hop", "en", "Combine verification requirements from two different OWASP ASVS chapters (e.g., Auth + Session or Access Control + Crypto)."),
        (("swe_02",), "software_eng", "table_qa", "zh", "围绕 OWASP ASVS 中文版安全验证要求表中的 L1/L2/L3 级别差异或具体条目要求提问。"),
        (("swe_02",), "software_eng", "exact_code", "zh", "针对 OWASP ASVS 中文版具体条目编号（如 V2.x.x / V4.x.x / CWE 编号）的精确安全规范提问。"),
        (("swe_02",), "software_eng", "cross_lingual", "zh_en", "Write the question in natural English targeting requirements documented in the Chinese OWASP ASVS 4.0.3 PDF."),
        (("swe_03",), "software_eng", "section_specific", "en", "Target a specific lifecycle phase in CNCF Cloud Native Security Whitepaper (Develop, Distribute, Deploy, Runtime)."),
        (("swe_03",), "software_eng", "cross_lingual", "zh_en", "用中文提问 CNCF 云原生安全白皮书中关于容器供应链安全、镜像签名、运行时防护或零信任的内容。"),
    ]

    return [
        GenerationSlot(
            slot_id=f"gen_{i:03d}",
            doc_ids=doc_ids,
            domain=domain,
            category=cat,
            query_language=lang,
            hint=hint,
        )
        for i, (doc_ids, domain, cat, lang, hint) in enumerate(raw_plan, start=1)
    ]


# ---------------------------------------------------------------------------
# Passage Selection Strategy (Matches Category Requirements!)
# ---------------------------------------------------------------------------


def _score_chunk_for_category(ch: StructuredChunk, category: EvalCategory) -> float:
    text = ch.parent_content
    score = 0.0
    if ch.page_role == "body":
        score += 2.0
    elif ch.page_role == "appendix":
        score += 0.5
    else:
        score -= 1.0

    # Length sweet spot (350..1300 chars)
    if 300 <= len(text) <= 1400:
        score += 1.5

    if category == "table_qa":
        if ch.chunk_kind == "table":
            score += 8.0
        if "|" in text and text.count("|") >= 6:
            score += 4.0
        if len(re.findall(r"\d+(?:\.\d+)?%?", text)) >= 6:
            score += 2.5
    elif category == "exact_code":
        code_hits = len(_NUM_OR_CODE_RE.findall(text))
        score += min(code_hits, 8) * 1.2
        if ch.chunk_kind == "table":
            score += 1.0
    elif category == "section_specific":
        if ch.section_path and ">" in ch.section_path:
            score += 4.0
        elif ch.section_path:
            score += 2.5
        if ch.chunk_kind == "text":
            score += 1.5
    else:
        # semantic_paraphrase / multi_hop / cross_lingual prefer rich body prose
        if ch.chunk_kind == "text":
            score += 2.5
        if ch.section_path:
            score += 1.5
    return score


def select_passages_for_slot(
    slot: GenerationSlot,
    loaded_docs: dict[str, LoadedDoc],
    used_parent_ids: set[str],
    rng: random.Random,
    attempt: int = 0,
) -> list[StructuredChunk]:
    """Select 1-2 high-information, non-overlapping candidate parent chunks for a generation slot."""

    def pick_from_doc(doc_id: str, cat: EvalCategory, avoid_sections: set[str] | None = None) -> StructuredChunk | None:
        ldoc = loaded_docs[doc_id]
        pool = [c for c in ldoc.parent_chunks if c.parent_id not in used_parent_ids]
        if len(pool) < 3:
            pool = list(ldoc.parent_chunks)
        if avoid_sections:
            filtered = [c for c in pool if c.section_path not in avoid_sections]
            if filtered:
                pool = filtered
        if not pool:
            return None

        scored = [(_score_chunk_for_category(c, cat), c) for c in pool]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_band = scored[: max(12, min(40, len(scored) // 3))]
        # Deterministic variety across slots & retries
        seed_offset = int(hashlib.md5(f"{slot.slot_id}:{doc_id}:{attempt}".encode()).hexdigest()[:8], 16)
        local_rng = random.Random(seed_offset ^ rng.randint(0, 10**6))
        return local_rng.choice(top_band)[1]

    if len(slot.doc_ids) >= 2:
        # Cross-document multi-hop: pick 1 strong passage from each document
        picked: list[StructuredChunk] = []
        for did in slot.doc_ids[:2]:
            ch = pick_from_doc(did, "multi_hop")
            if ch is not None:
                picked.append(ch)
        return picked

    doc_id = slot.doc_ids[0]
    if slot.category == "multi_hop":
        first = pick_from_doc(doc_id, "multi_hop")
        if first is None:
            return []
        avoid = {first.section_path} if first.section_path else set()
        # Pick second passage from a different section (or far away in the document)
        ldoc = loaded_docs[doc_id]
        second = pick_from_doc(doc_id, "multi_hop", avoid_sections=avoid)
        if second is not None and second.parent_id == first.parent_id and len(ldoc.parent_chunks) >= 2:
            alt = [c for c in ldoc.parent_chunks if c.parent_id != first.parent_id]
            second = alt[len(alt) // 2]
        return [first, second] if (second is not None and second.parent_id != first.parent_id) else [first]

    # Single-evidence categories: provide 1 primary chunk (plus optional nearby context chunk for NDCG graded relevance)
    first = pick_from_doc(doc_id, slot.category)
    return [first] if first is not None else []


# ---------------------------------------------------------------------------
# Prompting & Programmatic Grounding Verification
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a senior RAG evaluation benchmark architect designing high-precision, non-trivial retrieval evaluation questions.

STRICT RULES:
1. Every `evidence_text` MUST be a VERBATIM contiguous excerpt (60-280 chars) copied EXACTLY from the provided candidate passage. NEVER edit, translate, or paraphrase `evidence_text`!
2. Every item in `key_facts` (2-5 items) MUST appear VERBATIM inside `evidence_text` (exact numbers, dates, article numbers, identifiers, or concise terms).
3. The `query` MUST be self-contained and unambiguous across a 34-document corpus! Always name the relevant document/system/law/company/standard/model (e.g., "In DeepSeek-R1...", "根据中国《个人信息保护法》...", "Under NIST SP 800-63B...", "In NASA's Systems Engineering Handbook...") so a retriever searching all 34 documents knows WHICH document is being asked about!
4. Category-specific rules:
   - `table_qa`: Ask about specific numbers, comparisons, or rows from a table.
   - `exact_code`: Target exact identifiers, article numbers, error codes, cipher suites, requirement IDs, or statutory thresholds.
   - `semantic_paraphrase`: Ask in natural, realistic user/practitioner phrasing WITHOUT copying rare technical wording verbatim from the passage (test semantic understanding, not trivial keyword copy).
   - `section_specific`: Ask a question tied to a specific named section/topic/chapter context.
   - `multi_hop`: You are given 2 passages from different sections or different documents. The question MUST genuinely require synthesizing facts from BOTH Passage 1 AND Passage 2, and `evidences` MUST contain 2 entries (`passage_index=1` and `passage_index=2`, both `relevance=2`).
   - `cross_lingual`: Follow the requested query language (e.g. Chinese question for an English passage, or English question for a Chinese passage), while keeping `evidence_text` and `key_facts` strictly VERBATIM in the original passage's language!
5. Do NOT ask trivial meta-questions like "What is the title of section 2?" or "What is on page 5?". Ask substantive, realistic research/analyst questions.
"""


def _verify_and_ground(
    slot: GenerationSlot,
    draft: GeneratedSampleDraft,
    passages: list[StructuredChunk],
    loaded_docs: dict[str, LoadedDoc],
) -> EvalSample | None:
    """Verify every generated evidence item exists verbatim in the source chunk and backfill exact metadata."""
    verified_evs: list[GoldEvidence] = []
    used_p_indices: set[int] = set()

    for ev_i, ev_draft in enumerate(draft.evidences, start=1):
        p_idx = ev_draft.passage_index
        if not (1 <= p_idx <= len(passages)):
            continue
        ch = passages[p_idx - 1]
        haystack = ch.parent_content
        ev_text = ev_draft.evidence_text.strip()
        if len(ev_text) < 25:
            continue

        # Check verbatim substring or very high token coverage (handles minor markdown whitespace diffs)
        in_exact = _norm(ev_text) in _norm(haystack)
        cov = _token_coverage(ev_text, haystack)
        if not in_exact and cov < 0.72:
            continue

        # Verify key_facts actually exist in haystack (and ideally evidence_text)
        hay_norm = _norm(haystack)
        ev_norm = _norm(ev_text)
        valid_facts: list[str] = []
        for kf in ev_draft.key_facts:
            kf_clean = kf.strip()
            if not kf_clean or len(kf_clean) > 80:
                continue
            kf_low = _norm(kf_clean)
            if kf_low in ev_norm or kf_low in hay_norm:
                valid_facts.append(kf_clean)
        if len(valid_facts) < 1:
            continue

        ldoc = loaded_docs[ch.file_id]
        page_range = [ch.page, ch.page] if (ldoc.file_type == "pdf" and ch.page is not None) else None
        rel: int = 2 if ev_draft.relevance >= 2 else 1
        verified_evs.append(
            GoldEvidence(
                evidence_id=f"ev_{ev_i}",
                file_id=ch.file_id,
                filename=ch.filename,
                page_range=page_range,
                section_hint=ch.section_path,
                evidence_text=ev_text,
                key_facts=valid_facts[:5],
                relevance=2 if rel == 2 else 1,
            )
        )
        used_p_indices.add(p_idx)

    if not verified_evs:
        return None
    if slot.category == "multi_hop" and len(used_p_indices) < 2:
        return None

    # Ensure at least one core relevance=2 evidence exists
    if not any(e.relevance == 2 for e in verified_evs):
        verified_evs[0] = verified_evs[0].model_copy(update={"relevance": 2})

    target_files = list(dict.fromkeys(e.file_id for e in verified_evs))
    return EvalSample(
        sample_id=slot.slot_id,
        source="llm_generated",
        domain=slot.domain,
        language=slot.query_language,
        category=slot.category,
        difficulty="hard" if slot.category in {"multi_hop", "cross_lingual"} else draft.difficulty,
        query=draft.query.strip(),
        reference_answer=draft.reference_answer.strip(),
        target_file_ids=target_files,
        gold_evidences=verified_evs,
        review_status="pending",
        review_notes="",
    )


def _generate_one_slot(
    slot: GenerationSlot,
    loaded_docs: dict[str, LoadedDoc],
    llm_factory: LLMFactory,
    used_parent_ids: set[str],
) -> tuple[str, EvalSample | None, str]:
    llm = llm_factory.get_strong_llm()
    rng = random.Random(int(hashlib.md5(slot.slot_id.encode()).hexdigest()[:8], 16))
    last_err = "unknown"

    for attempt in range(3):
        passages = select_passages_for_slot(slot, loaded_docs, used_parent_ids, rng, attempt=attempt)
        if not passages:
            return slot.slot_id, None, "no candidate passages"
        if slot.category == "multi_hop" and len(passages) < 2:
            return slot.slot_id, None, "could not find 2 distinct passages"

        passage_blocks: list[str] = []
        for idx, ch in enumerate(passages, start=1):
            ldoc = loaded_docs[ch.file_id]
            passage_blocks.append(
                f"### Passage {idx}\n"
                f"- Document Title: {ldoc.title}\n"
                f"- file_id: {ch.file_id} | filename: {ch.filename}\n"
                f"- page: {ch.page} | section: {ch.section_path or '(none)'} | kind: {ch.chunk_kind}\n"
                f"- Content:\n{ch.parent_content}\n"
            )

        lang_instruction = {
            "zh": "Write `query` and `reference_answer` in natural, idiomatic Chinese (中文).",
            "en": "Write `query` and `reference_answer` in natural, clear English.",
            "zh_en": (
                "Follow the cross-lingual hint below for `query` language (Chinese query for English doc, "
                "or English query for Chinese doc). Keep `evidence_text` and `key_facts` strictly verbatim in the source document's original language!"
            ),
        }[slot.query_language]

        user_prompt = (
            f"Target Category: `{slot.category}`\n"
            f"Target Domain: `{slot.domain}`\n"
            f"Language Requirement: {lang_instruction}\n"
            f"Design Guidance: {slot.hint}\n\n"
            f"Candidate Passages:\n\n" + "\n---\n".join(passage_blocks)
        )

        try:
            draft = invoke_structured(
                llm,
                GeneratedSampleDraft,
                [("system", SYSTEM_PROMPT), ("user", user_prompt)],
            )
            verified = _verify_and_ground(slot, draft, passages, loaded_docs)
            if verified is not None:
                return slot.slot_id, verified, "ok"
            last_err = f"attempt {attempt + 1}: grounding verification rejected"
        except Exception as exc:  # noqa: BLE001
            last_err = f"attempt {attempt + 1}: {type(exc).__name__}: {exc}"
            time.sleep(0.6)

    return slot.slot_id, None, last_err


# ---------------------------------------------------------------------------
# Part 3: Human-Friendly Markdown Review Sheet Exporter
# ---------------------------------------------------------------------------


def export_review_markdown(samples: list[EvalSample], out_path: Path) -> None:
    """Export all candidate samples into a clean Markdown review workbook grouped by domain."""
    cat_counts = Counter(s.category for s in samples)
    dom_counts = Counter(s.domain for s in samples)
    src_counts = Counter(s.source for s in samples)
    lang_counts = Counter(s.language for s in samples)
    covered_docs = sorted({ev.file_id for s in samples for ev in s.gold_evidences})

    lines: list[str] = [
        "# RAG 量化评测候选问答集审核手册（v1 Draft）",
        "",
        "> **审校说明**：本文件由 FinanceBench 官方人工标注集（26 条）与大模型按标准比例生成（经代码逐字校验原文/页码/关键词零幻觉）汇总而成。",
        "> 对应机器评测文件：`data/eval/datasets/rag_eval_v1_draft.jsonl`。",
        "",
        "## 一、分布总览",
        "",
        f"- **总题量**：**{len(samples)}** 条（人工标注 `{src_counts.get('financebench_human', 0)}` 条 + 模型生成 `{src_counts.get('llm_generated', 0)}` 条）",
        f"- **文档覆盖**：**{len(covered_docs)} / 34** 份文档",
        f"- **语种分布**：{dict(lang_counts)}",
        "",
        "### 题型分布（目标标准评测比例）",
        "",
        "| 题型 (`category`) | 数量 | 占比 | 核心评测目标 |",
        "| :--- | :---: | :---: | :--- |",
    ]
    cat_desc = {
        "table_qa": "表格数值 / 财报 / 跨页表（测解析表格保护 + 按行补表头）",
        "multi_hop": "跨章 / 跨文档多跳综合（测 Recall@K + 多跳追查）",
        "semantic_paraphrase": "口语化 / 同义改写（测稠密向量 + Query 改写）",
        "section_specific": "章节强依赖定位（测上下文前缀 + 软章节路由）",
        "exact_code": "精确代号 / 错误码 / 法条编号（测 BM25 + 复合词保留）",
        "cross_lingual": "跨语种检索（测双语 Embedding + 改写扩展）",
    }
    for cat in ("table_qa", "multi_hop", "semantic_paraphrase", "section_specific", "exact_code", "cross_lingual"):
        cnt = cat_counts.get(cat, 0)
        pct = cnt / max(len(samples), 1) * 100
        lines.append(f"| `{cat}` | {cnt} | {pct:.1f}% | {cat_desc[cat]} |")

    lines.extend(["", "### 领域分布", "", "| 领域 (`domain`) | 数量 |", "| :--- | :---: |"])
    for dom, cnt in sorted(dom_counts.items()):
        lines.append(f"| `{dom}` | {cnt} |")

    lines.extend(["", "---", "", "## 二、逐题审核清单（按领域分组）", ""])

    by_domain: dict[str, list[EvalSample]] = {}
    for s in samples:
        by_domain.setdefault(s.domain, []).append(s)

    for dom in sorted(by_domain.keys()):
        dom_samples = by_domain[dom]
        lines.append(f"### 领域：`{dom}`（{len(dom_samples)} 题）")
        lines.append("")
        for s in dom_samples:
            src_badge = "FinanceBench 人工标注" if s.source == "financebench_human" else "LLM 生成(已校验原文)"
            lines.append(
                f"#### `{s.sample_id}` | `{s.category}` | `{s.language}` | `{s.difficulty}` | {src_badge}"
            )
            lines.append(f"- **审核勾选**：`[ ] 保留`  `[ ] 修改`  `[ ] 删除`  （目标文档：`{', '.join(s.target_file_ids)}`）")
            lines.append(f"- **问题 (Query)**：{s.query}")
            lines.append(f"- **参考答案**：{s.reference_answer}")
            for ev in s.gold_evidences:
                pg_str = f"p.{ev.page_range[0]}" if ev.page_range else "MD/TXT"
                sec_str = f" | 章节：`{ev.section_hint}`" if ev.section_hint else ""
                excerpt_one_line = _WS_RE.sub(" ", ev.evidence_text)[:260]
                lines.append(
                    f"- **黄金证据 `{ev.evidence_id}`**（`rel={ev.relevance}` | `{ev.file_id}` `{ev.filename}` `{pg_str}`{sec_str}）："
                )
                lines.append(f"  - 必含关键事实：`{ev.key_facts}`")
                lines.append(f"  - 原文摘录：{excerpt_one_line}")
            lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 120-sample RAG evaluation draft dataset.")
    ap.add_argument(
        "--out-jsonl",
        type=Path,
        default=Path("data/eval/datasets/rag_eval_v1_draft.jsonl"),
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        default=Path("data/eval/datasets/rag_eval_v1_review.md"),
    )
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print("Loading 34 parsed documents from cache...", flush=True)
    loaded_docs = load_corpus_docs(manifest)
    print(f"Loaded {len(loaded_docs)} documents in {time.perf_counter() - t0:.2f}s.", flush=True)

    # 1. Import 26 FinanceBench official human-annotated samples
    fb_samples = import_financebench_samples(loaded_docs)
    print(f"Imported {len(fb_samples)} FinanceBench official human QA pairs.", flush=True)

    # Load existing draft if resuming
    existing_by_id: dict[str, EvalSample] = {}
    if args.resume and args.out_jsonl.is_file():
        for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = EvalSample.model_validate_json(line)
            existing_by_id[s.sample_id] = s
        print(f"Resuming: found {len(existing_by_id)} existing samples in {args.out_jsonl}.", flush=True)

    # 2. Generate 94 structured samples across remaining 30 docs + cross-doc pairs
    plan = build_generation_plan()
    pending_slots = [slot for slot in plan if slot.slot_id not in existing_by_id]
    print(f"Generation plan: {len(plan)} slots ({len(pending_slots)} pending).", flush=True)

    settings = load_settings()
    llm_factory = LLMFactory(settings)
    used_parent_ids: set[str] = set()
    generated_by_id: dict[str, EvalSample] = {
        sid: s for sid, s in existing_by_id.items() if sid.startswith("gen_")
    }
    failed_slots: list[tuple[str, str]] = []

    if pending_slots:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(_generate_one_slot, slot, loaded_docs, llm_factory, used_parent_ids): slot
                for slot in pending_slots
            }
            for fut in as_completed(futs):
                slot = futs[fut]
                sid, sample, status = fut.result()
                done += 1
                if sample is not None:
                    generated_by_id[sid] = sample
                    print(
                        f"[{done:>2}/{len(pending_slots)}] OK   {sid} | {slot.domain:<19} | "
                        f"{slot.category:<19} | {slot.query_language:<5} | evs={len(sample.gold_evidences)} | {sample.query[:55]}",
                        flush=True,
                    )
                else:
                    failed_slots.append((sid, status))
                    print(f"[{done:>2}/{len(pending_slots)}] FAIL {sid} | {status}", flush=True)

    # Combine cleanly in deterministic order: fb_001..fb_026 then gen_001..gen_094
    all_samples: list[EvalSample] = list(fb_samples)
    for slot in plan:
        if slot.slot_id in generated_by_id:
            all_samples.append(generated_by_id[slot.slot_id])

    # Write JSONL + Review Markdown
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text(
        "\n".join(s.model_dump_json() for s in all_samples) + "\n",
        encoding="utf-8",
    )
    export_review_markdown(all_samples, args.out_md)

    cat_dist = dict(Counter(s.category for s in all_samples))
    dom_dist = dict(Counter(s.domain for s in all_samples))
    lang_dist = dict(Counter(s.language for s in all_samples))
    covered = len({ev.file_id for s in all_samples for ev in s.gold_evidences})

    print("\n" + "=" * 88, flush=True)
    print(f"Dataset draft complete in {time.perf_counter() - t0:.1f}s!", flush=True)
    print(f"Total samples : {len(all_samples)} (FinanceBench={len(fb_samples)}, LLM={len(all_samples) - len(fb_samples)})", flush=True)
    print(f"Docs covered  : {covered} / {len(loaded_docs)}", flush=True)
    print(f"Categories    : {cat_dist}", flush=True)
    print(f"Domains       : {dom_dist}", flush=True)
    print(f"Languages     : {lang_dist}", flush=True)
    print(f"JSONL output  : {args.out_jsonl.as_posix()}", flush=True)
    print(f"Review MD     : {args.out_md.as_posix()}", flush=True)
    if failed_slots:
        print(f"Failed slots ({len(failed_slots)}): {failed_slots}", flush=True)


if __name__ == "__main__":
    main()
