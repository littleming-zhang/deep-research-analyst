"""Selection-anchored side chat, surgical localized patching, local fact verification, and on-demand web search.

Designed for interactive Cursor/Canvas-style report workflows:
- Accepts 1..N user-selected text spans (paragraphs, sentences, or single numbers) with context anchors.
- Answers follow-up questions using: existing EvidenceNotes + EnterpriseDataStore deterministic tables
  + uploaded RAG documents + on-demand live Web search.
- For localized edit requests, produces surgical span patches touching ONLY the selected spans
  (never rewriting the rest of the report), automatically verifies changed numbers/facts against
  underlying data & evidence, and returns Diff previews for user confirmation before applying.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import EvidenceNote, FileMeta, GroundedClaim
from deep_research.domain.biz_kit import OpsAnalysisSnapshot
from deep_research.domain.data_source import EnterpriseDataStore
from deep_research.domain.drilldown import _extract_drilldown_rows
from deep_research.graph.nodes.verifier import (
    CITATION_PATTERN,
    _extract_numeric_tokens,
    _find_unsupported_numbers,
    verify_text_against_evidence,
)
from deep_research.services.interfaces import ServiceContainer

logger = logging.getLogger(__name__)

_EDIT_INTENT_KEYWORDS = (
    "修改",
    "改成",
    "改为",
    "替换",
    "重写",
    "润色",
    "删掉",
    "删除",
    "去掉",
    "补充进",
    "加到正文",
    "更正",
    "修正",
    "调整为",
    "精简",
    "扩写",
    "改写",
    "更新为",
    "标为",
)

_WEB_SEARCH_KEYWORDS = (
    "竞品",
    "最新",
    "行业",
    "市场",
    "外部",
    "新闻",
    "公开",
    "政策",
    "趋势",
    "对手",
    "基准",
    "联网",
    "搜索",
    "查一下",
    "网上",
    "业内",
    "同比行业",
    "宏观",
)

_SECTION_HEADING_RE = re.compile(r"(?m)^##\s+(.+?)\s*$")


class SelectionAnchor(BaseModel):
    id: str
    selected_text: str
    prefix: str = ""
    suffix: str = ""
    section_title: str = ""


class SurgicalPatch(BaseModel):
    patch_id: str
    selection_id: str
    section_title: str = ""
    original_text: str
    replacement_text: str
    context_before: str = ""
    context_after: str = ""
    change_reason: str = ""
    verification_status: Literal["passed", "warning", "failed"] = "passed"
    verification_notes: list[str] = Field(default_factory=list)


class WebSourceSnippet(BaseModel):
    title: str
    url: str
    snippet: str


class SelectionChatResult(BaseModel):
    intent: Literal["ask", "edit"]
    answer_markdown: str
    drilldown_category: str = ""
    supporting_rows: list[dict[str, Any]] = Field(default_factory=list)
    rag_snippets: list[dict[str, Any]] = Field(default_factory=list)
    web_sources: list[WebSourceSnippet] = Field(default_factory=list)
    patches: list[SurgicalPatch] = Field(default_factory=list)


class _LLMPatchDraft(BaseModel):
    selection_id: str = Field(..., description="对应的选中片段 ID，例如 sel_1")
    replacement_text: str = Field(..., description="仅替换该选中片段的新文本（严禁包含片段外的上下文！）")
    change_reason: str = Field(default="", description="一句话说明修改依据与内容")


class _SelectionChatLLMOutput(BaseModel):
    intent: Literal["ask", "edit"] = Field(
        ..., description="若用户要求修改/润色/更正/补充/删除选中正文则填 edit，否则填 ask"
    )
    answer_markdown: str = Field(
        ..., description="对用户追问或修改指令的清晰简洁回答（Markdown 格式）"
    )
    patches: list[_LLMPatchDraft] = Field(
        default_factory=list,
        description="仅当 intent='edit' 时填写，每个需要修改的 selection_id 输出一条精准替换片段；不涉及的段落绝对不要改写",
    )


def _is_runnable_llm(llm: Any) -> bool:
    return llm is not None and (
        callable(getattr(llm, "with_structured_output", None))
        or callable(getattr(llm, "invoke", None))
    )


def _strip_md_with_index_map(markdown: str) -> tuple[str, list[int]]:
    """Produce a plain-text projection of Markdown while mapping each char index back to raw Markdown."""
    plain_chars: list[str] = []
    index_map: list[int] = []
    i = 0
    n = len(markdown)
    while i < n:
        # Skip inline emphasis markers ** / __ / `
        if markdown[i : i + 2] in {"**", "__", "~~"}:
            i += 2
            continue
        if markdown[i] in {"`", "*"}:
            i += 1
            continue
        # Collapse whitespace runs to a single space for matching
        ch = markdown[i]
        if ch in {"\r", "\n", "\t"}:
            ch = " "
        plain_chars.append(ch)
        index_map.append(i)
        i += 1
    return "".join(plain_chars), index_map


def _section_bounds(markdown: str, section_title: str) -> tuple[int, int]:
    if not section_title.strip():
        return 0, len(markdown)
    matches = list(_SECTION_HEADING_RE.finditer(markdown))
    target = section_title.strip()
    for idx, m in enumerate(matches):
        heading = m.group(1).strip()
        if heading == target or target in heading or heading in target:
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
            return start, end
    return 0, len(markdown)


def locate_anchor_in_markdown(
    markdown: str,
    selected_text: str,
    *,
    prefix: str = "",
    suffix: str = "",
    section_title: str = "",
) -> tuple[int, int] | None:
    """Locate the exact raw Markdown character span (start, end) for a user's DOM selection.

    Disambiguates duplicate occurrences (e.g. a single number like `42.5%` appearing multiple times)
    using section bounds + prefix/suffix context scoring.
    """
    needle = selected_text.strip()
    if not needle or not markdown:
        return None

    sec_start, sec_end = _section_bounds(markdown, section_title)
    norm_prefix = re.sub(r"\s+", " ", prefix.strip())[-45:]
    norm_suffix = re.sub(r"\s+", " ", suffix.strip())[:45]

    def score_candidate(start: int, end: int) -> int:
        score = 0
        if sec_start <= start and end <= sec_end:
            score += 50
        before_raw = re.sub(r"[*_`~\s]+", " ", markdown[max(0, start - 90) : start]).strip()
        after_raw = re.sub(r"[*_`~\s]+", " ", markdown[end : min(len(markdown), end + 90)]).strip()
        if norm_prefix:
            # Longest common suffix overlap with prefix
            for k in (30, 18, 10, 5):
                tail = norm_prefix[-k:]
                if tail and tail in before_raw:
                    score += k * 3
                    break
        if norm_suffix:
            for k in (30, 18, 10, 5):
                head = norm_suffix[:k]
                if head and head in after_raw:
                    score += k * 3
                    break
        return score

    # Pass 1: Direct literal occurrences in raw Markdown
    candidates: list[tuple[int, int]] = []
    pos = 0
    while True:
        found = markdown.find(needle, pos)
        if found == -1:
            break
        candidates.append((found, found + len(needle)))
        pos = found + 1

    if candidates:
        candidates.sort(key=lambda span: score_candidate(span[0], span[1]), reverse=True)
        return candidates[0]

    # Pass 2: Markdown-stripped projection match (handles **bold**, `code`, whitespace differences)
    plain, idx_map = _strip_md_with_index_map(markdown)
    # Remove any numeric superscript citation badges like [1] that frontend may have rendered in DOM
    needle_no_cite = re.sub(r"\[\d+\]", "", needle)
    needle_norm = re.sub(r"\s+", " ", needle_no_cite).strip()
    if not needle_norm:
        return None

    plain_candidates: list[tuple[int, int]] = []
    pos = 0
    while True:
        found = plain.find(needle_norm, pos)
        if found == -1:
            break
        raw_start = idx_map[found]
        raw_end = idx_map[min(found + len(needle_norm) - 1, len(idx_map) - 1)] + 1
        plain_candidates.append((raw_start, raw_end))
        pos = found + 1

    if plain_candidates:
        plain_candidates.sort(key=lambda span: score_candidate(span[0], span[1]), reverse=True)
        return plain_candidates[0]

    # Pass 3: Flexible whitespace regex inside raw Markdown
    tokens = [re.escape(part) for part in re.split(r"\s+", needle_norm) if part]
    if tokens:
        pattern = r"[\s*_`~]*".join(tokens)
        regex_matches = [(m.start(), m.end()) for m in re.finditer(pattern, markdown)]
        if regex_matches:
            regex_matches.sort(key=lambda span: score_candidate(span[0], span[1]), reverse=True)
            return regex_matches[0]

    return None


def apply_surgical_patches(
    markdown: str,
    patches: list[dict[str, Any]],
) -> tuple[str, int]:
    """Apply ONLY the specified exact-span patches without altering any other character of the report."""
    located: list[tuple[int, int, str]] = []
    for p in patches:
        orig = str(p.get("original_text", ""))
        repl = str(p.get("replacement_text", ""))
        if not orig:
            continue
        span = locate_anchor_in_markdown(
            markdown,
            orig,
            prefix=str(p.get("context_before", "")),
            suffix=str(p.get("context_after", "")),
            section_title=str(p.get("section_title", "")),
        )
        if span is not None:
            located.append((span[0], span[1], repl))

    if not located:
        return markdown, 0

    # Sort descending by start index and skip overlapping spans cleanly
    located.sort(key=lambda item: item[0], reverse=True)
    updated = markdown
    last_start = len(markdown) + 1
    applied = 0
    for start, end, repl in located:
        if end > last_start:
            continue
        updated = updated[:start] + repl + updated[end:]
        last_start = start
        applied += 1
    return updated, applied


def _detect_intent(instruction: str, mode: Literal["auto", "ask", "edit"]) -> Literal["ask", "edit"]:
    if mode in {"ask", "edit"}:
        return mode
    return "edit" if any(kw in instruction for kw in _EDIT_INTENT_KEYWORDS) else "ask"


def _should_run_web_search(
    instruction: str,
    selections: list[SelectionAnchor],
    allow_web_search: bool,
) -> bool:
    if not allow_web_search:
        return False
    blob = instruction + " " + " ".join(s.selected_text[:120] for s in selections)
    return any(kw in blob for kw in _WEB_SEARCH_KEYWORDS)


def _verify_patch_locally(
    patch: SurgicalPatch,
    *,
    notes: list[EvidenceNote],
    supporting_rows: list[dict[str, Any]],
    rag_snippets: list[dict[str, Any]],
    web_sources: list[WebSourceSnippet],
    snapshot: OpsAnalysisSnapshot | None,
    offline_note: str,
    instruction: str,
    fast_llm: Any = None,
) -> tuple[Literal["passed", "warning", "failed"], list[str]]:
    """Run local deterministic numeric + optional semantic verification on a single surgical patch."""
    verification_notes: list[str] = []

    # Build combined verifiable evidence blob (existing notes + drilldown rows + RAG + web + explicit user input)
    evidence_parts: list[str] = []
    for n in notes:
        evidence_parts.append(n.key_findings)
        evidence_parts.extend(n.raw_quotes)
        for gc in n.grounded_claims:
            evidence_parts.append(gc.claim)
            evidence_parts.append(gc.evidence_text)
    if supporting_rows:
        evidence_parts.append(json.dumps(supporting_rows[:15], ensure_ascii=False))
    if rag_snippets:
        evidence_parts.append(json.dumps(rag_snippets[:5], ensure_ascii=False))
    if web_sources:
        evidence_parts.append(
            "\n".join(f"{w.title} ({w.url}): {w.snippet}" for w in web_sources)
        )
    if snapshot is not None:
        evidence_parts.append(snapshot.format_stage1_brief())
    if offline_note.strip():
        evidence_parts.append(offline_note.strip())
    # Allow numbers explicitly typed by the user in their edit instruction (e.g., offline confirmed figure)
    evidence_parts.append(instruction)
    evidence_blob = "\n".join(p for p in evidence_parts if p)

    # 1. Check only newly introduced / changed numeric figures
    orig_nums = _extract_numeric_tokens(patch.original_text)
    repl_nums = _extract_numeric_tokens(patch.replacement_text)
    new_or_changed = repl_nums - orig_nums
    if new_or_changed:
        missing = _find_unsupported_numbers(patch.replacement_text, evidence_blob)
        # Filter to only numbers that were actually added/changed by this patch
        missing_changed = [m for m in missing if m in new_or_changed]
        if missing_changed:
            verification_notes.append(
                f"改动中新增数值 {', '.join(missing_changed)} 未在底层数据表、证据池或已检索资料中匹配到依据，请复核。"
            )
            return "failed", verification_notes

    # 2. Check any citation tags inserted in replacement text exist in notes
    valid_ids = {n.source_id for n in notes} | {
        gc.claim_id for n in notes for gc in n.grounded_claims if gc.claim_id
    }
    bad_cites = [cid for cid in CITATION_PATTERN.findall(patch.replacement_text) if cid not in valid_ids]
    if bad_cites:
        verification_notes.append(
            f"改动中引用了不存在的编号：{', '.join(f'[{c}]' for c in bad_cites)}。"
        )
        return "warning", verification_notes

    # 3. Optional lightweight semantic entailment against augmented local notes
    if _is_runnable_llm(fast_llm) and len(patch.replacement_text.strip()) >= 12:
        local_notes = list(notes)
        if supporting_rows or web_sources or offline_note.strip():
            local_notes.append(
                EvidenceNote(
                    source_id="biz_local_drilldown",
                    task_id="LOCAL_VERIFY",
                    agent_type="data_analysis",
                    source_ref="局部穿透与即时检索依据",
                    key_findings=evidence_blob[:1500],
                    raw_quotes=[evidence_blob[:1500]],
                    grounded_claims=[
                        GroundedClaim(
                            claim_id="biz_local_drilldown_c1",
                            claim="局部穿透与补录核实数据",
                            evidence_text=evidence_blob[:1500],
                        )
                    ],
                )
            )
        findings = verify_text_against_evidence(
            patch.replacement_text,
            local_notes,
            fast_llm=fast_llm,
            require_citations=False,
            bp_offline_notes=f"{offline_note}\n{instruction}".strip(),
        )
        errs = [f for f in findings if f.severity == "error"]
        warns = [f for f in findings if f.severity == "warning"]
        if errs:
            verification_notes.extend(f.reason for f in errs if f.reason)
            return "failed", verification_notes
        if warns:
            verification_notes.extend(f.reason for f in warns if f.reason)
            return "warning", verification_notes

    verification_notes.append("局部数字与底层数据/证据核验通过。")
    return "passed", verification_notes


def run_selection_chat(
    *,
    report_markdown: str,
    selections: list[SelectionAnchor],
    instruction: str,
    mode: Literal["auto", "ask", "edit"] = "auto",
    history: list[dict[str, str]] | None = None,
    store: EnterpriseDataStore | None = None,
    snapshot: OpsAnalysisSnapshot | None = None,
    notes: list[EvidenceNote] | None = None,
    uploaded_files: list[FileMeta] | None = None,
    services: ServiceContainer | None = None,
    offline_note: str = "",
    allow_web_search: bool = True,
) -> SelectionChatResult:
    """Execute selection-anchored Q&A or surgical localized editing with automatic verification."""
    all_notes = list(notes or [])
    intent = _detect_intent(instruction, mode)
    combined_query = " ".join(
        [instruction, *(s.selected_text[:160] for s in selections)]
    ).strip()

    # 1. Deterministic enterprise table penetration (biz_ops) OR generic CSV row lookup (general mode)
    drilldown_category = ""
    supporting_rows: list[dict[str, Any]] = []
    if store is not None and snapshot is not None:
        drilldown_category, supporting_rows = _extract_drilldown_rows(
            store, snapshot, combined_query
        )
    elif uploaded_files:
        csv_files = [
            f for f in uploaded_files if f.file_type == "csv" and Path(f.file_path).is_file()
        ]
        if csv_files:
            matched_rows: list[dict[str, Any]] = []
            fallback_rows: list[dict[str, Any]] = []
            for cf in csv_files[:3]:
                try:
                    with Path(cf.file_path).open("r", encoding="utf-8-sig", newline="") as fh:
                        reader = csv.DictReader(fh)
                        for idx_r, row in enumerate(reader):
                            if idx_r >= 200:
                                break
                            row_text = " ".join(str(v) for v in row.values())
                            if len(fallback_rows) < 12:
                                fallback_rows.append(dict(row))
                            if any(
                                tok in row_text
                                for tok in re.findall(r"[\u4e00-\u9fff]{2,}|20\d{2}|\d{6}", combined_query)
                            ):
                                matched_rows.append(dict(row))
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Skipping unreadable CSV %s in selection chat: %s", cf.filename, exc)
            chosen = matched_rows[:15] if matched_rows else fallback_rows[:12]
            if chosen:
                drilldown_category = csv_files[0].filename
                supporting_rows = chosen

    # 2. Internal uploaded documents RAG search
    rag_snippets: list[dict[str, Any]] = []
    if services is not None and uploaded_files:
        doc_ids = [f.file_id for f in uploaded_files if f.file_type in {"pdf", "markdown", "text"}]
        if doc_ids:
            try:
                hits = services.rag.search(combined_query[:300], top_k=3, file_ids=doc_ids)
                for h in hits:
                    rag_snippets.append(
                        {
                            "file_id": h.file_id,
                            "source": h.source,
                            "section_path": h.section_path,
                            "page_number": h.page_number,
                            "content": h.content[:400],
                        }
                    )
            except Exception:  # noqa: BLE001
                rag_snippets = []

    # 3. On-demand live Web search for external / competitor / latest dynamic questions
    web_sources: list[WebSourceSnippet] = []
    if (
        services is not None
        and getattr(services, "search", None) is not None
        and _should_run_web_search(instruction, selections, allow_web_search)
    ):
        try:
            search_q = instruction.strip()[:160]
            if selections and len(search_q) < 20:
                search_q = f"{selections[0].selected_text[:60]} {search_q}".strip()
            results = services.search.search(search_q, max_results=4)
            for sr in results[:4]:
                web_sources.append(
                    WebSourceSnippet(
                        title=str(getattr(sr, "title", "") or getattr(sr, "url", "")),
                        url=str(getattr(sr, "url", "")),
                        snippet=str(getattr(sr, "snippet", "") or getattr(sr, "content", ""))[:320],
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Selection chat on-demand web search failed: %s", exc)

    # 4. Locate every user-selected anchor in the raw Markdown so patches are surgical
    located_anchors: dict[str, dict[str, Any]] = {}
    for sel in selections:
        span = locate_anchor_in_markdown(
            report_markdown,
            sel.selected_text,
            prefix=sel.prefix,
            suffix=sel.suffix,
            section_title=sel.section_title,
        )
        if span is not None:
            start, end = span
            raw_matched = report_markdown[start:end]
            ctx_before = report_markdown[max(0, start - 60) : start]
            ctx_after = report_markdown[end : min(len(report_markdown), end + 60)]
        else:
            raw_matched = sel.selected_text
            ctx_before = sel.prefix[-60:]
            ctx_after = sel.suffix[:60]
        located_anchors[sel.id] = {
            "selection": sel,
            "raw_text": raw_matched,
            "context_before": ctx_before,
            "context_after": ctx_after,
        }

    # Gather citations referenced inside or right next to selections
    referenced_cids: list[str] = []
    for info in located_anchors.values():
        window = f"{info['context_before']}{info['raw_text']}{info['context_after']}"
        for cid in CITATION_PATTERN.findall(window):
            if cid not in referenced_cids:
                referenced_cids.append(cid)

    matched_note_lines: list[str] = []
    for n in all_notes:
        if n.source_id in referenced_cids:
            matched_note_lines.append(f"[{n.source_id}] {n.key_findings[:300]}")
        for gc in n.grounded_claims:
            if gc.claim_id in referenced_cids:
                matched_note_lines.append(
                    f"[{gc.claim_id}] 结论：{gc.claim} | 原文：\"{gc.evidence_text[:280]}\""
                )
    if not matched_note_lines:
        for n in all_notes[:6]:
            matched_note_lines.append(f"[{n.source_id}] {n.key_findings[:220]}")

    # 5. Deterministic fallback when no runnable LLM is configured (unit tests / offline)
    strong_llm = getattr(services, "strong_llm", None) if services is not None else None
    fast_llm = getattr(services, "fast_llm", None) if services is not None else None
    if not _is_runnable_llm(strong_llm):
        sel_summary = "、".join(f"「{s.selected_text[:30]}」" for s in selections) or "当前报告"
        answer_lines = [
            f"针对已选片段 {sel_summary}：",
            f"- **用户指令**：{instruction}",
        ]
        if drilldown_category:
            answer_lines.append(f"- **穿透数据表**：`{drilldown_category}`（命中 {len(supporting_rows)} 条）")
        if web_sources:
            answer_lines.append(f"- **联网检索补充**：命中 {len(web_sources)} 条外部来源")
        if offline_note.strip():
            answer_lines.append(f"- **线下核实说明**：{offline_note.strip()}")

        patches: list[SurgicalPatch] = []
        if intent == "edit" and selections:
            for sel in selections:
                info = located_anchors[sel.id]
                note_suffix = f"（{offline_note.strip()}）" if offline_note.strip() else f"（已按指令修订：{instruction[:40]}）"
                repl = f"{info['raw_text']}{note_suffix}"
                patch = SurgicalPatch(
                    patch_id=f"patch_{uuid.uuid4().hex[:8]}",
                    selection_id=sel.id,
                    section_title=sel.section_title,
                    original_text=info["raw_text"],
                    replacement_text=repl,
                    context_before=info["context_before"],
                    context_after=info["context_after"],
                    change_reason=f"局部更新选中片段：{instruction[:60]}",
                )
                v_status, v_notes = _verify_patch_locally(
                    patch,
                    notes=all_notes,
                    supporting_rows=supporting_rows,
                    rag_snippets=rag_snippets,
                    web_sources=web_sources,
                    snapshot=snapshot,
                    offline_note=offline_note,
                    instruction=instruction,
                    fast_llm=None,
                )
                patch.verification_status = v_status
                patch.verification_notes = v_notes
                patches.append(patch)

        return SelectionChatResult(
            intent=intent,
            answer_markdown="\n".join(answer_lines),
            drilldown_category=drilldown_category,
            supporting_rows=supporting_rows,
            rag_snippets=rag_snippets,
            web_sources=web_sources,
            patches=patches,
        )

    # 6. LLM-powered Q&A or Surgical Patching
    selections_block = "\n\n".join(
        f"- selection_id: {sel.id}\n"
        f"  所属章节: {sel.section_title or '未识别'}\n"
        f"  前文上下文: ...{located_anchors[sel.id]['context_before']}\n"
        f"  【用户选中的精确原文】: {located_anchors[sel.id]['raw_text']}\n"
        f"  后文上下文: {located_anchors[sel.id]['context_after']}..."
        for sel in selections
    ) or "（用户未划选特定片段，针对整份报告提问）"

    history_block = "\n".join(
        f"{'用户' if m.get('role') == 'user' else '助手'}: {str(m.get('content', ''))[:400]}"
        for m in (history or [])[-6:]
    ) or "（首轮对话）"

    rows_json = json.dumps(supporting_rows[:12], ensure_ascii=False, indent=2) if supporting_rows else "[]"
    rag_json = json.dumps(rag_snippets[:4], ensure_ascii=False, indent=2) if rag_snippets else "[]"
    web_json = (
        json.dumps([w.model_dump() for w in web_sources], ensure_ascii=False, indent=2)
        if web_sources
        else "[]"
    )

    role_label = (
        "资深企业经营分析（FP&A）助手"
        if snapshot is not None
        else "资深深度研究与财务分析助手"
    )
    system_prompt = (
        f"你是{role_label}，正在侧边栏协助用户针对报告中划选的【局部片段或数字】进行追问解答与精准局部修改。\n\n"
        "核心铁律：\n"
        "1. **绝不改写未选中的任何内容**：当用户要求修改时（intent='edit'），只为需要改动的 `selection_id` 输出 `replacement_text`，"
        "且 `replacement_text` 必须严格对应原选中片段本身（例如用户只选了一个数字，就只输出替换后的数字或极短表述；用户选了一段话，就只改写这一段话），"
        "严禁把上下文或其他段落混进 `replacement_text`！\n"
        "2. **零幻觉数字红线**：所有数字必须严格来源于底层穿透数据、报告证据池、内部文档摘录、联网检索结果或用户明确提供的线下核实说明；"
        "若缺少依据必须坦诚标注【原因缺失 / 待核实】。\n"
        "3. **意图判断**：若 mode 已明确指定则严格服从；若 mode='auto'，仅当用户明确提出修改、改写、替换、更正、删除、润色或补充进正文时才返回 intent='edit' 并给出 patches；纯提问/追问数据来源/查竞品返回 intent='ask' 且 patches 为空。"
    )
    user_prompt = (
        f"指定模式：{mode}（建议初步判断：{intent}）\n"
        f"历史对话：\n{history_block}\n\n"
        f"用户划选的队列片段（共 {len(selections)} 处）：\n{selections_block}\n\n"
        f"用户最新提问 / 修改指令：{instruction}\n"
        f"财务 BP 线下补充说明：{offline_note.strip() or '无'}\n\n"
        f"已有报告证据卡片摘录：\n" + ("\n".join(matched_note_lines[:10]) or "无") + "\n\n"
        f"确定性底层穿透数据（表 `{drilldown_category or '无'}`）：\n{rows_json}\n\n"
        f"内部文档 RAG 摘录：\n{rag_json}\n\n"
        f"实时联网搜索补充资料：\n{web_json}\n\n"
        "请输出结构化回复（_SelectionChatLLMOutput JSON）："
    )

    llm_out = invoke_structured(
        strong_llm,
        _SelectionChatLLMOutput,
        [
            ("system", system_prompt),
            ("user", user_prompt),
        ],
    )

    final_intent: Literal["ask", "edit"] = (
        mode if mode in {"ask", "edit"} else llm_out.intent
    )
    verified_patches: list[SurgicalPatch] = []
    if final_intent == "edit" and llm_out.patches:
        for draft_p in llm_out.patches:
            info = located_anchors.get(draft_p.selection_id)
            if info is None and selections:
                # Fallback to first selection if LLM omitted exact ID on single-selection edit
                info = located_anchors[selections[0].id]
            if info is None:
                continue
            sel_obj: SelectionAnchor = info["selection"]
            patch = SurgicalPatch(
                patch_id=f"patch_{uuid.uuid4().hex[:8]}",
                selection_id=sel_obj.id,
                section_title=sel_obj.section_title,
                original_text=info["raw_text"],
                replacement_text=draft_p.replacement_text,
                context_before=info["context_before"],
                context_after=info["context_after"],
                change_reason=draft_p.change_reason.strip() or "按用户指令局部修订",
            )
            v_status, v_notes = _verify_patch_locally(
                patch,
                notes=all_notes,
                supporting_rows=supporting_rows,
                rag_snippets=rag_snippets,
                web_sources=web_sources,
                snapshot=snapshot,
                offline_note=offline_note,
                instruction=instruction,
                fast_llm=fast_llm,
            )
            patch.verification_status = v_status
            patch.verification_notes = v_notes
            verified_patches.append(patch)

    return SelectionChatResult(
        intent=final_intent,
        answer_markdown=llm_out.answer_markdown,
        drilldown_category=drilldown_category,
        supporting_rows=supporting_rows,
        rag_snippets=rag_snippets,
        web_sources=web_sources,
        patches=verified_patches,
    )
