"""Two-stage post-generation verifier with bounded review-and-revise feedback.

Stage 1 (Deterministic, zero LLM cost):
1. Every citation tag `[claim_id]` or `[source_id]` in the draft exists in `research_notes`.
2. Report body contains valid citations when evidence notes exist (if required).
3. Every embedded local Markdown chart image path exists on disk (or is registered).
4. Sentence-level numeric grounding: numbers inside a cited sentence are checked against
   the verbatim `evidence_text` / `raw_quotes` of the cited claim(s)/card(s).
5. Enterprise FP&A (`biz_ops`) headline KPI & unexplained-anomaly anti-hallucination guardrails.

Stage 2 (Semantic Entailment via `fast_llm`, batched):
6. Evaluates factual sentences across the report against their cited `evidence_text`
   (and checks uncited factual statements against the evidence pool) to detect
   exaggeration, contradiction, fabrication (`unsupported`), or missing citations (`uncited_fact`).

When issues are detected and `verify_retry_count < max_verify_retries`, produces
actionable sentence-level review comments (`verifier_feedback`) and sets `needs_rewrite=True`.
When retries are exhausted, persists `verification_findings` in state so the frontend can
highlight dubious/unsupported sentences directly in red/yellow with inline explanations.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from deep_research.core.llm import invoke_structured
from deep_research.core.schemas import (
    EvidenceNote,
    GroundedClaim,
    SentenceVerificationBatchOutput,
    SentenceVerificationItem,
)
from deep_research.graph.state import ResearchState
from deep_research.services.evidence_validation import numeric_tokens
from deep_research.services.interfaces import ServiceContainer

logger = logging.getLogger(__name__)

# Matches structured citation tags like [web_T1], [web_T1_c1], [rag_T2_c3], [data_T3_c1],
# [biz_scorecard_c2], [doc_1_p2], or [1] while ignoring Markdown links `[text](url)` and images `![alt](path)`.
CITATION_PATTERN = re.compile(
    r"(?<!!)\[((?:web|rag|data|doc|csv|biz)_[A-Za-z0-9_\-]+|\d+)\](?!\()"
)
IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_REF_HEADING_RE = re.compile(r"(?m)^#{1,3}\s*(?:参考来源|参考文献|来源汇总|References|Sources).*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；!?])\s*|(?<=\.)\s+(?=[A-Z\u4e00-\u9fff])")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")

_UNCERTAINTY_MARKERS = (
    "待核实",
    "原因缺失",
    "未在现有文档",
    "文档未说明",
    "未说明原因",
    "尚未核实",
    "待确认",
    "无文档依据",
    "暂未覆盖",
)

_VERIFIER_STAGE2_SYSTEM = """你是严格的事实核查与语义蕴含审计专家（Sentence-Level Fact Verifier）。
你的职责是逐句核对研究报告中的事实陈述，判断它们是否被所引用的原始证据片段真实支持。

判定标签（verdict）：
- "supported"：句子中的事实、数字、趋势和归因均被所引用的原文依据直接支持，或属于不引入新事实的结构过渡/行动建议/客观总结。
- "exaggerated_or_contradicted"：引用了真实来源，但存在过度推断、夸大程度、将“归属说法”写成既定事实、口径混淆，或与原文存在轻度偏差/矛盾。
- "unsupported"：句中声称的关键事实、数字或因果归因在所引用证据中完全找不到依据，属于编造、张冠李戴或严重矛盾。
- "uncited_fact"：句子包含具体的外部事实、业务归因或关键量化数据，但未标注任何引用编号（且不属于纯结构过渡或合理行动建议）。

核查原则：
1. 严禁放过数字篡改（例如原文写 5%，正文写 50%）、实体张冠李戴或无依据编造归因。
2. 对合理的数据四舍五入（如 62.48% 写作 62.5%）、单位等价换算（如 0.625 写作 62.5%）以及基于证据的克制措辞，应判为 supported。
3. 必须为输入中的每一个 sentence_id 返回一条判定，reason 用简洁中文指出具体问题，suggested_fix 给出可直接执行的修改建议。"""


def _is_runnable_llm(llm: Any) -> bool:
    return llm is not None and (
        callable(getattr(llm, "with_structured_output", None))
        or callable(getattr(llm, "invoke", None))
    )


def _build_citation_registry(
    notes: list[EvidenceNote],
) -> tuple[set[str], dict[str, EvidenceNote], dict[str, tuple[EvidenceNote, GroundedClaim]]]:
    note_map: dict[str, EvidenceNote] = {}
    claim_map: dict[str, tuple[EvidenceNote, GroundedClaim]] = {}
    for note in notes:
        note_map[note.source_id] = note
        for idx, gc in enumerate(note.grounded_claims, start=1):
            cid = (gc.claim_id or "").strip() or f"{note.source_id}_c{idx}"
            claim_map[cid] = (note, gc)
    valid_ids = set(note_map.keys()) | set(claim_map.keys())
    return valid_ids, note_map, claim_map


def _evidence_text_for_id(
    cid: str,
    note_map: dict[str, EvidenceNote],
    claim_map: dict[str, tuple[EvidenceNote, GroundedClaim]],
) -> str:
    if cid in claim_map:
        note, gc = claim_map[cid]
        parts = [gc.claim, gc.evidence_text]
        if gc.derived_reasoning:
            parts.append(gc.derived_reasoning)
        for corr in gc.corroborating_sources:
            parts.append(corr.evidence_text)
        # Also allow source_ref / title for entity names
        if gc.title:
            parts.append(gc.title)
        if note.source_ref:
            parts.append(note.source_ref)
        return "\n".join(p for p in parts if p)
    if cid in note_map:
        note = note_map[cid]
        parts = [note.key_findings, *note.raw_quotes]
        for gc in note.grounded_claims:
            parts.append(gc.claim)
            parts.append(gc.evidence_text)
            if gc.derived_reasoning:
                parts.append(gc.derived_reasoning)
        if note.source_ref:
            parts.append(note.source_ref)
        return "\n".join(p for p in parts if p)
    return ""


def _parse_float(tok: str) -> float | None:
    try:
        return float(tok)
    except ValueError:
        return None


def _number_token_supported(token: str, evidence_tokens: set[str], evidence_floats: list[float]) -> bool:
    if token in evidence_tokens:
        return True
    val = _parse_float(token)
    if val is None:
        return True
    # Allow integer rounding/1-decimal tolerance and decimal<->percent equivalence (0.625 <-> 62.5)
    for ev in evidence_floats:
        if abs(val - ev) <= max(0.06, abs(ev) * 0.005):
            return True
        if abs(val - ev * 100.0) <= max(0.06, abs(ev * 100.0) * 0.005):
            return True
        if abs(val * 100.0 - ev) <= max(0.06, abs(ev) * 0.005):
            return True
    return False


def _strip_citation_and_links(text: str) -> str:
    cleaned = CITATION_PATTERN.sub("", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"[*_`~]", "", cleaned)
    return cleaned.strip()


def _extract_verifiable_sentences(draft: str) -> list[dict[str, Any]]:
    """Split a Markdown report into verifiable factual sentences / statements."""
    if not draft or not draft.strip():
        return []
    body = draft
    # Cut off trailing reference/verifier appendix so we don't verify reference listings
    ref_match = _REF_HEADING_RE.search(body)
    if ref_match:
        body = body[: ref_match.start()]
    verifier_tail = body.find("> ⚠️ **自动化校验提示")
    if verifier_tail != -1:
        body = body[:verifier_tail]
    body = _FENCED_CODE_RE.sub("\n", body)

    sentences: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line == "---" or line.startswith("#") or IMAGE_PATTERN.fullmatch(line):
            continue
        # Skip markdown table alignment separator lines like | --- | :---: |
        if line.startswith("|") and set(line) <= {"|", "-", ":", " "}:
            continue
        # Strip leading markdown list/blockquote prefixes
        is_table_row = line.startswith("|")
        cleaned_line = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+|>\s+)", "", line).strip()
        if not cleaned_line:
            continue

        chunks = [cleaned_line] if is_table_row else _SENTENCE_SPLIT_RE.split(cleaned_line)
        for chunk in chunks:
            sent = chunk.strip()
            if not sent:
                continue
            cited = CITATION_PATTERN.findall(sent)
            plain = _strip_citation_and_links(sent)
            # Ignore ultra-short non-factual fragments without citations or numbers
            has_nums = bool(numeric_tokens(plain))
            if len(plain) < 10 and not cited and not has_nums:
                continue
            # Skip table header rows (usually short column names with no numbers or citations)
            if is_table_row and not cited and not has_nums:
                continue
            if sent in seen_texts:
                continue
            seen_texts.add(sent)
            sentences.append(
                {
                    "sentence_id": f"S{len(sentences) + 1}",
                    "raw": sent,
                    "plain": plain,
                    "cited_ids": list(dict.fromkeys(cited)),
                }
            )
    return sentences


_VERIFIER_NUMBER_RE = re.compile(
    r"(?<![0-9A-Za-z_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?=(?:%|pct|pp|bps|倍|万|亿|元|天|小时|人|个|家)?(?![0-9A-Za-z_])|pct\b|pp\b|bps\b)"
)


def _extract_numeric_tokens(text: str) -> set[str]:
    """Extract numeric tokens including financial suffix forms like 3.38pct or 69.20%."""
    tokens = set(numeric_tokens(text))
    for match in _VERIFIER_NUMBER_RE.finditer(text):
        tokens.add(match.group().replace(",", ""))
    return tokens


def _find_unsupported_numbers(sentence_plain: str, evidence_blob: str) -> list[str]:
    """Deterministically detect concrete numeric figures in sentence absent from cited evidence."""
    # Strip structured alphanumeric codes (vouchers/projects/action items like GL-202409-S9901, PRJ-2024Q3-N01)
    scrubbed = re.sub(r"\b[A-Za-z]{1,6}(?:-[A-Za-z0-9]+){1,4}\b", "", sentence_plain)
    # Strip calendar quarter tags (2024Q3, Q3) and non-metric identifiers (P1, V3.2, T1, S1)
    scrubbed = re.sub(r"\b(?:19|20)\d{2}Q[1-4]\b", "", scrubbed)
    scrubbed = re.sub(r"\b(?:Q[1-4]|P[0-3]|V\d+(?:\.\d+)?|T\d+|S\d+|M\d+)\b", "", scrubbed)
    # Strip leading numbering / list indices like "1." or "第1章"
    scrubbed = re.sub(r"第\s*\d+\s*[章节条款步项页期]", "", scrubbed)
    sent_tokens = _extract_numeric_tokens(scrubbed)
    if not sent_tokens:
        return []
    ev_tokens = _extract_numeric_tokens(evidence_blob)
    ev_floats = [f for t in ev_tokens if (f := _parse_float(t)) is not None]
    missing: list[str] = []
    for tok in sorted(sent_tokens):
        # Ignore single-digit small counts (1-9) unless they have a decimal (e.g., 1.5)
        if tok.isdigit() and len(tok) == 1:
            continue
        if not _number_token_supported(tok, ev_tokens, ev_floats):
            missing.append(tok)
    return missing


def _run_stage2_llm_verification(
    sentences: list[dict[str, Any]],
    *,
    note_map: dict[str, EvidenceNote],
    claim_map: dict[str, tuple[EvidenceNote, GroundedClaim]],
    fast_llm: Any,
    require_citations: bool,
    bp_offline_notes: str = "",
) -> list[SentenceVerificationItem]:
    """Batch-verify sentences against their cited evidence using fast_llm."""
    if not sentences or not _is_runnable_llm(fast_llm):
        return []

    # Build a compact global evidence digest for checking uncited sentences
    digest_lines: list[str] = []
    for note in note_map.values():
        if note.grounded_claims:
            for gc in note.grounded_claims[:6]:
                digest_lines.append(f"[{gc.claim_id}] {gc.claim[:140]}")
        else:
            digest_lines.append(f"[{note.source_id}] {note.key_findings[:160]}")
    global_digest = "\n".join(digest_lines[:40]) or "（无）"
    if bp_offline_notes.strip():
        global_digest += f"\n[财务BP线下核实补充] {bp_offline_notes.strip()[:400]}"

    all_items: list[SentenceVerificationItem] = []
    batch_size = 12
    # Cap total checked sentences at 48 to keep latency bounded on very long reports
    target_sentences = sentences[:48]
    for start in range(0, len(target_sentences), batch_size):
        batch = target_sentences[start : start + batch_size]
        lines: list[str] = []
        for s in batch:
            cited = s["cited_ids"]
            if cited:
                ev_parts = []
                for cid in cited:
                    txt = _evidence_text_for_id(cid, note_map, claim_map)
                    if txt:
                        ev_parts.append(f"  - [{cid}] 原文依据：{txt[:420]}")
                    else:
                        ev_parts.append(f"  - [{cid}] （无效引用编号，证据库中不存在）")
                ev_block = "\n".join(ev_parts)
            else:
                ev_block = "  - （未标注任何引用编号）"
            lines.append(
                f"{s['sentence_id']} | 句子：{s['raw'][:360]}\n"
                f"  引用：{', '.join(cited) if cited else '无'}\n"
                f"{ev_block}"
            )
        user_prompt = (
            f"是否强制要求事实句带引用：{'是' if require_citations else '否'}\n"
            f"全局已核实证据摘要（用于辅助判断无引用句是否为编造或漏标）：\n{global_digest}\n\n"
            f"请逐条核验以下 {len(batch)} 个句子，并按 sentence_id 返回结构化判定：\n\n"
            + "\n\n".join(lines)
        )
        try:
            res = invoke_structured(
                fast_llm,
                SentenceVerificationBatchOutput,
                [
                    ("system", _VERIFIER_STAGE2_SYSTEM),
                    ("user", user_prompt),
                ],
            )
            by_id = {item.sentence_id: item for item in res.items}
            for s in batch:
                item = by_id.get(s["sentence_id"])
                if item is None:
                    continue
                severity = (
                    "error"
                    if item.verdict == "unsupported"
                    else "warning"
                    if item.verdict in {"exaggerated_or_contradicted", "uncited_fact"}
                    else "ok"
                )
                # If citations are not required, downgrade pure uncited_fact to ok
                if item.verdict == "uncited_fact" and not require_citations:
                    severity = "ok"
                all_items.append(
                    SentenceVerificationItem(
                        sentence_id=s["sentence_id"],
                        sentence=s["plain"] or s["raw"],
                        cited_ids=s["cited_ids"],
                        verdict=item.verdict,
                        severity=severity,
                        reason=item.reason.strip(),
                        suggested_fix=item.suggested_fix.strip(),
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Stage 2 semantic verification batch skipped due to LLM error: %s", exc)
            continue
    return all_items


def verify_text_against_evidence(
    text: str,
    notes: list[EvidenceNote],
    *,
    fast_llm: Any = None,
    require_citations: bool = False,
    bp_offline_notes: str = "",
) -> list[SentenceVerificationItem]:
    """Reusable two-stage verification helper (used by Verifier node and localized edit diff check)."""
    valid_ids, note_map, claim_map = _build_citation_registry(notes)
    sentences = _extract_verifiable_sentences(text)
    if not sentences:
        return []

    findings_by_id: dict[str, SentenceVerificationItem] = {}
    stage2_candidates: list[dict[str, Any]] = []

    for s in sentences:
        cited = s["cited_ids"]
        bad_cids = [cid for cid in cited if cid not in valid_ids]
        if bad_cids:
            findings_by_id[s["sentence_id"]] = SentenceVerificationItem(
                sentence_id=s["sentence_id"],
                sentence=s["plain"] or s["raw"],
                cited_ids=cited,
                verdict="unsupported",
                severity="error",
                reason=f"引用了不存在的编号：{', '.join(f'[{c}]' for c in bad_cids)}",
                suggested_fix="替换为证据白名单中真实存在的引用编号或删除无依据表述。",
            )
            continue

        if cited:
            evidence_blob = "\n".join(
                _evidence_text_for_id(cid, note_map, claim_map) for cid in cited
            )
            if bp_offline_notes.strip():
                evidence_blob = f"{evidence_blob}\n{bp_offline_notes}"
            missing_nums = _find_unsupported_numbers(s["plain"], evidence_blob)
            if missing_nums:
                findings_by_id[s["sentence_id"]] = SentenceVerificationItem(
                    sentence_id=s["sentence_id"],
                    sentence=s["plain"] or s["raw"],
                    cited_ids=cited,
                    verdict="unsupported",
                    severity="error",
                    reason=(
                        f"数字核对不通过：句中数值 {', '.join(missing_nums)} 未在所引用证据 "
                        f"{', '.join(f'[{c}]' for c in cited)} 的原文片段中出现。"
                    ),
                    suggested_fix="请核对原始证据片段中的准确数字，或补充对应计算/数据来源引用。",
                )
                continue

        stage2_candidates.append(s)

    # Stage 2: batch LLM entailment on remaining factual sentences
    if stage2_candidates and _is_runnable_llm(fast_llm):
        stage2_items = _run_stage2_llm_verification(
            stage2_candidates,
            note_map=note_map,
            claim_map=claim_map,
            fast_llm=fast_llm,
            require_citations=require_citations,
            bp_offline_notes=bp_offline_notes,
        )
        for item in stage2_items:
            if item.severity != "ok":
                findings_by_id[item.sentence_id] = item

    ordered = [
        findings_by_id[s["sentence_id"]]
        for s in sentences
        if s["sentence_id"] in findings_by_id
    ]
    return ordered


def _number_appears(text: str, value: float, *, is_pct: bool = False) -> bool:
    """Check whether a canonical KPI figure appears in draft text (allowing 1/2 decimals & commas)."""
    normalized = text.replace(",", "").replace("，", "")
    if is_pct:
        pct_val = value * 100.0
        candidates = {f"{pct_val:.2f}%", f"{pct_val:.1f}%", f"{pct_val:.2f} %", f"{pct_val:.1f} %"}
        return any(c in normalized for c in candidates)
    candidates = {f"{value:.2f}", f"{value:.1f}", f"{value:.0f}"}
    return any(c in normalized for c in candidates)


def _check_biz_ops_guardrails(state: ResearchState, draft: str) -> list[str]:
    """Deterministic FP&A guardrails: headline KPI consistency + unexplained anomaly anti-hallucination."""
    if state.get("workflow_mode") != "biz_ops" or not state.get("ops_snapshot"):
        return []

    snap = state["ops_snapshot"]
    errors: list[str] = []
    playbook = state.get("biz_playbook") or "mbr_qbr"

    # 1. Core KPI consistency guardrail (enforced on full mbr_qbr reports)
    if playbook == "mbr_qbr":
        kpi_by_id = {k["metric_id"]: k for k in snap.get("executive_kpis", [])}
        rev_kpi = kpi_by_id.get("revenue")
        gm_kpi = kpi_by_id.get("gross_margin")
        if rev_kpi is not None and not _number_appears(draft, float(rev_kpi["actual"]), is_pct=False):
            errors.append(
                f"经分数字一致性校验失败：正文未准确体现 Stage 1 确定性大盘营收 {float(rev_kpi['actual']):,.2f} 万元（来源 [biz_scorecard]）。"
            )
        if gm_kpi is not None and not _number_appears(draft, float(gm_kpi["actual"]), is_pct=True):
            errors.append(
                f"经分数字一致性校验失败：正文未准确体现 Stage 1 确定性大盘毛利率 {float(gm_kpi['actual']) * 100:.2f}%（来源 [biz_scorecard]）。"
            )

    # 2. Anti-hallucination refusal guardrail for unexplained anomalies
    bp_notes = (state.get("bp_offline_notes") or "").strip()
    unexplained_ids = set(state.get("unexplained_anomaly_ids") or [])
    if unexplained_ids and not bp_notes:
        anomalies = [a for a in snap.get("anomalies", []) if a.get("anomaly_id") in unexplained_ids]
        rag_notes = [n for n in state.get("research_notes", []) if n.agent_type == "rag"]
        for anom in anomalies:
            region = str(anom.get("region", ""))
            vouchers = [str(ev.get("entry_id", "")) for ev in anom.get("drilldown_evidence", []) if ev.get("entry_id")]
            explained_in_rag = False
            for rn in rag_notes:
                if rn.status != "found":
                    continue
                for gc in rn.grounded_claims:
                    blob = f"{gc.claim} {gc.evidence_text}"
                    if (vouchers and any(v in blob for v in vouchers)) or (
                        region and region in blob and ("9月" in blob or "2024-09" in blob) and "销售费用" in blob
                    ):
                        explained_in_rag = True
                        break
            if not explained_in_rag:
                has_marker = any(marker in draft for marker in _UNCERTAINTY_MARKERS)
                if not has_marker:
                    voucher_hint = f"（涉及总账凭证 {', '.join(vouchers[:2])}）" if vouchers else ""
                    errors.append(
                        f"反幻觉红线未通过：异常 {anom.get('anomaly_id')}（{anom.get('headline')}）{voucher_hint}在现有内部文档中无归因依据，"
                        "且财务 BP 未填写线下核实备注；正文必须显式标注【原因缺失 / 待核实】并提示核实对象，严禁编造归因。"
                    )

    return errors


def _build_verifier_feedback(
    errors: list[str],
    valid_source_ids: set[str],
    valid_claim_ids: set[str],
    registered_charts: set[str],
    retry_round: int,
    max_retries: int,
) -> str:
    """Format structured, actionable review comments for the Writer node."""
    error_lines = "\n".join(f"- {err}" for err in errors)
    allowed_ids = ", ".join(f"[{sid}]" for sid in sorted(valid_source_ids)) or "无"
    allowed_claims = ", ".join(f"[{cid}]" for cid in sorted(valid_claim_ids)[:50]) or "无"
    allowed_charts = ", ".join(sorted(registered_charts)) or "无（请勿虚构本地图片链接）"
    round_header = (
        f"第 {retry_round}/{max_retries} 轮两级逐句审稿校验未通过，发现以下问题："
        if max_retries > 0
        else "两级逐句审稿校验未通过，发现以下问题："
    )
    return (
        f"{round_header}\n"
        f"{error_lines}\n\n"
        "修改要求：\n"
        "1. 删除或修正所有未授权/伪造引用编号，优先使用细粒度单条 `[claim_id]`（如 `[web_T1_c1]`、`[rag_T2_c1]`）。\n"
        "2. 逐条修复上方指出的数字偏差、过度推断或无依据表述，确保每一句事实陈述都能被所引用原文直接支持。\n"
        "3. 若正文缺少溯源引用，请对照证据卡片为关键事实、数据与核心结论补齐 `[claim_id]` / `[source_id]` 标签。\n"
        "4. 删除不存在的本地图片链接，或仅嵌入下方真实存在的图表路径。\n"
        "5. 保留原稿合理的章节结构与已核实内容，直接输出修订后的完整 Markdown 报告，不要附带修改说明。\n\n"
        f"允许使用的卡片 source_id 白名单：{allowed_ids}\n"
        f"允许使用的单条 claim_id 白名单（部分）：{allowed_claims}\n"
        f"允许使用的图表路径白名单：{allowed_charts}"
    )


def _run_verification(
    state: ResearchState,
    *,
    default_max_retries: int,
    require_citations: bool,
    fast_llm: Any = None,
) -> dict[str, Any]:
    draft = state.get("draft_report", "")
    notes = state.get("research_notes", [])
    verify_retry_count = state.get("verify_retry_count", 0)
    max_verify_retries = state.get("max_verify_retries", default_max_retries)

    valid_citation_ids, note_map, claim_map = _build_citation_registry(notes)
    valid_source_ids = set(note_map.keys())
    valid_claim_ids = set(claim_map.keys())
    registered_charts = {p for n in notes for p in n.chart_paths}
    errors: list[str] = []

    cited_ids = sorted(set(CITATION_PATTERN.findall(draft)))
    for cid in cited_ids:
        if cid not in valid_citation_ids:
            errors.append(f"检测到未授权/伪造引用编号: [{cid}]")

    if require_citations and valid_source_ids and not cited_ids:
        errors.append("报告正文未包含任何合法 [source_id] 溯源引用。")

    seen_bad_images: set[str] = set()
    for raw_img_path in IMAGE_PATTERN.findall(draft):
        img_path = raw_img_path.strip()
        if img_path.startswith(("http://", "https://")) or img_path in seen_bad_images:
            continue
        if img_path not in registered_charts and not Path(img_path).exists():
            seen_bad_images.add(img_path)
            errors.append(f"检测到无效图表路径: {img_path}")

    errors.extend(_check_biz_ops_guardrails(state, draft))

    # Two-stage sentence-by-sentence factual & semantic verification
    sentence_findings: list[SentenceVerificationItem] = []
    if notes and draft.strip():
        sentence_findings = verify_text_against_evidence(
            draft,
            notes,
            fast_llm=fast_llm,
            require_citations=require_citations,
            bp_offline_notes=str(state.get("bp_offline_notes") or ""),
        )
        for item in sentence_findings:
            # Avoid duplicating pure invalid-citation errors already listed above
            if "引用了不存在的编号" in item.reason:
                continue
            label = (
                "【无依据/数字冲突】"
                if item.verdict == "unsupported"
                else "【夸大/矛盾】"
                if item.verdict == "exaggerated_or_contradicted"
                else "【事实缺引用】"
            )
            fix_hint = f"（建议：{item.suggested_fix}）" if item.suggested_fix else ""
            errors.append(f"{label}「{item.sentence[:90]}」：{item.reason}{fix_hint}")

    serialized_findings = [item.model_dump() for item in sentence_findings]

    if not errors:
        return {
            "citation_errors": [],
            "verification_findings": [],
            "verifier_feedback": "",
            "needs_rewrite": False,
            "final_report": draft,
        }

    can_retry = verify_retry_count < max_verify_retries
    if can_retry:
        next_retry_count = verify_retry_count + 1
        feedback = _build_verifier_feedback(
            errors=errors,
            valid_source_ids=valid_source_ids,
            valid_claim_ids=valid_claim_ids,
            registered_charts=registered_charts,
            retry_round=next_retry_count,
            max_retries=max_verify_retries,
        )
        return {
            "citation_errors": errors,
            "verification_findings": serialized_findings,
            "verifier_feedback": feedback,
            "verify_retry_count": next_retry_count,
            "needs_rewrite": True,
        }

    feedback = _build_verifier_feedback(
        errors=errors,
        valid_source_ids=valid_source_ids,
        valid_claim_ids=valid_claim_ids,
        registered_charts=registered_charts,
        retry_round=verify_retry_count,
        max_retries=max_verify_retries,
    )
    warning_block = "\n".join(f"- {err}" for err in errors)
    retry_note = f"（经 {verify_retry_count} 轮修订后仍存在问题）" if verify_retry_count > 0 else ""
    final_report = (
        f"{draft}\n\n---\n> ⚠️ **自动化校验提示（Verifier{retry_note}）**：\n{warning_block}\n"
    )
    return {
        "citation_errors": errors,
        "verification_findings": serialized_findings,
        "verifier_feedback": feedback,
        "needs_rewrite": False,
        "final_report": final_report,
    }


def make_verifier_node(services: ServiceContainer):
    """Create a configured verifier node using workflow retry, citation, and fast_llm settings."""
    default_max_retries = services.settings.workflow.max_verify_retries
    require_citations = services.settings.report.require_citations
    fast_llm = getattr(services, "fast_llm", None)

    def _verifier(state: ResearchState) -> dict[str, Any]:
        return _run_verification(
            state,
            default_max_retries=default_max_retries,
            require_citations=require_citations,
            fast_llm=fast_llm,
        )

    return _verifier


def verifier_node(state: ResearchState) -> dict[str, Any]:
    """Standalone verifier node (defaults to max_verify_retries=0 unless specified in state)."""
    return _run_verification(
        state,
        default_max_retries=0,
        require_citations=True,
        fast_llm=None,
    )
