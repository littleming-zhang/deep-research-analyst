"""Deterministic post-generation verifier with bounded review-and-revise feedback.

Checks:
1. Every citation tag `[source_id]` in the draft report actually exists in `research_notes`.
2. Report body contains valid `[source_id]` citations when evidence notes exist (if required).
3. Every embedded local Markdown chart image path exists on disk (or is registered).

When errors are detected and `verify_retry_count < max_verify_retries`, produces
actionable review comments (`verifier_feedback`) and signals `needs_rewrite=True`
so the graph routes back to `writer` for targeted revision.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from deep_research.graph.state import ResearchState
from deep_research.services.interfaces import ServiceContainer

# Matches structured citation tags like [web_T1], [rag_T2], [data_T3], [doc_1_p2], or [1]
# while ignoring Markdown links `[text](url)` and images `![alt](path)`.
CITATION_PATTERN = re.compile(
    r"(?<!!)\[((?:web|rag|data|doc|csv)_[A-Za-z0-9_\-]+|\d+)\](?!\()"
)
IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def _build_verifier_feedback(
    errors: list[str],
    valid_source_ids: set[str],
    registered_charts: set[str],
    retry_round: int,
    max_retries: int,
) -> str:
    """Format structured, actionable review comments for the Writer node."""
    error_lines = "\n".join(f"- {err}" for err in errors)
    allowed_ids = ", ".join(f"[{sid}]" for sid in sorted(valid_source_ids)) or "无"
    allowed_charts = ", ".join(sorted(registered_charts)) or "无（请勿虚构本地图片链接）"
    round_header = (
        f"第 {retry_round}/{max_retries} 轮审稿校验未通过，发现以下问题："
        if max_retries > 0
        else "审稿校验未通过，发现以下问题："
    )
    return (
        f"{round_header}\n"
        f"{error_lines}\n\n"
        "修改要求：\n"
        "1. 删除或修正所有未授权/伪造引用编号，确保正文中每个 `[source_id]` 均严格来自下方白名单。\n"
        "2. 若正文缺少溯源引用，请对照证据卡片为关键事实、数据与核心结论补齐 `[source_id]` 标签。\n"
        "3. 删除不存在的本地图片链接，或仅嵌入下方真实存在的图表路径。\n"
        "4. 保留原稿合理的章节结构与已核实内容，直接输出修订后的完整 Markdown 报告，不要附带修改说明。\n\n"
        f"允许使用的 source_id 白名单：{allowed_ids}\n"
        f"允许使用的图表路径白名单：{allowed_charts}"
    )


def _run_verification(
    state: ResearchState,
    *,
    default_max_retries: int,
    require_citations: bool,
) -> dict[str, Any]:
    draft = state.get("draft_report", "")
    notes = state.get("research_notes", [])
    verify_retry_count = state.get("verify_retry_count", 0)
    max_verify_retries = state.get("max_verify_retries", default_max_retries)

    valid_source_ids = {n.source_id for n in notes}
    registered_charts = {p for n in notes for p in n.chart_paths}
    errors: list[str] = []

    cited_ids = sorted(set(CITATION_PATTERN.findall(draft)))
    for cid in cited_ids:
        if cid not in valid_source_ids:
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

    if not errors:
        return {
            "citation_errors": [],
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
            registered_charts=registered_charts,
            retry_round=next_retry_count,
            max_retries=max_verify_retries,
        )
        return {
            "citation_errors": errors,
            "verifier_feedback": feedback,
            "verify_retry_count": next_retry_count,
            "needs_rewrite": True,
        }

    feedback = _build_verifier_feedback(
        errors=errors,
        valid_source_ids=valid_source_ids,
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
        "verifier_feedback": feedback,
        "needs_rewrite": False,
        "final_report": final_report,
    }


def make_verifier_node(services: ServiceContainer):
    """Create a configured verifier node using workflow retry & citation settings."""
    default_max_retries = services.settings.workflow.max_verify_retries
    require_citations = services.settings.report.require_citations

    def _verifier(state: ResearchState) -> dict[str, Any]:
        return _run_verification(
            state,
            default_max_retries=default_max_retries,
            require_citations=require_citations,
        )

    return _verifier


def verifier_node(state: ResearchState) -> dict[str, Any]:
    """Standalone verifier node (defaults to max_verify_retries=0 unless specified in state)."""
    return _run_verification(
        state,
        default_max_retries=0,
        require_citations=True,
    )
