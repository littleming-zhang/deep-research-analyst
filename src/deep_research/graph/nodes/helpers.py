"""Shared formatting and deterministic guardrail helpers for graph nodes."""

from __future__ import annotations

from deep_research.core.schemas import EvidenceNote, FileMeta, OutlineSection, SubTask

DOC_FILE_TYPES = {"pdf", "markdown", "text"}
TABLE_FILE_TYPES = {"csv", "excel", "sqlite"}


def format_files_summary(files: list[FileMeta]) -> str:
    if not files:
        return "（无上传文件，仅可使用外部联网调研 web）"
    lines = []
    for f in files:
        lines.append(
            f"- [{f.file_id}] {f.filename} (type={f.file_type})\n  预览: {f.schema_preview}"
        )
    return "\n".join(lines)


def format_outline_context(
    report_outline: list[str],
    outline_sections: list[OutlineSection] | None = None,
) -> str:
    """Format report outline with per-section key_points and writing_requirements for Writer/Critic."""
    if outline_sections:
        lines: list[str] = []
        for idx, sec in enumerate(outline_sections, start=1):
            lines.append(f"{idx}. [{sec.section_id or f'S{idx}'}] {sec.title}")
            for pt in sec.key_points:
                lines.append(f"   - 要点：{pt}")
            if sec.writing_requirements:
                lines.append(f"   - 写作要求：{sec.writing_requirements}")
        return "\n".join(lines)
    if not report_outline:
        return ""
    return "\n".join(f"{i}. {title}" for i, title in enumerate(report_outline, start=1))


def format_notes_context(notes: list[EvidenceNote]) -> str:
    if not notes:
        return "（暂无证据卡片）"
    blocks = []
    for n in notes:
        quotes = "\n    ".join(f'"{q}"' for q in n.raw_quotes) if n.raw_quotes else "（无原文摘录）"
        charts = ", ".join(n.chart_paths) if n.chart_paths else "无"
        claims_block = ""
        if n.grounded_claims:
            claim_lines = []
            for idx, gc in enumerate(n.grounded_claims, start=1):
                cid = gc.claim_id or f"{n.source_id}_c{idx}"
                score_str = f" | score={gc.relevance_score:.2f}" if gc.relevance_score is not None else ""
                if gc.url:
                    date_str = f" | 日期={gc.published_date}" if gc.published_date else ""
                    tier_str = f" | 权威度={gc.credibility_tier}" if gc.credibility_tier else ""
                    title_part = f"[{gc.title}]({gc.url})" if gc.title else gc.url
                    trace = f"{title_part}{date_str}{tier_str} | doc_id={gc.chunk_id} | query={gc.source_query}{score_str}"
                else:
                    page_str = f"p.{gc.page_number}" if gc.page_number is not None else "p.?"
                    sec_str = f" | 章节={gc.section_path}" if gc.section_path else ""
                    trace = f"file_id={gc.file_id} | chunk_id={gc.chunk_id} | {page_str}{sec_str} | query={gc.source_query}{score_str}"
                corroboration_text = "".join(
                    f'\n       [独立佐证] [{src.title or src.url}]({src.url})："{src.evidence_text}"'
                    for src in gc.corroborating_sources
                )
                claim_lines.append(
                    f"    - [{cid}] [结论] {gc.claim}\n"
                    f"       [原文依据] \"{gc.evidence_text}\"\n"
                    f"       [溯源] {trace}{corroboration_text}"
                )
            claims_block = "\n- 细粒度单条可追溯证据（请优先引用具体单条编号如 [web_T1_c1] / [rag_T2_c1] / [biz_scorecard_c1]）:\n" + "\n".join(claim_lines)
        blocks.append(
            f"### [{n.source_id}] (task={n.task_id}, agent={n.agent_type}, status={n.status})\n"
            f"- 出处: {n.source_ref}\n"
            f"- 核心发现: {n.key_findings}{claims_block}\n"
            f"- 原始证据摘录:\n    {quotes}\n"
            f"- 生成图表: {charts}"
        )
    return "\n\n".join(blocks)


def sanitize_tasks_against_files(
    tasks: list[SubTask],
    uploaded_files: list[FileMeta],
) -> list[SubTask]:
    """Deterministic guardrail: never route to RAG/Data Analyst when matching files are absent."""
    doc_ids = {f.file_id for f in uploaded_files if f.file_type in DOC_FILE_TYPES}
    table_ids = {f.file_id for f in uploaded_files if f.file_type in TABLE_FILE_TYPES}

    sanitized: list[SubTask] = []
    for t in tasks:
        if t.agent_type == "rag":
            if not doc_ids:
                sanitized.append(t.model_copy(update={"agent_type": "web", "target_file_ids": []}))
                continue
            valid_targets = [fid for fid in t.target_file_ids if fid in doc_ids] or sorted(doc_ids)
            sanitized.append(t.model_copy(update={"target_file_ids": valid_targets}))
        elif t.agent_type == "data_analysis":
            if not table_ids:
                sanitized.append(t.model_copy(update={"agent_type": "web", "target_file_ids": []}))
                continue
            valid_targets = (
                [fid for fid in t.target_file_ids if fid in table_ids] or sorted(table_ids)
            )
            sanitized.append(t.model_copy(update={"target_file_ids": valid_targets}))
        else:
            sanitized.append(t.model_copy(update={"target_file_ids": []}))
    return sanitized
