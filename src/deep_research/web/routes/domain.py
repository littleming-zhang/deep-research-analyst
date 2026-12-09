"""Enterprise Operations (FP&A) domain API: metrics dictionary, demo pack, audit, What-If & drilldown."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from deep_research.core.schemas import EvidenceNote
from deep_research.domain import (
    EnterpriseDataStore,
    OpsAnalysisSnapshot,
    SelectionAnchor,
    WhatIfSimulator,
    apply_surgical_patches,
    load_metric_dictionary,
    run_data_audit,
    run_section_drilldown,
    run_selection_chat,
)
from deep_research.web.contracts import (
    ApplyPatchesRequest,
    AuditPreviewRequest,
    LoadDemoPackRequest,
    SectionDrilldownRequest,
    SelectionChatRequest,
    WhatIfRequest,
)

router = APIRouter(tags=["domain"])

_SECTION_SPLIT_RE = re.compile(r"(?m)^##\s+(.+?)\s*$")


def _replace_markdown_section(full_markdown: str, section_title: str, revised_section: str) -> str:
    """Replace the matching `## ...` section cleanly inside a Markdown report."""
    matches = list(_SECTION_SPLIT_RE.finditer(full_markdown))
    target_norm = section_title.strip()
    clean_revised = revised_section.strip()
    if not clean_revised.startswith("## "):
        clean_revised = f"## {target_norm}\n\n{clean_revised}"

    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        if heading == target_norm or target_norm in heading or heading in target_norm:
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_markdown)
            before = full_markdown[:start].rstrip()
            after = full_markdown[end:].lstrip()
            parts = [p for p in (before, clean_revised, after) if p]
            return "\n\n".join(parts) + "\n"

    # If heading not matched verbatim, append cleanly as a new addendum section
    return f"{full_markdown.rstrip()}\n\n{clean_revised}\n"


@router.get("/api/domain/metrics")
def get_metric_dictionary(domain_id: str = "saas_ops"):
    try:
        mdict = load_metric_dictionary(domain_id)
        return mdict.model_dump()
    except FileNotFoundError as exc:
        raise HTTPException(404, f"未找到领域口径字典：{domain_id}") from exc


@router.post("/api/domain/load-demo-pack")
async def load_demo_pack(body: LoadDemoPackRequest, request: Request):
    project_root: Path = request.app.state.project_root
    domain_dir = (project_root / "data" / "domains" / body.domain_id).resolve()
    if not domain_dir.is_dir():
        raise HTTPException(404, f"示例企业包目录不存在：{body.domain_id}")

    source_paths: list[Path] = []
    if body.source_mode == "sqlite":
        db_file = domain_dir / "nebula_cloud.db"
        if not db_file.is_file():
            raise HTTPException(404, "未找到只读 SQLite 示例数据库 nebula_cloud.db")
        source_paths.append(db_file)
    else:
        tables_dir = domain_dir / "tables"
        csv_files = sorted(tables_dir.glob("*.csv"))
        if not csv_files:
            raise HTTPException(404, "未找到示例多表 CSV 目录")
        source_paths.extend(csv_files)

    if body.include_docs:
        docs_dir = domain_dir / "docs"
        if docs_dir.is_dir():
            source_paths.extend(sorted(docs_dir.glob("*.md")))

    runs_service = request.app.state.runs
    imported_files: list[dict[str, Any]] = []
    for path in source_paths:
        raw_bytes = path.read_bytes()
        offset = 0

        async def _reader(size: int, _data: bytes = raw_bytes) -> bytes:
            nonlocal offset
            if offset >= len(_data):
                return b""
            chunk = _data[offset : offset + size]
            offset += len(chunk)
            return chunk

        item = await runs_service.upload_library_file(path.name, _reader)
        imported_files.append(item)

    mdict = load_metric_dictionary(body.domain_id)
    tabular = [p for p in source_paths if p.suffix.lower() in {".db", ".sqlite", ".csv"}]
    store = EnterpriseDataStore.from_file_paths(tabular, metrics=mdict)
    audit = run_data_audit(store)

    return {
        "domain_id": body.domain_id,
        "company": mdict.company_default,
        "default_quarter": mdict.default_analysis_quarter,
        "source_mode": body.source_mode,
        "file_ids": [f["file_id"] for f in imported_files],
        "files": imported_files,
        "audit": audit.model_dump(),
    }


@router.post("/api/domain/audit-preview")
def audit_preview(body: AuditPreviewRequest, request: Request):
    runs_service = request.app.state.runs
    paths: list[Path] = []
    for fid in body.file_ids:
        item = runs_service.repository.get_file(fid)
        if item is None:
            continue
        p = Path(item["path"])
        if p.is_file() and p.suffix.lower() in {".db", ".sqlite", ".sqlite3", ".csv"}:
            paths.append(p)
    if not paths:
        raise HTTPException(400, "所选资料中未包含可体检的 CSV 表或 SQLite 数据库")
    mdict = load_metric_dictionary(body.domain_id)
    store = EnterpriseDataStore.from_file_paths(paths, metrics=mdict)
    audit = run_data_audit(store)
    return audit.model_dump()


@router.post("/api/runs/{run_id}/what-if")
def simulate_what_if(run_id: str, body: WhatIfRequest, request: Request):
    runs_service = request.app.state.runs
    try:
        snap_data = runs_service.snapshot(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    raw_ops = snap_data.get("ops_snapshot")
    if not raw_ops:
        raise HTTPException(409, "当前任务不包含企业经营分析快照，无法执行 What-If 推演")

    snapshot = OpsAnalysisSnapshot.model_validate(raw_ops)
    sim = WhatIfSimulator(snapshot)

    results = []
    try:
        results.append(
            sim.simulate_outsource_cap(
                region=body.outsource_region,
                target_outsource_ratio=body.target_outsource_ratio,
            )
        )
        results.append(sim.simulate_ka_retention(retain_count=body.retain_ka_count))
        results.append(
            sim.simulate_discount_floor(
                region=body.discount_region,
                target_discount_rate=body.target_discount_rate,
            )
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    total_gp = round(sum(r.incremental_gp_wan for r in results), 2)
    total_arr = round(sum(r.incremental_arr_wan for r in results), 2)
    comp_rev = snapshot.get_kpi("revenue").actual
    comp_gp = snapshot.get_kpi("gross_profit").actual
    comp_gm = snapshot.get_kpi("gross_margin").actual
    combined_new_gm = round((comp_gp + total_gp) / comp_rev, 4) if comp_rev else comp_gm

    return {
        "run_id": run_id,
        "scenarios": [r.model_dump() for r in results],
        "combined": {
            "total_incremental_gp_wan": total_gp,
            "total_incremental_arr_wan": total_arr,
            "baseline_company_gm": comp_gm,
            "projected_company_gm": combined_new_gm,
            "projected_gm_uplift_pct": round(combined_new_gm - comp_gm, 4),
        },
    }


@router.post("/api/runs/{run_id}/drilldown")
def section_drilldown(run_id: str, body: SectionDrilldownRequest, request: Request):
    runs_service = request.app.state.runs
    try:
        snap_data = runs_service.snapshot(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    raw_ops = snap_data.get("ops_snapshot")
    if not raw_ops:
        raise HTTPException(409, "当前任务不包含企业经营分析快照，无法执行局部数据穿透")

    snapshot = OpsAnalysisSnapshot.model_validate(raw_ops)
    attached = runs_service.repository.files(run_id)
    file_metas = [runs_service.uploads.to_file_meta(item) for item in attached]
    tabular_paths = [
        Path(item["path"])
        for item in attached
        if Path(item["path"]).is_file()
        and Path(item["path"]).suffix.lower() in {".db", ".sqlite", ".sqlite3", ".csv"}
    ]
    if not tabular_paths:
        raise HTTPException(409, "当前任务未关联可用的底层数据表或只读数据库")

    domain_id = (snap_data.get("options") or {}).get("domain_id") or "saas_ops"
    mdict = load_metric_dictionary(domain_id)
    store = EnterpriseDataStore.from_file_paths(tabular_paths, metrics=mdict)

    services = getattr(request.app.state, "services", None)
    result = run_section_drilldown(
        store=store,
        snapshot=snapshot,
        section_title=body.section_title,
        section_content=body.section_content,
        question=body.question,
        services=services,
        uploaded_files=file_metas,
        offline_note=body.offline_note,
        rewrite_section=body.rewrite_section,
    )

    updated_report_view: str | None = None
    if body.rewrite_section and result.revised_section_markdown:
        current_raw = request.app.state.reports._raw_report(run_id)
        updated_raw = _replace_markdown_section(
            current_raw, body.section_title, result.revised_section_markdown
        )
        runs_service.repository.save_report_override(run_id, updated_raw)
        updated_report_view = request.app.state.reports.markdown_for_view(run_id)

    payload = result.model_dump()
    payload["updated_report_markdown"] = updated_report_view
    return payload


@router.post("/api/runs/{run_id}/selection-chat")
def selection_chat(run_id: str, body: SelectionChatRequest, request: Request):
    """Selection-anchored side chat: multi-selection Q&A, on-demand web search, and surgical Diff preview.

    Available in BOTH `general` deep research mode (EvidenceNotes + RAG docs + CSVs + live Web search)
    and `biz_ops` mode (adds deterministic EnterpriseDataStore table penetration & OpsAnalysisSnapshot).
    """
    runs_service = request.app.state.runs
    try:
        snap_data = runs_service.snapshot(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    raw_ops = snap_data.get("ops_snapshot")
    snapshot = OpsAnalysisSnapshot.model_validate(raw_ops) if raw_ops else None

    attached = runs_service.repository.files(run_id)
    file_metas = [runs_service.uploads.to_file_meta(item) for item in attached]
    store = None
    if snapshot is not None:
        tabular_paths = [
            Path(item["path"])
            for item in attached
            if Path(item["path"]).is_file()
            and Path(item["path"]).suffix.lower() in {".db", ".sqlite", ".sqlite3", ".csv"}
        ]
        if tabular_paths:
            domain_id = (snap_data.get("options") or {}).get("domain_id") or "saas_ops"
            mdict = load_metric_dictionary(domain_id)
            store = EnterpriseDataStore.from_file_paths(tabular_paths, metrics=mdict)

    notes = [
        EvidenceNote.model_validate(n) for n in (snap_data.get("research_notes") or [])
    ]
    current_raw = request.app.state.reports._raw_report(run_id)
    anchors = [
        SelectionAnchor(
            id=s.id,
            selected_text=s.selected_text,
            prefix=s.prefix,
            suffix=s.suffix,
            section_title=s.section_title,
        )
        for s in body.selections
    ]
    services = getattr(request.app.state, "services", None)
    result = run_selection_chat(
        report_markdown=current_raw,
        selections=anchors,
        instruction=body.instruction,
        mode=body.mode,
        history=[m.model_dump() for m in body.history],
        store=store,
        snapshot=snapshot,
        notes=notes,
        uploaded_files=file_metas,
        services=services,
        offline_note=body.offline_note,
        allow_web_search=body.allow_web_search,
    )
    payload = result.model_dump()
    payload["undo_depth"] = runs_service.repository.report_history_count(run_id)
    return payload


@router.post("/api/runs/{run_id}/apply-patches")
def apply_report_patches(run_id: str, body: ApplyPatchesRequest, request: Request):
    """Apply confirmed surgical localized patches ONLY to matched spans and record undo history."""
    runs_service = request.app.state.runs
    try:
        runs_service.require(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    current_raw = request.app.state.reports._raw_report(run_id)
    updated_raw, applied_count = apply_surgical_patches(
        current_raw, [p.model_dump() for p in body.patches]
    )
    if applied_count == 0:
        raise HTTPException(409, "未能在当前报告正文中精确定位到待修改片段，可能正文已变化，请重新划选后再试")

    undo_depth = runs_service.repository.push_report_history(run_id, current_raw)
    runs_service.repository.save_report_override(run_id, updated_raw)
    updated_view = request.app.state.reports.markdown_for_view(run_id)
    return {
        "applied_count": applied_count,
        "updated_report_markdown": updated_view,
        "undo_depth": undo_depth,
    }


@router.post("/api/runs/{run_id}/undo-report")
def undo_report_edit(run_id: str, request: Request):
    """Restore the previous report version before the latest localized surgical edit."""
    runs_service = request.app.state.runs
    try:
        runs_service.require(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    previous_raw, remaining = runs_service.repository.pop_report_history(run_id)
    if previous_raw is None:
        raise HTTPException(409, "当前没有可撤销的局部修订记录")

    runs_service.repository.save_report_override(run_id, previous_raw)
    updated_view = request.app.state.reports.markdown_for_view(run_id)
    return {
        "updated_report_markdown": updated_view,
        "undo_depth": remaining,
    }
