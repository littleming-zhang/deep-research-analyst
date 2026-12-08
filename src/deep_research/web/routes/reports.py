"""Rendered report, registered charts, and export downloads."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

router = APIRouter(prefix="/api/runs", tags=["reports"])


def require_report(run_id: str, request: Request) -> None:
    try:
        row = request.app.state.runs.require(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    if row["status"] != "completed":
        raise HTTPException(409, "报告尚未完成")


@router.get("/{run_id}/report")
def get_report(run_id: str, request: Request):
    require_report(run_id, request)
    return {"markdown": request.app.state.reports.markdown_for_view(run_id)}


@router.get("/{run_id}/assets/{asset_id}")
def get_asset(run_id: str, asset_id: str, request: Request):
    require_report(run_id, request)
    try:
        return FileResponse(request.app.state.reports.asset(run_id, asset_id))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/{run_id}/export/{format}")
def export_report(run_id: str, format: str, request: Request):
    require_report(run_id, request)
    reports = request.app.state.reports
    if format == "pdf":
        return Response(
            reports.pdf(run_id),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{run_id}.pdf"'},
        )
    if format == "markdown":
        return Response(
            reports.markdown_bundle(run_id),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_markdown.zip"'},
        )
    raise HTTPException(404, "不支持的导出格式")
