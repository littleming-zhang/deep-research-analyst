"""Rendered report, registered charts, PPT skill studio, and export downloads."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

from deep_research.web.contracts import PptExportRequest

router = APIRouter(tags=["reports"])


def require_report(run_id: str, request: Request) -> None:
    try:
        row = request.app.state.runs.require(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    if row["status"] != "completed":
        raise HTTPException(409, "报告尚未完成")


@router.get("/api/runs/{run_id}/report")
def get_report(run_id: str, request: Request):
    require_report(run_id, request)
    return {"markdown": request.app.state.reports.markdown_for_view(run_id)}


@router.get("/api/runs/{run_id}/assets/{asset_id}")
def get_asset(run_id: str, asset_id: str, request: Request):
    require_report(run_id, request)
    try:
        return FileResponse(request.app.state.reports.asset(run_id, asset_id))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.get("/api/ppt/skills")
def list_ppt_skills_and_templates(request: Request):
    reports = request.app.state.reports
    return {
        "skills": reports.list_ppt_skills(),
        "templates": [t.model_dump() for t in reports.ppt_templates.list_templates()],
    }


@router.post("/api/ppt/templates")
async def upload_ppt_template(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    name: Annotated[str, Form()] = "",
):
    content = await file.read()
    try:
        meta = request.app.state.reports.ppt_templates.save_template(
            file.filename or "custom_master.pptx",
            content,
            display_name=name,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return meta.model_dump()


@router.delete("/api/ppt/templates/{template_id}")
def delete_ppt_template(template_id: str, request: Request):
    deleted = request.app.state.reports.ppt_templates.delete_template(template_id)
    if not deleted:
        raise HTTPException(404, "模板不存在")
    return {"deleted": True, "template_id": template_id}


@router.post("/api/runs/{run_id}/ppt/preview")
def preview_ppt_deck(run_id: str, body: PptExportRequest, request: Request):
    require_report(run_id, request)
    services = getattr(request.app.state, "services", None)
    llm = getattr(services, "strong_llm", None) if services is not None else None
    return request.app.state.reports.ppt_preview(
        run_id,
        skill_id=body.skill_id,
        custom_prompt=body.custom_prompt,
        slide_count=body.slide_count,
        llm=llm,
    )


@router.post("/api/runs/{run_id}/export/pptx")
def export_report_pptx_post(run_id: str, body: PptExportRequest, request: Request):
    require_report(run_id, request)
    services = getattr(request.app.state, "services", None)
    llm = getattr(services, "strong_llm", None) if services is not None else None
    try:
        content = request.app.state.reports.pptx(
            run_id,
            skill_id=body.skill_id,
            custom_prompt=body.custom_prompt,
            template_id=body.template_id,
            slide_count=body.slide_count,
            deck_override=body.deck_override,
            llm=llm,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(
        content,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": f'attachment; filename="{run_id}_slides.pptx"'},
    )


@router.get("/api/runs/{run_id}/export/{format}")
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
    if format == "docx":
        return Response(
            reports.docx(run_id),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_report.docx"'},
        )
    if format == "pptx":
        services = getattr(request.app.state, "services", None)
        llm = getattr(services, "strong_llm", None) if services is not None else None
        return Response(
            reports.pptx(run_id, llm=llm),
            media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_slides.pptx"'},
        )
    if format == "excel":
        try:
            content = reports.excel_workpaper(run_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return Response(
            content,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_workpaper.xlsx"'},
        )
    raise HTTPException(404, "不支持的导出格式")
