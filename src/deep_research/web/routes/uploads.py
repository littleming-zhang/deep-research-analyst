"""Run-scoped file upload, library reuse attachment, and detachment endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from deep_research.web.contracts import AttachFilesRequest

router = APIRouter(prefix="/api/runs", tags=["uploads"])


@router.post("/{run_id}/files", status_code=201)
async def upload_file(run_id: str, request: Request, file: Annotated[UploadFile, File()]):
    try:
        return await request.app.state.runs.add_file(run_id, file.filename or "", file.read)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        await file.close()


@router.post("/{run_id}/files/attach")
def attach_files(run_id: str, body: AttachFilesRequest, request: Request):
    try:
        return request.app.state.runs.attach_files(run_id, body.file_ids)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.delete("/{run_id}/files/{file_id}", status_code=204)
def delete_file(run_id: str, file_id: str, request: Request):
    try:
        request.app.state.runs.remove_file(run_id, file_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
