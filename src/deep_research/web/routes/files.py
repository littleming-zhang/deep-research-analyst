"""Global file library endpoints (list, deduplicated upload, protected delete)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from deep_research.web.services.run_service import FileConflictError

router = APIRouter(prefix="/api/files", tags=["files"])


@router.get("")
def list_files(request: Request):
    return request.app.state.runs.list_library_files()


@router.post("", status_code=201)
async def upload_library_file(request: Request, file: Annotated[UploadFile, File()]):
    try:
        return await request.app.state.runs.upload_library_file(file.filename or "", file.read)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        await file.close()


@router.delete("/{file_id}")
def delete_library_file(
    file_id: str,
    request: Request,
    force: bool = Query(default=False),
):
    try:
        return request.app.state.runs.delete_library_file(file_id, force=force)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileConflictError as exc:
        return JSONResponse(status_code=409, content=exc.to_payload())
