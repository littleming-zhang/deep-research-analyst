"""Run creation, progress, and human review endpoints."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from deep_research.web.contracts import CreateRunRequest, ResumeRequest, RetryRunRequest

router = APIRouter(prefix="/api/runs", tags=["runs"])


def service(request: Request):
    return request.app.state.runs


def handle_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=404 if isinstance(exc, KeyError) else 409, detail=str(exc))


@router.get("")
def list_runs(request: Request):
    return service(request).list()


@router.post("", status_code=201)
def create_run(body: CreateRunRequest, request: Request):
    return service(request).create(body.query, options=body.options)


@router.get("/{run_id}")
def get_run(run_id: str, request: Request):
    try:
        return service(request).snapshot(run_id)
    except KeyError as exc:
        raise handle_error(exc) from exc


@router.get("/{run_id}/metrics")
def get_run_metrics(run_id: str, request: Request):
    try:
        return service(request).metrics(run_id)
    except KeyError as exc:
        raise handle_error(exc) from exc


@router.patch("/{run_id}")
def update_run(run_id: str, body: CreateRunRequest, request: Request):
    try:
        return service(request).update_query(run_id, body.query, options=body.options)
    except (KeyError, ValueError) as exc:
        raise handle_error(exc) from exc


@router.delete("/{run_id}", status_code=204)
def delete_run(run_id: str, request: Request):
    try:
        service(request).delete(run_id)
    except (KeyError, ValueError) as exc:
        raise handle_error(exc) from exc


@router.post("/{run_id}/cancel")
def cancel_run(run_id: str, request: Request):
    try:
        return service(request).cancel(run_id)
    except (KeyError, ValueError) as exc:
        raise handle_error(exc) from exc


@router.post("/{run_id}/retry", status_code=201)
def retry_run(run_id: str, request: Request, body: RetryRunRequest | None = None):
    try:
        auto_start = body.auto_start if body is not None else True
        return service(request).retry(run_id, auto_start=auto_start)
    except (KeyError, ValueError) as exc:
        raise handle_error(exc) from exc


@router.post("/{run_id}/start", status_code=202)
def start_run(run_id: str, request: Request):
    try:
        service(request).start(run_id)
        return {"run_id": run_id, "status": "queued"}
    except (KeyError, ValueError) as exc:
        raise handle_error(exc) from exc


@router.post("/{run_id}/resume", status_code=202)
def resume_run(run_id: str, body: ResumeRequest, request: Request):
    try:
        service(request).resume(run_id, body)
        return {"run_id": run_id, "status": "queued"}
    except (KeyError, ValueError) as exc:
        raise handle_error(exc) from exc


@router.get("/{run_id}/events")
async def stream_events(run_id: str, request: Request, after: int = 0):
    runs = service(request)
    try:
        runs.require(run_id)
    except KeyError as exc:
        raise handle_error(exc) from exc
    last_id = request.headers.get("last-event-id")
    if last_id and last_id.isdecimal():
        after = max(after, int(last_id))

    async def generate():
        cursor = after
        idle = 0
        while not await request.is_disconnected():
            batch = runs.events.after(run_id, cursor)
            for item in batch:
                cursor = item["seq"]
                data = json.dumps(
                    {
                        "seq": cursor,
                        "event": item["event"],
                        "payload": item["payload"],
                    },
                    ensure_ascii=False,
                )
                yield f"id: {cursor}\ndata: {data}\n\n"
            try:
                current_status = runs.require(run_id)["status"]
            except KeyError:
                break
            if current_status in {"completed", "failed", "cancelled"} and not batch:
                break
            idle += 1
            if idle % 20 == 0:
                yield ": keepalive\n\n"
            await asyncio.sleep(0.75)

    return StreamingResponse(
        generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )
