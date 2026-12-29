"""Batch run REST + SSE endpoints."""

from __future__ import annotations

import asyncio
import functools
import json
import queue
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from ..schemas import BatchRunRequest, ReclassRunRequest
from ..services import batch_service

router = APIRouter(prefix="/api/batch", tags=["batch"])


@router.post("/runs")
def create_run(payload: BatchRunRequest) -> Dict[str, Any]:
    try:
        job = batch_service.start_batch(payload.model_dump(), payload.images)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"run": job.snapshot()}


@router.post("/runs/reclass")
def create_reclass_run(payload: ReclassRunRequest) -> Dict[str, Any]:
    try:
        job = batch_service.start_reclass_batch(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"run": job.snapshot()}


@router.get("/runs")
def list_runs() -> Dict[str, Any]:
    return {"runs": batch_service.list_runs()}


@router.get("/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    summary = batch_service.run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return summary


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str) -> Dict[str, Any]:
    return batch_service.cancel_batch(run_id)


@router.get("/runs/{run_id}/events")
async def run_events(run_id: str):
    job = batch_service.get_job(run_id)
    if job is None:
        summary = batch_service.run_summary(run_id)
        if summary is None:
            raise HTTPException(status_code=404, detail="Run not found.")

        async def once():
            yield f"data: {json.dumps(summary)}\n\n"

        return StreamingResponse(
            once(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def gen():
        q = job.subscribe()
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    snap = await loop.run_in_executor(
                        None, functools.partial(q.get, True, 15)
                    )
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(snap)}\n\n"
                if snap.get("status") in ("done", "cancelled", "error"):
                    break
        finally:
            job.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/runs/{run_id}/images/{stem}")
def image_detail(
    run_id: str,
    stem: str,
    round: str = Query("best", alias="round"),
) -> Dict[str, Any]:
    summary = batch_service.run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    if stem not in (summary.get("stems") or []):
        raise HTTPException(status_code=404, detail="Image not part of this run.")
    detail = batch_service.image_detail(run_id, stem, round_selector=round)
    if detail is None:
        raise HTTPException(status_code=404, detail="Image data unavailable.")
    return detail


@router.get("/runs/{run_id}/images/{stem}/source")
def image_source(
    run_id: str,
    stem: str,
    grid: bool = False,
    round: str = Query("best", alias="round"),
    max_edge: int | None = Query(None, ge=64, le=1600),
):
    summary = batch_service.run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    if stem not in (summary.get("stems") or []):
        raise HTTPException(status_code=404, detail="Image not part of this run.")
    data = batch_service.image_bytes(
        run_id, stem, grid=grid, round_selector=round, max_edge=max_edge
    )
    if data is None:
        raise HTTPException(status_code=404, detail="Image data unavailable.")
    terminal = summary.get("status") in ("done", "error", "cancelled")
    cache = "private, max-age=3600" if terminal else "private, max-age=30"
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": cache},
    )


@router.get("/runs/{run_id}/boxes")
def image_boxes(run_id: str) -> Dict[str, Any]:
    summary = batch_service.run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    boxes = batch_service.run_boxes(run_id)
    if boxes is None:
        raise HTTPException(status_code=404, detail="Run boxes unavailable.")
    return {"boxes": boxes}


@router.get("/runs/{run_id}/download")
def download_run(run_id: str):
    zip_path = batch_service.zip_path_for(run_id)
    if zip_path is None:
        raise HTTPException(status_code=404, detail="No ZIP archive for this run.")
    summary = batch_service.run_summary(run_id) or {}
    filename = (
        f"labels_{run_id}.zip"
        if summary.get("task") == "reclassification"
        else f"batch_{run_id}.zip"
    )
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=filename,
    )


@router.get("/runs/{run_id}/logs")
def run_logs(run_id: str) -> JSONResponse:
    summary = batch_service.run_summary(run_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return JSONResponse({"logs": summary.get("logs") or ""})
