"""Local VLM server lifecycle endpoints.

Delegates to the existing ``interface.tab_server`` wrappers so process
management behaves exactly like the Gradio console.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from ..schemas import ServerStartRequest

router = APIRouter(prefix="/api/server", tags=["server"])

_LOCK = threading.RLock()
_STATE: Dict[str, Any] = {
    "phase": "idle",
    "starting": False,
    "messages": [],
    "error": None,
    "updated_at": time.time(),
}
_SUBSCRIBERS: List["queue.Queue[Dict[str, Any]]"] = []


def _snapshot() -> Dict[str, Any]:
    with _LOCK:
        return {
            "phase": _STATE["phase"],
            "starting": _STATE["starting"],
            "messages": list(_STATE["messages"])[-40:],
            "error": _STATE["error"],
            "updated_at": _STATE["updated_at"],
        }


def _publish(
    phase: str,
    *,
    starting: Optional[bool] = None,
    error: str | None = None,
    message: str | None = None,
) -> None:
    with _LOCK:
        _STATE["phase"] = phase
        if starting is not None:
            _STATE["starting"] = starting
        if error is not None:
            _STATE["error"] = error
        if message:
            _STATE["messages"].append({"ts": time.time(), "text": message})
            _STATE["messages"] = _STATE["messages"][-80:]
        _STATE["updated_at"] = time.time()
        subscribers = list(_SUBSCRIBERS)
    snap = _snapshot()
    for q in subscribers:
        try:
            q.put_nowait(snap)
        except queue.Full:
            pass


def _manager_status() -> Dict[str, Any]:
    from interface.state import state as app_state

    with app_state.server_lock:
        mgr = app_state.server_manager
        if mgr is None:
            return {
                "running": False,
                "healthy": False,
                "pid": None,
                "port": None,
                "host": None,
                "url": None,
                "model": None,
                "uptime_s": 0,
                "health_latency_ms": None,
                "log_lines": 0,
            }
        details: Dict[str, Any] = {}
        try:
            details = (
                mgr.get_detailed_status() if hasattr(mgr, "get_detailed_status") else {}
            ) or {}
        except Exception:
            details = {}
        try:
            healthy = bool(mgr.is_healthy())
        except Exception:
            healthy = False
        pid = details.get("pid")
        if pid is None and getattr(mgr, "process", None) is not None:
            proc = mgr.process
            pid = proc.pid if proc.poll() is None else None
        return {
            "running": pid is not None,
            "healthy": healthy,
            "pid": pid,
            "port": details.get("port", getattr(mgr, "port", None)),
            "host": details.get("host", getattr(mgr, "host", None)),
            "url": details.get("url", None),
            "model": details.get("model", getattr(mgr, "model", None)),
            "uptime_s": details.get("uptime_s", 0),
            "health_latency_ms": details.get("health_latency_ms"),
            "log_lines": details.get("log_lines", 0),
        }


def _start_worker(req: ServerStartRequest) -> None:
    from interface.tab_server import start_server_wrapper

    try:
        _publish("starting", starting=True, error=None, message="Starting server…")
        for message, _badge in start_server_wrapper(
            req.model,
            req.port,
            req.host,
            req.thinking,
            req.mtp,
            req.ctx_size,
            req.gpu_layers,
            req.kv_cache,
            req.image_min_tokens,
            req.image_max_tokens,
            req.parallel_slots,
            req.batch_size,
            req.ubatch_size,
            req.disable_log,
            req.backend,
            req.vllm_tp,
            req.vllm_gpu_util,
            req.vllm_max_seq,
        ):
            _publish("starting", starting=True, message=str(message))
        status = _manager_status()
        if status.get("healthy"):
            _publish("running", starting=False, message="Server is healthy.")
        elif status.get("running"):
            _publish(
                "starting", starting=True, message="Server process started; warming up…"
            )
        else:
            _publish("stopped", starting=False, message="Server is not running.")
    except Exception as exc:  # pragma: no cover - defensive
        _publish(
            "error", starting=False, error=str(exc), message=f"Start failed: {exc}"
        )


@router.get("/status")
def status() -> Dict[str, Any]:
    return {**(_manager_status()), "start": _snapshot()}


@router.get("/events")
def events():
    """SSE stream of start phases (used by the endpoint page)."""
    import asyncio
    import json

    from fastapi.responses import StreamingResponse

    async def gen():
        q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=50)
        with _LOCK:
            _SUBSCRIBERS.append(q)
            initial = _snapshot()
        try:
            yield f"data: {json.dumps(initial)}\n\n"
            if not initial.get("starting") and initial.get("phase") in (
                "running",
                "stopped",
                "error",
            ):
                return
            loop = asyncio.get_running_loop()
            while True:
                try:
                    snap = await loop.run_in_executor(None, q.get, True, 15)
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(snap)}\n\n"
                if not snap.get("starting") and snap.get("phase") in (
                    "running",
                    "stopped",
                    "error",
                ):
                    break
        finally:
            with _LOCK:
                try:
                    _SUBSCRIBERS.remove(q)
                except ValueError:
                    pass

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/start")
def start(req: ServerStartRequest) -> Dict[str, Any]:
    from interface.state import state as app_state

    with _LOCK:
        if _STATE["starting"]:
            return {"ok": False, "message": "Server start already in progress."}
    with app_state.server_lock:
        mgr = app_state.server_manager
        if mgr is not None:
            try:
                if mgr.is_healthy():
                    return {
                        "ok": False,
                        "message": "Server is already running and healthy.",
                    }
            except Exception:
                pass
    threading.Thread(target=_start_worker, args=(req,), daemon=True).start()
    return {"ok": True, "message": "Server start requested."}


@router.post("/stop")
def stop() -> Dict[str, Any]:
    from interface.tab_server import stop_server_wrapper

    try:
        message, _badge = stop_server_wrapper()
        _publish("stopped", starting=False, message=str(message))
        return {"ok": True, "message": message}
    except Exception as exc:
        _publish("error", error=str(exc), message=f"Stop failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Stop failed: {exc}")


@router.get("/logs")
def logs(limit: int = 4000) -> Dict[str, Any]:
    from interface.state import state as app_state

    with app_state.server_lock:
        mgr = app_state.server_manager
        if mgr is None:
            return {"logs": "", "line_count": 0, "status": _manager_status()}
        try:
            text = mgr.get_logs()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
    lines = text.splitlines()
    tail = "\n".join(lines[-max(1, limit) :])
    return {"logs": tail, "line_count": len(lines), "status": _manager_status()}


@router.delete("/logs")
def clear_logs() -> Dict[str, Any]:
    from interface.state import state as app_state

    with app_state.server_lock:
        mgr = app_state.server_manager
        if mgr is None:
            return {"ok": False, "message": "No server instance."}
        with mgr.log_lock:
            mgr.logs.clear()
            mgr.logs.append(time.strftime("[%H:%M:%S] [UI] Logs cleared by user.\n"))
    return {"ok": True, "message": "Logs cleared."}


@router.get("/logs/download", response_class=PlainTextResponse)
def download_logs() -> PlainTextResponse:
    from interface.state import state as app_state

    with app_state.server_lock:
        mgr = app_state.server_manager
        text = mgr.get_logs() if mgr is not None else "No server instance.\n"
    return PlainTextResponse(
        text or "No logs.\n",
        headers={"Content-Disposition": 'attachment; filename="llmog-server.log"'},
        media_type="text/plain",
    )
