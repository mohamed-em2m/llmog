"""Real-time webcam WebSocket + video sampling endpoints."""

from __future__ import annotations

import asyncio
import io
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image

from .. import config, security, settings_store
from ..services import media, paths

router = APIRouter(tags=["realtime"])

_VIDEO_LOCK = threading.RLock()
_VIDEO_JOBS: Dict[str, "VideoJob"] = {}


def _prep_kwargs(prep: Dict[str, Any]) -> Dict[str, Any]:
    from ..services.batch_service import _prep_kwargs as _pk

    return _pk(prep)


def _realtime_kwargs(
    frame: np.ndarray, cfg: Dict[str, Any], session: Any
) -> Dict[str, Any]:
    endpoint = settings_store.endpoint_config()
    prep = cfg.get("preprocessing") or {}
    kwargs: Dict[str, Any] = {
        "frame": frame,
        "categories_str": cfg.get("categories", ""),
        "category_definitions": cfg.get("definitions", ""),
        "category_strategy": cfg.get("strategy", "free"),
        "server_port": endpoint.get("local_port", 8080),
        "use_external_api": endpoint.get("use_external_api", False),
        "ext_api_url": endpoint.get("ext_api_url", ""),
        "ext_api_key": endpoint.get("ext_api_key", ""),
        "ext_model_name": endpoint.get("ext_model_name", ""),
        "motion_gate_enabled": bool(cfg.get("motion_gate", True)),
        "motion_sensitivity_pct": float(cfg.get("motion_sensitivity", 1.5) or 1.5),
        "stale_refresh_seconds": float(cfg.get("stale_refresh", 3.0) or 3.0),
        "tracker_algorithm": cfg.get("tracker", "CSRT (TrackerCSRT)"),
        "session": session,
        "detector_temp": float(cfg.get("detector_temp", 0.9) or 0.9),
        "stream_mode": "Webcam Stream",
        "same_window_on": bool(cfg.get("same_window", False)),
        "decision_config": endpoint if endpoint.get("use_decision_model") else None,
    }
    kwargs.update(_prep_kwargs(prep))
    return kwargs


def _decode_frame(data: bytes) -> Optional[np.ndarray]:
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        return np.asarray(image)
    except Exception:
        return None


@router.websocket("/api/realtime/stream")
async def realtime_stream(websocket: WebSocket) -> None:
    if not security.websocket_authorized(websocket):
        await websocket.close(code=4401)
        return
    await websocket.accept()

    from interface.realtime.handlers import process_single_frame
    from interface.realtime.state import new_session_detector
    from interface.viewer_utils import realtime_boxes_to_annotations

    cfg: Dict[str, Any] = {}
    session = new_session_detector()
    session_ref = session
    last_config_error: Optional[str] = None
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except Exception:
                    continue
                if payload.get("type") == "config":
                    cfg = payload.get("config") or payload
                elif payload.get("type") == "reset":
                    session.executor.shutdown(wait=False)
                    session = new_session_detector()
                    session_ref = session
                continue
            data = message.get("bytes")
            if not data:
                continue
            frame = _decode_frame(data)
            if frame is None:
                await websocket.send_json({"type": "error", "detail": "Bad frame"})
                continue
            endpoint = settings_store.endpoint_config()
            decision_config = endpoint if endpoint.get("use_decision_model") else None
            if decision_config:
                from interface.realtime.handlers import (
                    validate_decision_realtime_request,
                )

                config_error = validate_decision_realtime_request(
                    cfg.get("strategy", "free"),
                    cfg.get("categories", ""),
                    decision_config,
                )
                if config_error:
                    if config_error != last_config_error:
                        await websocket.send_json(
                            {"type": "error", "detail": config_error}
                        )
                        last_config_error = config_error
                    continue
                last_config_error = None
            try:
                result = await asyncio.to_thread(
                    process_single_frame, **(_realtime_kwargs(frame, cfg, session_ref))
                )
            except Exception as exc:  # pragma: no cover - defensive
                await websocket.send_json({"type": "error", "detail": str(exc)})
                continue
            _viewer, boxes_json, hud, session_ref = result
            boxes = (boxes_json or {}).get("boxes") or []
            try:
                annotations = realtime_boxes_to_annotations(boxes)
            except Exception:
                annotations = []
            await websocket.send_json(
                {
                    "type": "result",
                    "boxes": boxes,
                    "annotations": annotations,
                    "frame_w": (boxes_json or {}).get("frame_w", frame.shape[1]),
                    "frame_h": (boxes_json or {}).get("frame_h", frame.shape[0]),
                    "hud": hud,
                }
            )
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        try:
            session_ref.executor.shutdown(wait=False)
        except Exception:
            pass


# ── Video sampling ────────────────────────────────────────────────────────
@dataclass
class VideoJob:
    id: str
    folder: Any
    status: str = "queued"
    message: str = "Queued."
    progress: float = 0.0
    frames: List[str] = field(default_factory=list)
    last_image: Optional[str] = None
    last_annotations: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    subscribers: List["queue.Queue[Dict[str, Any]]"] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "id": self.id,
                "status": self.status,
                "message": self.message,
                "progress": self.progress,
                "frame_count": len(self.frames),
                "frames": [
                    f"/api/realtime/video/{self.id}/frames/{i}"
                    for i in range(len(self.frames))
                ],
                "last_image": (
                    f"/api/realtime/video/{self.id}/last-image"
                    if self.last_image
                    else None
                ),
                "last_annotations": self.last_annotations,
                "error": self.error,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
            }

    def broadcast(self) -> None:
        snap = self.snapshot()
        with self.lock:
            subscribers = list(self.subscribers)
        for q in subscribers:
            try:
                q.put_nowait(snap)
            except queue.Full:
                pass

    def update(self, progress: float, message: str | None = None) -> None:
        with self.lock:
            self.progress = max(0.0, min(1.0, float(progress or 0)))
            if message:
                self.message = message
        self.broadcast()

    def subscribe(self) -> "queue.Queue[Dict[str, Any]]":
        q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=50)
        with self.lock:
            self.subscribers.append(q)
            q.put_nowait(self.snapshot())
        return q

    def unsubscribe(self, q: "queue.Queue[Dict[str, Any]]") -> None:
        with self.lock:
            try:
                self.subscribers.remove(q)
            except ValueError:
                pass


def _run_video_job(job: VideoJob, video_path: str, cfg: Dict[str, Any]) -> None:
    from interface.realtime.handlers import process_video_frames

    endpoint = settings_store.endpoint_config()
    prep = cfg.get("preprocessing") or {}

    def progress(value: float, desc: str | None = None) -> None:
        job.update(value, desc or f"Processing frame… {int(value * 100)}%")

    try:
        job.status = "running"
        job.message = "Sampling video…"
        job.broadcast()
        kwargs: Dict[str, Any] = {
            "video_path": video_path,
            "sample_interval": float(cfg.get("sampling_interval", 1.0) or 1.0),
            "categories_str": cfg.get("categories", ""),
            "category_definitions": cfg.get("definitions", ""),
            "category_strategy": cfg.get("strategy", "free"),
            "server_port": endpoint.get("local_port", 8080),
            "use_external_api": endpoint.get("use_external_api", False),
            "ext_api_url": endpoint.get("ext_api_url", ""),
            "ext_api_key": endpoint.get("ext_api_key", ""),
            "ext_model_name": endpoint.get("ext_model_name", ""),
            "detector_temp": float(cfg.get("detector_temp", 0.9) or 0.9),
            "tracker_algorithm": cfg.get("tracker", "ByteTrack"),
            "progress": progress,
            "decision_config": endpoint if endpoint.get("use_decision_model") else None,
        }
        kwargs.update(_prep_kwargs(prep))
        gallery, last_payload, status = process_video_frames(**kwargs)

        frames_dir = job.folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frames: List[str] = []
        for idx, frame in enumerate(gallery or []):
            data = media.numpy_rgb_to_jpeg(frame, max_edge=960, quality=84)
            name = f"frame_{idx:03d}.jpg"
            (frames_dir / name).write_bytes(data)
            frames.append(name)

        last_image = None
        last_annotations: List[Dict[str, Any]] = []
        if last_payload is not None:
            try:
                image_np, annotations = last_payload
                last_annotations = annotations or []
                last_bytes = media.numpy_rgb_to_jpeg(
                    image_np, max_edge=1280, quality=86
                )
                (job.folder / "last.jpg").write_bytes(last_bytes)
                last_image = "last.jpg"
            except Exception:
                last_image = None

        with job.lock:
            job.frames = frames
            job.last_image = last_image
            job.last_annotations = last_annotations
            job.progress = 1.0
            job.status = "done"
            job.message = status or "Video processed."
            job.finished_at = time.time()
        job.broadcast()
    except Exception as exc:  # pragma: no cover - defensive
        with job.lock:
            job.status = "error"
            job.error = str(exc)
            job.message = f"Video processing failed: {exc}"
            job.finished_at = time.time()
        job.broadcast()
    finally:
        try:
            (job.folder / "input.upload").unlink(missing_ok=True)
        except Exception:
            pass


@router.post("/api/realtime/video")
async def start_video(
    file: UploadFile = File(...), config_json: str = Form("{}")
) -> Dict[str, Any]:
    try:
        cfg = json.loads(config_json or "{}")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid config JSON.")
    endpoint = settings_store.endpoint_config()
    if endpoint.get("use_decision_model"):
        from interface.realtime.handlers import validate_decision_realtime_request

        config_error = validate_decision_realtime_request(
            cfg.get("strategy", "free"),
            cfg.get("categories", ""),
            endpoint,
        )
        if config_error:
            raise HTTPException(status_code=400, detail=config_error)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty video file.")
    if len(data) > config.MAX_UPLOAD_BYTES * 8:
        raise HTTPException(status_code=413, detail="Video file is too large.")
    folder = paths.new_video_job_dir()
    video_path = folder / "input.upload"
    video_path.write_bytes(data)
    job = VideoJob(id=folder.name, folder=folder)
    with _VIDEO_LOCK:
        _VIDEO_JOBS[job.id] = job
    threading.Thread(
        target=_run_video_job, args=(job, str(video_path), cfg), daemon=True
    ).start()
    return {"job": job.snapshot()}


@router.get("/api/realtime/video/{job_id}")
def video_status(job_id: str) -> Dict[str, Any]:
    job = _VIDEO_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video job not found.")
    return job.snapshot()


@router.get("/api/realtime/video/{job_id}/events")
async def video_events(job_id: str):
    job = _VIDEO_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video job not found.")

    async def gen():
        q = job.subscribe()
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    snap = await loop.run_in_executor(
                        None, __import__("functools").partial(q.get, True, 15)
                    )
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(snap)}\n\n"
                if snap.get("status") in ("done", "error"):
                    break
        finally:
            job.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/realtime/video/{job_id}/frames/{index}")
def video_frame(job_id: str, index: int):
    job = _VIDEO_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video job not found.")
    with job.lock:
        if index < 0 or index >= len(job.frames):
            raise HTTPException(status_code=404, detail="Frame not found.")
        name = job.frames[index]
    path = job.folder / "frames" / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Frame not found.")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/api/realtime/video/{job_id}/last-image")
def video_last_image(job_id: str):
    job = _VIDEO_JOBS.get(job_id)
    if job is None or not job.last_image:
        raise HTTPException(status_code=404, detail="No last frame.")
    path = job.folder / job.last_image
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No last frame.")
    return FileResponse(path, media_type="image/jpeg")
