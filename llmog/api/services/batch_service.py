"""Batch run orchestration for the web API.

Reuses the exact Gradio batch engine (``run_batch_detection_gui``) so pipeline
semantics, caching, cancellation and output layout stay identical. Progress is
observed through an additive ``event_callback`` and fanned out to SSE clients.
"""

from __future__ import annotations

import json
import queue
import random
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .. import config
from . import media, paths

_DISK_CACHE_LOCK = threading.Lock()
_DISK_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_DISK_CACHE_MAX = 4

_JOB_LOCK = threading.RLock()
_JOBS: "Dict[str, BatchJob]" = {}
_QUEUE: "deque[str]" = deque()
_ACTIVE_ID: Optional[str] = None


def _view_image(image: Image.Image) -> Image.Image:
    img = image.convert("RGB")
    if max(img.size) > media.MAX_VIEW_EDGE:
        img = img.copy()
        img.thumbnail(
            (media.MAX_VIEW_EDGE, media.MAX_VIEW_EDGE), Image.Resampling.LANCZOS
        )
    return img


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


@dataclass
class BatchJob:
    id: str
    request: Dict[str, Any]
    task: str = "free_annotation"
    status: str = "queued"
    batch_id: str = ""
    message: str = "Queued."
    total: int = 0
    done: int = 0
    failed: int = 0
    running: int = 0
    stems: List[str] = field(default_factory=list)
    images: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)
    class_map: Dict[str, int] = field(default_factory=dict)
    files: List[str] = field(default_factory=list)
    zip_path: Optional[str] = None
    logs: str = ""
    error: Optional[str] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    subscribers: List["queue.Queue[Dict[str, Any]]"] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    thread: Optional[threading.Thread] = None
    cancelled: bool = False
    image_paths: List[str] = field(default_factory=list, repr=False)
    label: str = ""
    source_total: int = 0
    source_truncated: bool = False

    # ── snapshot / broadcast ──────────────────────────────────────────────
    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "id": self.id,
                "batch_id": self.batch_id,
                "task": self.task,
                "status": self.status,
                "message": self.message,
                "total": self.total,
                "planned": len(self.image_paths) or self.total,
                "source_total": self.source_total,
                "source_truncated": self.source_truncated,
                "label": self.label,
                "done": self.done,
                "failed": self.failed,
                "running": self.running,
                "stems": list(self.stems),
                "images": [
                    {"stem": stem, **self.images.get(stem, {})} for stem in self.stems
                ],
                "stats": dict(self.stats),
                "class_map": dict(self.class_map),
                "files": list(self.files[:500]),
                "files_count": len(self.files),
                "zip_available": bool(self.zip_path),
                "zip_filename": (
                    f"labels_{self.id}.zip"
                    if self.task == "reclassification"
                    else f"batch_{self.id}.zip"
                ),
                "logs": self.logs[-8000:],
                "error": self.error,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "events": self.events[-60:],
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

    def subscribe(self) -> "queue.Queue[Dict[str, Any]]":
        q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=100)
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

    # ── state mutation ────────────────────────────────────────────────────
    def _touch_image(self, stem: str) -> Dict[str, Any]:
        return self.images.setdefault(
            stem,
            {
                "state": "queued",
                "rounds_done": 0,
                "score": None,
                "detail": "",
            },
        )

    def on_event(self, kind: str, payload: Dict[str, Any]) -> None:
        with self.lock:
            self.events.append({"type": kind, "ts": time.time(), **payload})
            if kind == "started":
                self.batch_id = payload.get("batch_id") or self.batch_id
                self.total = int(payload.get("total") or 0)
                self.stems = list(payload.get("stems") or [])
                for stem in self.stems:
                    self._touch_image(stem)
                self.status = "running"
                self.message = f"Processing {self.total} image(s)…"
            elif kind == "image":
                stem = payload.get("stem")
                if stem:
                    info = self._touch_image(stem)
                    info["state"] = payload.get("state", info.get("state"))
                    if payload.get("score") is not None:
                        info["score"] = payload.get("score")
                    if payload.get("rounds_done") is not None:
                        info["rounds_done"] = payload.get("rounds_done")
                    if payload.get("error"):
                        info["detail"] = str(payload["error"])[:200]
                self._recount()
            elif kind == "round":
                stem = payload.get("stem")
                if stem:
                    info = self._touch_image(stem)
                    info["state"] = "running"
                    info["rounds_done"] = payload.get("round")
                    info["score"] = payload.get("score")
                    self.message = (
                        f"{stem} — round {payload.get('round')} "
                        f"(score {payload.get('score')}/10)"
                    )
                self._recount()
            elif kind == "reclass_started":
                self.status = "running"
                self.total = int(payload.get("total") or 0)
                stems = payload.get("stems")
                if isinstance(stems, list):
                    self.stems = [str(stem) for stem in stems]
                    for stem in self.stems:
                        self._touch_image(stem)
                if payload.get("message"):
                    self.message = str(payload["message"])
            elif kind == "reclass_progress":
                if payload.get("total") is not None:
                    self.total = int(payload["total"])
                if payload.get("done") is not None:
                    self.done = int(payload["done"])
                if payload.get("failed") is not None:
                    self.failed = int(payload["failed"])
                if payload.get("running") is not None:
                    self.running = int(payload["running"])
                if payload.get("message"):
                    self.message = str(payload["message"])
                if isinstance(payload.get("stats"), dict):
                    self.stats = dict(payload["stats"])
                if isinstance(payload.get("class_map"), dict):
                    self.class_map = {
                        str(k): int(v) for k, v in payload["class_map"].items()
                    }
                stem = payload.get("stem")
                if stem:
                    info = self._touch_image(str(stem))
                    info["state"] = payload.get("state") or info.get("state")
                    if payload.get("error"):
                        info["detail"] = str(payload["error"])[:200]
                if payload.get("file") and payload["file"] not in self.files:
                    self.files.append(str(payload["file"]))
                if payload.get("logs") is not None:
                    self.logs = str(payload["logs"])[-8000:]
            elif kind == "terminal":
                status = payload.get("status", "done")
                self.status = (
                    "cancelled"
                    if status == "cancelled"
                    else ("error" if status == "error" else "done")
                )
                self.message = payload.get("message") or self.message
                self.zip_path = payload.get("zip_path") or self.zip_path
                self.error = payload.get("error") or self.error
                self.finished_at = time.time()
                if payload.get("done") is not None:
                    self.done = int(payload["done"])
                if payload.get("failed") is not None:
                    self.failed = int(payload["failed"])
                if payload.get("total") is not None:
                    self.total = int(payload["total"])
                if isinstance(payload.get("stats"), dict):
                    self.stats = dict(payload["stats"])
                if isinstance(payload.get("class_map"), dict):
                    self.class_map = {
                        str(k): int(v) for k, v in payload["class_map"].items()
                    }
                if isinstance(payload.get("files"), list):
                    self.files = [str(name) for name in payload["files"]]
                if payload.get("logs") is not None:
                    self.logs = str(payload["logs"])[-8000:]
        self.broadcast()

    def _recount(self) -> None:
        done = sum(
            1
            for i in self.images.values()
            if i.get("state") in ("done", "error", "cancelled")
        )
        running = sum(1 for i in self.images.values() if i.get("state") == "running")
        failed = sum(1 for i in self.images.values() if i.get("state") == "error")
        self.done = done
        self.failed = failed
        self.running = running


def _prep_kwargs(prep: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prep_enabled": bool(prep.get("enabled")),
        "prep_short_edge": prep.get("short_edge", 1024),
        "prep_pad_square": bool(prep.get("pad_square")),
        "prep_contrast_method": prep.get("contrast_method", "none"),
        "prep_gamma": prep.get("gamma", 1.0),
        "prep_denoise_method": prep.get("denoise_method", "none"),
        "prep_sharpen": bool(prep.get("sharpen")),
        "prep_white_balance": bool(prep.get("white_balance")),
        "prep_grid_style": prep.get("grid_style", "standard"),
        "prep_grid_coords": prep.get("grid_coords", "numeric"),
        "prep_grid_cells": prep.get("grid_cells", 10),
        "prep_som_enabled": bool(prep.get("som_enabled")),
        "prep_tiling_enabled": bool(prep.get("tiling_enabled")),
        "prep_tile_size": prep.get("tile_size", 512),
        "prep_tile_overlap": prep.get("tile_overlap", 20),
        "prep_crop_verify_enabled": bool(prep.get("crop_verify_enabled")),
        "prep_crop_padding": prep.get("crop_padding", 15),
        "prep_grid_step": prep.get("grid_step", 250),
        "prep_grid_line_width": prep.get("grid_line_width", 1),
        "prep_grid_font_size": prep.get("grid_font_size", 0),
        "prep_grid_line_color": prep.get("grid_line_color", "red"),
        "prep_grid_line_color_custom": prep.get("grid_line_color_custom", "red"),
        "prep_grid_text_color": prep.get("grid_text_color", "white"),
        "prep_grid_text_color_custom": prep.get("grid_text_color_custom", "white"),
        "prep_grid_backing_color": prep.get("grid_backing_color", "black"),
        "prep_grid_backing_color_custom": prep.get(
            "grid_backing_color_custom", "black"
        ),
        "prep_send_pixel_bounds": bool(prep.get("send_pixel_bounds")),
        "prep_min_pixels": prep.get("min_pixels", 200704),
        "prep_max_pixels": prep.get("max_pixels", 4194304),
        "prep_custom_resize_enabled": bool(prep.get("custom_resize_enabled")),
        "prep_custom_resize_width": prep.get("custom_resize_width", 1024),
        "prep_custom_resize_height": prep.get("custom_resize_height", 1024),
    }


def _runner_args(
    image_paths: List[str],
    request: Dict[str, Any],
    endpoint: Dict[str, Any],
    callback,
) -> Dict[str, Any]:
    prep = request.get("preprocessing") or {}
    args: Dict[str, Any] = {
        "image_files": image_paths,
        "categories_str": request.get("categories", ""),
        "category_definitions": request.get("category_definitions", ""),
        "local_server_port": endpoint.get("local_port", 8080),
        "use_external_api": endpoint.get("use_external_api", False),
        "ext_api_url": endpoint.get("ext_api_url", ""),
        "ext_api_key": endpoint.get("ext_api_key", ""),
        "ext_model_name": endpoint.get("ext_model_name", ""),
        "max_rounds": int(request.get("max_rounds", 1) or 1),
        "score_threshold": int(request.get("score_threshold", 8) or 8),
        "detector_temp": float(request.get("detector_temp", 0.9) or 0.9),
        "judge_temp": float(request.get("judge_temp", 0.2) or 0.2),
        "concurrency": int(request.get("concurrency", 16) or 16),
        "customize_prompts": bool(request.get("customize_prompts")),
        "detector_template": request.get("detector_template", ""),
        "judge_template": request.get("judge_template", ""),
        "write_yolo_labels": bool(request.get("write_yolo_labels")),
        "category_strategy": request.get("category_strategy", "free"),
        "event_callback": callback,
        "decision_config": endpoint if endpoint.get("use_decision_model") else None,
    }
    args.update(_prep_kwargs(prep))
    return args


def _run_job(job: BatchJob, image_paths: List[str]) -> None:
    from interface.state import state as app_state

    try:
        if job.task == "reclassification":
            from .reclass_service import run_reclass_job

            run_reclass_job(job)
        else:
            from interface.batch.runner import run_batch_detection_gui

            gen = run_batch_detection_gui(
                **_runner_args(
                    image_paths,
                    job.request,
                    job.request.get("_endpoint", {}),
                    job.on_event,
                )
            )
            for value in gen:
                # value = (status, progress, zip, batch_id, dropdown, logs, table,
                #          hero_src, hero_viewer, hero_info)
                try:
                    zip_path = value[2]
                    batch_id = value[3]
                    logs = value[5] if len(value) > 5 else ""
                except Exception:
                    zip_path, batch_id, logs = None, "", ""
                with job.lock:
                    if batch_id:
                        job.batch_id = str(batch_id)
                    if zip_path:
                        job.zip_path = str(zip_path)
                    if logs:
                        job.logs = str(logs)
                job.broadcast()
        if job.status in ("queued", "running"):
            with job.lock:
                if job.cancelled or app_state.pipeline_cancel_event.is_set():
                    job.status = "cancelled"
                    job.message = "Batch cancelled by user."
                else:
                    job.status = "done"
                    job.message = job.message or "Batch complete."
                job.finished_at = time.time()
            job.broadcast()
    except Exception as exc:  # pragma: no cover - defensive
        with job.lock:
            job.status = "error"
            job.error = str(exc)
            job.message = f"Batch failed: {exc}"
            job.finished_at = time.time()
        job.broadcast()
    finally:
        global _ACTIVE_ID
        with _JOB_LOCK:
            if _ACTIVE_ID == job.id:
                _ACTIVE_ID = None
            _schedule_next_locked()


def _schedule_next_locked() -> None:
    """Promote the next queued batch when no job is running (lock required)."""
    global _ACTIVE_ID
    if _ACTIVE_ID is not None:
        return
    while _QUEUE:
        job_id = _QUEUE.popleft()
        job = _JOBS.get(job_id)
        if job is None:
            continue
        with job.lock:
            if job.cancelled or job.status != "queued":
                continue
            job.status = "running"
            job.message = "Starting batch…"
        _ACTIVE_ID = job_id
        job.thread = threading.Thread(
            target=_run_job,
            args=(job, list(job.image_paths)),
            daemon=True,
            name=f"batch-{job_id}",
        )
        job.broadcast()
        job.thread.start()
        return


def _resolve_candidates(
    request: Dict[str, Any], image_ids: List[str]
) -> tuple[List[str], int, bool]:
    folder_path = str(request.get("folder_path") or "").strip()
    dataset_id = str(request.get("dataset_id") or "").strip()
    if image_ids and (folder_path or dataset_id):
        raise ValueError("Provide either images, folder_path or dataset_id, not both.")
    if folder_path:
        from . import image_dataset

        resolved = image_dataset.resolve_image_folder(folder_path, enforce_limit=False)
        return (
            list(resolved["images"]),
            int(resolved["eligible_images"]),
            bool(resolved.get("truncated")),
        )
    if dataset_id:
        from . import image_dataset

        resolved = image_dataset.resolve_image_dataset(dataset_id, enforce_limit=False)
        image_ids = list(resolved["image_ids"])
    if not image_ids:
        raise ValueError("Select an image folder or dataset to run.")
    resolved_paths: List[str] = []
    for upload_id in image_ids:
        path = paths.resolve_upload(upload_id)
        if path is None:
            raise ValueError(f"Upload '{upload_id}' was not found.")
        resolved_paths.append(str(path))
    return resolved_paths, len(resolved_paths), False


def _select_subset(paths_list: List[str], request: Dict[str, Any]) -> List[str]:
    total = len(paths_list)
    if not total:
        raise ValueError("Selected source contains no supported images.")
    start_raw = request.get("start_index")
    start = 0 if start_raw is None else max(0, int(start_raw))
    end_raw = request.get("end_index")
    end = total if end_raw is None else int(end_raw)
    if start >= total:
        raise ValueError(
            f"Start index {start} is beyond the source size ({total} images)."
        )
    if end <= start:
        raise ValueError("End index must be greater than start index.")
    subset = list(paths_list[start : min(end, total)])
    if bool(request.get("shuffle")):
        seed = int(request.get("seed", 42) or 42)
        random.Random(seed).shuffle(subset)
    num_samples = request.get("num_samples")
    if num_samples is not None:
        try:
            sample_count = int(num_samples)
        except (TypeError, ValueError):
            sample_count = 0
        if sample_count > 0:
            subset = subset[:sample_count]
    if len(subset) > config.MAX_BATCH_IMAGES:
        raise ValueError(
            f"Selected subset has {len(subset)} images; maximum per run is "
            f"{config.MAX_BATCH_IMAGES} (LLMOG_MAX_BATCH_IMAGES). Reduce the "
            "sample count or range."
        )
    return subset


def _resolve_batch_paths(request: Dict[str, Any], image_ids: List[str]) -> List[str]:
    candidate_paths, _, _ = _resolve_candidates(request, image_ids)
    return _select_subset(candidate_paths, request)


def start_batch(request: Dict[str, Any], image_ids: List[str]) -> BatchJob:
    from .. import settings_store

    candidate_paths, source_total, source_truncated = _resolve_candidates(
        request, image_ids
    )
    resolved = _select_subset(candidate_paths, request)

    endpoint_snapshot = settings_store.endpoint_config()
    with _JOB_LOCK:
        job_id = uuid.uuid4().hex[:12]
        request_copy = dict(request)
        request_copy["_endpoint"] = endpoint_snapshot
        job = BatchJob(
            id=job_id,
            request=request_copy,
            message="Queued.",
            image_paths=resolved,
            label=str(request.get("label") or ""),
            source_total=source_total,
            source_truncated=source_truncated,
        )
        _JOBS[job_id] = job
        _QUEUE.append(job_id)
        waiting = len(_QUEUE)
        if _ACTIVE_ID is not None:
            job.message = f"Queued — waiting behind the active batch (#{waiting})."
        _schedule_next_locked()
    return job


def start_reclass_batch(request: Dict[str, Any]) -> BatchJob:
    """Revalidate a YOLO dataset/folder and enqueue a reclassification job."""
    from .. import settings_store
    from . import yolo_dataset

    request_copy = dict(request)
    dataset_id = str(request_copy.get("dataset_id") or "").strip()
    folder_path = str(request_copy.get("folder_path") or "").strip()
    if dataset_id and folder_path:
        raise ValueError("Choose either a dataset or a folder, not both.")
    if not dataset_id and not folder_path:
        raise ValueError("Choose a YOLO dataset or a server dataset folder.")
    if folder_path:
        resolved = yolo_dataset.resolve_reclass_folder(
            folder_path,
            str(request_copy.get("split") or "all"),
        )
    else:
        resolved = yolo_dataset.resolve_reclass_dataset(
            dataset_id,
            str(request_copy.get("split") or "all"),
        )
    request_copy["_resolved"] = resolved
    request_copy["_endpoint"] = settings_store.endpoint_config()
    with _JOB_LOCK:
        job_id = uuid.uuid4().hex[:12]
        job = BatchJob(
            id=job_id,
            task="reclassification",
            request=request_copy,
            message="Queued.",
            label=str(request.get("label") or ""),
        )
        _JOBS[job_id] = job
        _QUEUE.append(job_id)
        waiting = len(_QUEUE)
        if _ACTIVE_ID is not None:
            job.message = f"Queued — waiting behind the active batch (#{waiting})."
        _schedule_next_locked()
    return job


def queued_jobs() -> List[BatchJob]:
    with _JOB_LOCK:
        return [
            _JOBS[job_id]
            for job_id in list(_QUEUE)
            if job_id in _JOBS and _JOBS[job_id].status == "queued"
        ]


def upload_in_use(upload_id: str) -> bool:
    with _JOB_LOCK:
        jobs = list(_JOBS.values())
    for job in jobs:
        if job.status in ("queued", "running"):
            if upload_id in (job.request.get("images") or []):
                return True
    return False


def dataset_in_use(dataset_id: str) -> bool:
    with _JOB_LOCK:
        jobs = list(_JOBS.values())
    for job in jobs:
        if job.status in ("queued", "running"):
            if str(job.request.get("dataset_id") or "") == dataset_id:
                return True
    return False


def get_job(run_id: str) -> Optional[BatchJob]:
    with _JOB_LOCK:
        return _JOBS.get(run_id)


def active_job() -> Optional[BatchJob]:
    with _JOB_LOCK:
        job = _JOBS.get(_ACTIVE_ID) if _ACTIVE_ID else None
    if job and job.status in ("queued", "running"):
        return job
    return None


def cancel_batch(run_id: str) -> Dict[str, Any]:
    from interface.state import state as app_state

    job = get_job(run_id)
    if not job or job.status not in ("queued", "running"):
        return {"ok": False, "message": "No running batch with that id."}

    cancelled_before_start = False
    with _JOB_LOCK:
        if run_id in _QUEUE:
            _QUEUE.remove(run_id)
            cancelled_before_start = True
        active = _ACTIVE_ID == run_id
        if cancelled_before_start:
            with job.lock:
                if job.status == "queued":
                    job.cancelled = True
                    job.status = "cancelled"
                    job.message = "Cancelled before start."
                    job.finished_at = time.time()
                    cancelled_before_start = True
                else:
                    cancelled_before_start = False
        if not cancelled_before_start and active:
            job.cancelled = True
            app_state.pipeline_cancel_event.set()
            with job.lock:
                job.message = "Stop requested — finishing in-flight rounds…"
        elif not cancelled_before_start:
            with job.lock:
                if job.status in ("running",):
                    job.cancelled = True
                    app_state.pipeline_cancel_event.set()
                    job.message = "Stop requested — finishing in-flight rounds…"
                    active = True
                else:
                    return {"ok": False, "message": "No running batch with that id."}

    job.broadcast()
    if cancelled_before_start:
        return {"ok": True, "message": "Queued batch removed."}
    return {"ok": True, "message": "Stop requested."}


# ── Disk runs / details ───────────────────────────────────────────────────
def _is_reclass_meta(meta: Dict[str, Any]) -> bool:
    return str(meta.get("task") or "") == "reclassification"


def _reclass_zip(folder: Path, meta: Dict[str, Any]) -> Optional[Path]:
    raw = meta.get("zip_path")
    if raw:
        candidate = Path(str(raw))
        if candidate.is_file():
            return candidate
    run_id = (
        folder.name[len("run_") :] if folder.name.startswith("run_") else folder.name
    )
    candidate = folder.parent / f"reclass_results_{run_id}.zip"
    return candidate if candidate.is_file() else None


def _disk_reclass_snapshot(
    folder: Path, meta: Dict[str, Any], *, full: bool
) -> Dict[str, Any]:
    run_id = (
        folder.name[len("run_") :] if folder.name.startswith("run_") else folder.name
    )
    stats = meta.get("stats") if isinstance(meta.get("stats"), dict) else {}
    class_map = meta.get("class_map") if isinstance(meta.get("class_map"), dict) else {}
    files = meta.get("files") if isinstance(meta.get("files"), list) else []
    zip_file = _reclass_zip(folder, meta)
    status = str(meta.get("status") or "done")
    total = int(meta.get("total") or stats.get("images_total") or 0)
    done = int(meta.get("done") or stats.get("images_done") or 0)
    failed = int(meta.get("failed") or 0)
    snapshot: Dict[str, Any] = {
        "id": run_id,
        "batch_id": run_id,
        "task": "reclassification",
        "status": status,
        "message": meta.get("message")
        or "Completed reclassification run loaded from disk.",
        "label": meta.get("label") or "",
        "total": total,
        "planned": total,
        "done": done,
        "failed": failed,
        "running": 0,
        "stems": [],
        "images": [],
        "stats": stats,
        "class_map": {str(k): int(v) for k, v in class_map.items()},
        "files": files[:500],
        "files_count": len(files),
        "zip_available": zip_file is not None,
        "zip_filename": f"labels_{run_id}.zip",
        "logs": str(meta.get("logs") or ""),
        "error": meta.get("error"),
        "started_at": meta.get("started_at") or folder.stat().st_mtime,
        "finished_at": meta.get("finished_at") or folder.stat().st_mtime,
        "source": "disk",
    }
    if full:
        snapshot["events"] = []
        snapshot["meta"] = meta
    return snapshot


def _disk_stems(folder: Path) -> List[str]:
    return sorted(
        child.name
        for child in folder.iterdir()
        if child.is_dir() and not child.name.startswith(".")
    )


def _load_disk_run(run_id: str) -> Optional[Dict[str, Any]]:
    folder = paths.run_dir(run_id)
    if folder is None:
        return None
    meta = _read_json(folder / "web_meta.json", {})
    if _is_reclass_meta(meta):
        return _disk_reclass_snapshot(folder, meta, full=True)
    stems = _disk_stems(folder)
    images: Dict[str, Dict[str, Any]] = {}
    for stem in stems:
        sd = folder / stem
        history = _read_json(sd / "history.json", [])
        best = _read_json(sd / "best_detections.json", [])
        score = None
        if history:
            try:
                score = max(int(h.get("score", -1)) for h in history)
            except Exception:
                score = None
        images[stem] = {
            "state": "done" if (sd / "best_detections.json").is_file() else "unknown",
            "rounds_done": len(history),
            "score": score,
            "detail": "",
            "has_best": (sd / "best_detections.json").is_file(),
            "detections_count": len(best or []),
        }
    return {
        "id": run_id,
        "batch_id": run_id,
        "task": "free_annotation",
        "status": "done",
        "message": "Completed run loaded from disk.",
        "total": len(stems),
        "done": len(stems),
        "failed": 0,
        "running": 0,
        "stems": stems,
        "images": [{"stem": s, **images[s]} for s in stems],
        "zip_available": any(folder.parent.glob("batch_results_*.zip")),
        "zip_filename": f"batch_{run_id}.zip",
        "logs": "",
        "error": None,
        "started_at": folder.stat().st_mtime,
        "finished_at": folder.stat().st_mtime,
        "events": [],
        "meta": meta,
        "source": "disk",
    }


def run_summary(run_id: str) -> Optional[Dict[str, Any]]:
    job = get_job(run_id)
    if job is not None:
        snap = job.snapshot()
        snap["source"] = "live"
        return snap
    return _load_disk_run(run_id)


def list_runs(limit: int = 40) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with _JOB_LOCK:
        jobs = list(_JOBS.values())
    for job in jobs:
        if job.status in ("queued", "running") or job.finished_at:
            snap = job.snapshot()
            snap["source"] = "live"
            items.append(snap)
    seen = {item["id"] for item in items}
    if config.RUNS_DIR.is_dir():
        folders = sorted(
            (p for p in config.RUNS_DIR.glob("run_*") if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for folder in folders:
            run_id = folder.name[len("run_") :]
            if run_id in seen:
                continue
            meta = _read_json(folder / "web_meta.json", {})
            if _is_reclass_meta(meta):
                items.append(_disk_reclass_snapshot(folder, meta, full=False))
            else:
                stems = _disk_stems(folder)
                items.append(
                    {
                        "id": run_id,
                        "batch_id": run_id,
                        "task": "free_annotation",
                        "status": "done",
                        "message": meta.get(
                            "message", "Completed run loaded from disk."
                        ),
                        "label": meta.get("label") or "",
                        "total": len(stems),
                        "planned": len(stems),
                        "done": len(stems),
                        "failed": 0,
                        "running": 0,
                        "zip_available": any(folder.parent.glob("batch_results_*.zip")),
                        "zip_filename": f"batch_{run_id}.zip",
                        "started_at": meta.get("created_at") or folder.stat().st_mtime,
                        "finished_at": folder.stat().st_mtime,
                        "source": "disk",
                    }
                )
            if len(items) >= limit:
                break
    items.sort(
        key=lambda i: i.get("finished_at") or i.get("started_at") or 0, reverse=True
    )
    return items[:limit]


def _image_payload(run_id: str, stem: str) -> Optional[Dict[str, Any]]:
    """Return view image + rounds + grid config for a run image."""
    job = get_job(run_id)
    if job is not None and job.batch_id:
        from interface.state import _cache_get

        cache = _cache_get(job.batch_id)
        entry = cache.get(stem) if cache else None
        if entry:
            image = _view_image(entry.get("raw_original"))
            rounds = entry.get("rounds") or []
            grid_cfg = entry.get("_grid_config") or {}
            detections = entry.get("detections") or []
            return {
                "image": image,
                "rounds": rounds,
                "detections": detections,
                "grid": grid_cfg,
                "meta": job.request,
            }

    folder = paths.run_dir(run_id)
    if folder is None:
        return None
    stem_dir = folder / stem
    if not stem_dir.is_dir():
        return None
    original = _find_original(stem_dir)
    if original is None:
        return None
    try:
        image = _view_image(Image.open(original))
    except Exception:
        return None
    history = _read_json(stem_dir / "history.json", [])
    rounds = []
    for h in history or []:
        rounds.append(
            {
                "round": h.get("round"),
                "score": h.get("score"),
                "feedback": h.get("feedback"),
                "raw_text": h.get("raw_detector_output") or h.get("raw_text"),
                "parse_error": h.get("parse_error"),
                "detections": h.get("detections") or [],
            }
        )
    detections = _read_json(stem_dir / "best_detections.json", [])
    meta = _read_json(folder / "web_meta.json", {})
    return {
        "image": image,
        "rounds": rounds,
        "detections": detections,
        "grid": meta.get("grid") or {},
        "meta": meta,
    }


def _find_original(stem_dir: Path) -> Optional[Path]:
    for child in stem_dir.iterdir():
        if child.is_file() and child.stem == "original":
            return child
    return None


def image_detail(
    run_id: str, stem: str, round_selector: str = "best"
) -> Optional[Dict[str, Any]]:
    payload = _image_payload(run_id, stem)
    if payload is None:
        return None
    image: Image.Image = payload["image"]
    rounds = payload["rounds"]
    detections = payload["detections"]

    # Pick requested round's detections
    selected = None
    if rounds:
        if round_selector and round_selector not in ("best", ""):
            try:
                want = int(round_selector)
                selected = next((r for r in rounds if r.get("round") == want), None)
            except ValueError:
                selected = None
        if selected is None:
            selected = max(rounds, key=lambda r: r.get("score", -1))
        dets = selected.get("detections") or detections
    else:
        dets = detections

    from interface.viewer_utils import pipeline_detections_to_annotations

    w, h = image.size
    annotations = pipeline_detections_to_annotations(dets or [], (w, h))

    return {
        "stem": stem,
        "width": w,
        "height": h,
        "annotations": annotations,
        "detections_count": len(dets or []),
        "selected_round": (
            selected.get("round")
            if selected
            else (rounds[-1].get("round") if rounds else None)
        ),
        "rounds": [
            {
                "round": r.get("round"),
                "score": r.get("score"),
                "feedback": r.get("feedback"),
                "raw_text": r.get("raw_text"),
                "parse_error": r.get("parse_error"),
                "detections": r.get("detections") or [],
                "detections_count": len(r.get("detections") or []),
            }
            for r in rounds
        ],
        "status": _image_status(run_id, stem),
        "image_url": f"/api/batch/runs/{run_id}/images/{stem}/source?round={round_selector}",
    }


def _image_status(run_id: str, stem: str) -> Dict[str, Any]:
    job = get_job(run_id)
    if job is not None:
        with job.lock:
            return dict(job.images.get(stem, {}))
    folder = paths.run_dir(run_id)
    if folder is not None:
        sd = folder / stem
        history = _read_json(sd / "history.json", [])
        score = None
        if history:
            try:
                score = max(int(h.get("score", -1)) for h in history)
            except Exception:
                score = None
        return {
            "state": "done" if (sd / "best_detections.json").is_file() else "unknown",
            "rounds_done": len(history),
            "score": score,
        }
    return {}


def image_bytes(
    run_id: str,
    stem: str,
    grid: bool = False,
    round_selector: str = "best",
    max_edge: Optional[int] = None,
) -> Optional[bytes]:
    payload = _image_payload(run_id, stem)
    if payload is None:
        return None
    image: Image.Image = payload["image"]
    if grid:
        try:
            image = media.grid_image(image, payload.get("grid") or {})
        except Exception:
            pass
    edge = (
        media.MAX_VIEW_EDGE
        if max_edge is None
        else max(64, min(media.MAX_VIEW_EDGE, int(max_edge)))
    )
    return media.pil_to_jpeg_bytes(image, max_edge=edge)


def _normalize_boxes(detections: Any) -> List[Dict[str, Any]]:
    """Compact 0-1 normalized box overlays for result-grid thumbnails."""
    if not isinstance(detections, list):
        return []
    out: List[Dict[str, Any]] = []
    for det in detections[:200]:
        if not isinstance(det, dict):
            continue
        bbox = det.get("bbox_2d")
        if not bbox or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))))
        y1, y2 = sorted((max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))))
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        raw_score = det.get("score", det.get("confidence"))
        score: Optional[float] = None
        if raw_score is not None:
            try:
                sc = float(raw_score)
                if sc > 1.0:
                    sc = sc / 10.0 if sc <= 10 else sc / 100.0
                score = round(max(0.0, min(1.0, sc)), 4)
            except (TypeError, ValueError):
                score = None
        out.append(
            {
                "label": str(det.get("label") or "object"),
                "score": score,
                "bbox": [
                    round(x1 / 1000.0, 4),
                    round(y1 / 1000.0, 4),
                    round(bw / 1000.0, 4),
                    round(bh / 1000.0, 4),
                ],
            }
        )
    return out


def run_boxes(run_id: str) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """Best-round box overlays for every stem in a run (no image decoding)."""
    job = get_job(run_id)
    stems: List[str] = []
    cache: Optional[Dict[str, Any]] = None
    if job is not None:
        with job.lock:
            stems = list(job.stems)
        if job.batch_id:
            try:
                from interface.state import _cache_get

                cache = _cache_get(job.batch_id)
            except Exception:
                cache = None
    folder = paths.run_dir(run_id)
    if not stems and folder is not None and folder.is_dir():
        stems = _disk_stems(folder)
    if folder is None and not stems:
        return None
    boxes: Dict[str, List[Dict[str, Any]]] = {}
    for stem in stems:
        detections: Any = None
        if cache is not None:
            entry = cache.get(stem) if isinstance(cache, dict) else None
            if entry:
                detections = entry.get("detections")
        if not detections and folder is not None:
            detections = _read_json(folder / stem / "best_detections.json", [])
        boxes[stem] = _normalize_boxes(detections)
    return boxes


def zip_path_for(run_id: str) -> Optional[Path]:
    job = get_job(run_id)
    if job is not None and job.zip_path:
        candidate = Path(job.zip_path)
        if candidate.is_file():
            return candidate
    folder = paths.run_dir(run_id)
    if folder is None:
        return None
    meta = _read_json(folder / "web_meta.json", {})
    if _is_reclass_meta(meta):
        return _reclass_zip(folder, meta)
    zips = sorted(
        folder.parent.glob("batch_results_*.zip"), key=lambda p: p.stat().st_mtime
    )
    return zips[-1] if zips else None
