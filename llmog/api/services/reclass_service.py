"""Reclassification (existing YOLO label relabeling) runs for the web API.

Reuses the same ``auto_annotation`` per-image processor and helpers as the
``auto-annotation`` CLI / ``--task auto_label`` flow, but wraps them in the web
console's background job queue with streaming progress, cancellation, and a
downloadable ZIP containing the relabeled ``labels/`` folder plus ``data.yaml``.
Inputs are validated YOLO datasets managed by :mod:`yolo_dataset`; source files
are never modified in place.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import threading
import time
import zipfile
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from .. import config
from . import yolo_dataset

DEFAULT_NONE_LABELS = (
    "none,no_detection,nodetection,no_defect,background,unknown,negative,normal"
)
DEFAULT_IMAGE_EXTENSIONS = yolo_dataset.DEFAULT_IMAGE_EXTENSIONS


class _CaptureHandler(logging.Handler):
    """Thread-safe in-memory log capture for live run logs."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._lines: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
        except Exception:
            line = record.getMessage()
        with self._lock:
            self._lines.append(line)
            if len(self._lines) > 2000:
                del self._lines[:500]

    def text(self) -> str:
        with self._lock:
            return "\n".join(self._lines)


def _select_items(items: List[Any], request: Dict[str, Any]) -> List[Any]:
    selected = list(items)
    if bool(request.get("shuffle")):
        rng = random.Random(int(request.get("seed", 42)))
        rng.shuffle(selected)
    start = request.get("start_index")
    end = request.get("end_index")
    if start is not None or end is not None:
        begin = int(start or 0)
        finish = int(end) if end is not None else len(selected)
        if begin < 0 or finish < begin:
            raise ValueError(
                f"Invalid start_index/end_index range ({begin}, {finish}) "
                f"for {len(selected)} image(s)."
            )
        selected = selected[begin:finish]
    if request.get("num_samples") is not None:
        sample_count = int(request["num_samples"])
        if sample_count > 0:
            selected = selected[:sample_count]
    return selected


def _process_one_image(kwargs: Dict[str, Any]) -> Any:
    from auto_annotation.single_image import process_one_image

    return process_one_image(**kwargs)


def _build_client(
    endpoint: Dict[str, Any], max_workers: int
) -> Tuple[Any, str, int, Any]:
    """Create an OpenAI-compatible client using the shared web endpoint."""
    import httpx
    from openai import OpenAI
    from interface.state import state as app_state

    if endpoint.get("use_decision_model"):
        from decisions import DecisionClassifier

        classifier = DecisionClassifier.from_config(endpoint)
        workers = max(1, min(int(max_workers or 1), 16))
        return None, classifier.model, workers, classifier

    if endpoint.get("use_external_api"):
        api_url = str(endpoint.get("ext_api_url") or "")
        api_key = str(endpoint.get("ext_api_key") or "")
        model_name = str(endpoint.get("ext_model_name") or "")
        if not api_url:
            raise ValueError("External API URL is not configured.")
        if not api_key or api_key == "your-key":
            raise ValueError("External API selected but no key provided.")
        if not model_name:
            raise ValueError("External API selected but no model name provided.")
    else:
        with app_state.server_lock:
            manager = app_state.server_manager
            if manager is None or not manager.is_healthy():
                raise ValueError(
                    "Local server is not running — start it in Model tab or use External API."
                )
            port = manager.port
            model_name = manager.model
        api_url = f"http://localhost:{port}/v1"
        api_key = "not-needed"

    workers = max(1, int(max_workers or 1))
    if "gemini" in (model_name or "").lower() and workers > 2:
        workers = 2
    http_client = httpx.Client(
        timeout=httpx.Timeout(None),
        limits=httpx.Limits(
            max_connections=max(2, workers),
            max_keepalive_connections=max(2, workers),
        ),
    )
    client = OpenAI(base_url=api_url, api_key=api_key, http_client=http_client)
    return client, model_name, workers, None


def _failure_count(snapshot: Dict[str, Any]) -> int:
    return sum(
        int(snapshot.get(key, 0) or 0)
        for key in (
            "images_failed_read",
            "images_failed_server",
            "images_failed_unclassified",
        )
    )


def _sanitize_request(request: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in request.items()
        if key != "_endpoint" and not key.startswith("_")
    }


def _build_zip(output_folder: Path, zip_path: Path) -> Optional[Path]:
    if not output_folder.is_dir():
        return None
    members = sorted(
        child
        for child in output_folder.rglob("*")
        if child.is_file() and child.name != ".checkpoint.json"
    )
    if not members:
        return None
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            archive.write(member, member.relative_to(output_folder))
    return zip_path


def run_reclass_job(job: Any) -> None:
    """Execute a reclassification job on the background worker thread."""
    from auto_annotation.checkpoint import CheckpointManager, next_free_id
    from auto_annotation.image_io import find_labeled_images, load_or_init_class_map
    from auto_annotation.main import (
        parse_categories_list,
        resolve_auto_label_definitions,
    )
    from auto_annotation.server_guard import FailureTracker, ServerDownError
    from auto_annotation.stats import RunStats
    from auto_annotation.yaml_utils import save_updated_yaml
    from interface.state import state as app_state

    request = dict(job.request)
    run_folder = config.RUNS_DIR / f"run_{job.id}"
    output_folder = run_folder / "output"
    labels_out = output_folder / "labels"
    meta_path = run_folder / "web_meta.json"
    zip_path = config.RUNS_DIR / f"reclass_results_{job.id}.zip"

    log_capture = _CaptureHandler()
    log_capture.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    aa_logger = logging.getLogger("auto_annotation")
    previous_level = aa_logger.level

    stats = RunStats()
    class_map: Dict[str, int] = {}
    class_map_lock = threading.Lock()
    files: List[str] = []
    resolved: Dict[str, Any] = {}
    yaml_data: Dict[str, Any] = {}
    status = "done"
    message = ""
    error: Optional[str] = None
    total = 0
    client = None
    decision_classifier = None
    zip_file: Optional[Path] = None
    started_at = time.time()

    app_state.pipeline_cancel_event.clear()

    def _snapshot() -> Tuple[Dict[str, Any], Dict[str, str]]:
        with class_map_lock:
            cm = {str(name): int(idx) for name, idx in class_map.items()}
        return stats.snapshot(), cm

    try:
        aa_logger.addHandler(log_capture)
        aa_logger.setLevel(logging.INFO)

        resolved = dict(request.get("_resolved") or {})
        if not resolved:
            resolved = yolo_dataset.resolve_reclass_dataset(
                str(request.get("dataset_id") or ""),
                str(request.get("split") or "all"),
            )
        images_splits = list(resolved.get("splits") or [])
        if not images_splits:
            raise ValueError("Dataset has no usable YOLO splits.")
        yaml_path = str(resolved["yaml_path"])
        yaml_data = yolo_dataset.load_yaml_mapping(yaml_path)

        run_folder.mkdir(parents=True, exist_ok=True)
        output_folder.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        work_yaml = run_folder / "source_data.yaml"
        shutil.copy2(yaml_path, work_yaml)

        if bool(request.get("init_class_map", True)):
            class_map = load_or_init_class_map(yaml_data.get("names", []))
        else:
            class_map = {}
            if yolo_dataset.yaml_names(yaml_data):
                aa_logger.warning(
                    "data.yaml contains classes but init_class_map is off; starting "
                    "from an empty class map."
                )

        for name in parse_categories_list(request.get("categories") or ""):
            if name not in class_map:
                class_map[name] = next_free_id(class_map)

        defs_args = SimpleNamespace(
            class_definitions=str(request.get("definitions") or ""),
            definitions="",
            preset=None,
        )
        effective_definitions = resolve_auto_label_definitions(
            defs_args, yaml_data=yaml_data
        )
        class_mode = str(request.get("class_mode") or "hybrid").lower().strip()
        if class_mode == "strict" and not class_map:
            aa_logger.warning(
                "Strict class_mode with an empty known-class list: every box will "
                "be discarded as unknown. Provide classes and/or enable "
                "init_class_map, or switch to hybrid."
            )

        extensions = yolo_dataset._normalize_extensions(
            resolved.get("image_extensions") or DEFAULT_IMAGE_EXTENSIONS
        )
        preserve_splits = len(images_splits) > 1 or any(
            str(split.get("name") or "default") not in ("default", "flat")
            for split in images_splits
        )
        raw_tasks: List[Dict[str, Any]] = []
        split_contexts: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for split in images_splits:
            split_name = str(split.get("name") or "default")
            images_folder = str(split["images_folder"])
            labels_folder = str(split["labels_folder"])
            out_dir = labels_out / split_name if preserve_splits else labels_out
            out_dir.mkdir(parents=True, exist_ok=True)
            ctx_key = (split_name, str(out_dir))
            split_contexts[ctx_key] = {
                "completed_images": set(),
                "completed_lock": threading.Lock(),
                "batches_done": set(),
                "checkpoint": CheckpointManager(str(out_dir)),
            }
            try:
                image_names = find_labeled_images(
                    images_folder, labels_folder, extensions
                )
            except Exception as exc:
                aa_logger.warning(
                    f"Could not scan split '{split_name}' ({images_folder}): {exc}"
                )
                continue
            for image_name in image_names:
                stem = Path(image_name).stem
                display_stem = f"{split_name}/{stem}" if preserve_splits else stem
                raw_tasks.append(
                    {
                        "split": split_name,
                        "img_file": image_name,
                        "stem": stem,
                        "display_stem": display_stem,
                        "images_folder": images_folder,
                        "labels_folder": labels_folder,
                        "out_dir": out_dir,
                        "ctx_key": ctx_key,
                    }
                )

        tasks = _select_items(raw_tasks, request)
        total = len(tasks)
        aa_logger.info(
            f"Starting reclassification run for {total} image(s) across "
            f"{len(images_splits)} split(s) (mode={class_mode}, "
            f"workers={request.get('max_workers', 1)})."
        )
        if not total:
            raise ValueError(
                "No images with non-empty label files were found in the selected dataset."
            )
        stats.images_total = total

        job.on_event(
            "reclass_started",
            {
                "total": total,
                "stems": [task["display_stem"] for task in tasks],
                "message": f"Processing {total} image(s)…",
            },
        )

        _endpoint = request.get("_endpoint") or {}
        if _endpoint.get("use_decision_model"):
            if class_mode == "free":
                raise ValueError(
                    "Decision models are closed-set only: use strict/hybrid with "
                    "a populated class map."
                )
            if not class_map:
                raise ValueError(
                    "Decision models require known classes: populate the class map "
                    "via data.yaml or --categories."
                )
        built = _build_client(
            request.get("_endpoint") or {},
            int(request.get("max_workers", 1) or 1),
        )
        if len(built) == 3:
            client, model_name, max_workers = built
            decision_classifier = None
        else:
            client, model_name, max_workers, decision_classifier = built

        failure_tracker = FailureTracker(
            int(request.get("max_consecutive_failures", 20) or 20)
        )

        target_height = int(request.get("height", 1024) or 1024)
        target_width = int(request.get("width", 1024) or 1024)
        if request.get("image_size"):
            target_height = target_width = int(request["image_size"])

        def _process(task: Dict[str, Any]) -> Tuple[str, Optional[str]]:
            if job.cancelled or app_state.pipeline_cancel_event.is_set():
                return "cancelled", None
            ctx = split_contexts[task["ctx_key"]]
            kwargs = {
                "img_file": task["img_file"],
                "train_image": task["images_folder"],
                "train_label": task["labels_folder"],
                "output_folder": str(task["out_dir"]),
                "class_map": class_map,
                "class_map_lock": class_map_lock,
                "client": client,
                "model_name": model_name,
                "conf_threshold": int(request.get("conf_threshold", 2) or 2),
                "dry_run": False,
                "resume": False,
                "target_height": target_height,
                "target_width": target_width,
                "stats": stats,
                "inplace_saving": False,
                "checkpoint": ctx["checkpoint"],
                "completed_images": ctx["completed_images"],
                "completed_lock": ctx["completed_lock"],
                "batches_done": ctx["batches_done"],
                "class_mode": class_mode,
                "class_definitions": effective_definitions,
                "none_labels": str(request.get("none_labels") or DEFAULT_NONE_LABELS),
                "drop_none": bool(request.get("drop_none", True)),
                "failure_tracker": failure_tracker,
                "abort_on_server_down": bool(request.get("abort_on_server_down", True)),
                "min_box_size": int(request.get("min_box_size", 0) or 0),
                "small_box_action": str(request.get("small_box_action") or "keep"),
                "drop_small_images": bool(request.get("drop_small_images", True)),
                "crop_padding_pct": float(request.get("crop_padding_pct", 0.0) or 0.0),
                "recls_context": str(request.get("recls_context") or "crop"),
                "crop_resize_ratio": request.get("crop_resize_ratio"),
                "decision_classifier": decision_classifier,
            }
            try:
                _process_one_image(kwargs)
            except ServerDownError as exc:
                return "server_down", str(exc)
            except Exception as exc:
                aa_logger.exception(
                    f"Reclassification failed on {task['display_stem']}: {exc}"
                )
                return "error", str(exc)
            with ctx["completed_lock"]:
                completed = task["stem"] in ctx["completed_images"]
            return ("done" if completed else "error"), None

        def _relative_file(task: Dict[str, Any]) -> str:
            candidate = task["out_dir"] / f"{task['stem']}.txt"
            return candidate.relative_to(labels_out).as_posix()

        def _emit_progress(
            task: Dict[str, Any], state_name: str, err: Optional[str] = None
        ) -> None:
            snap, cm = _snapshot()
            file_name = ""
            if (
                state_name == "done"
                and (task["out_dir"] / f"{task['stem']}.txt").is_file()
            ):
                file_name = _relative_file(task)
            done_count = int(snap.get("images_done", 0) or 0)
            detail = f" — {err}" if err else ""
            job.on_event(
                "reclass_progress",
                {
                    "stem": task["display_stem"],
                    "state": state_name,
                    "done": done_count,
                    "failed": _failure_count(snap),
                    "total": total,
                    "message": (
                        f"{task['display_stem']} ({done_count}/{total}){detail}"
                    ),
                    "stats": snap,
                    "class_map": cm,
                    "file": file_name,
                    "logs": log_capture.text(),
                    "error": err,
                },
            )

        def _auto_save() -> None:
            _, cm = _snapshot()
            if not cm:
                return
            try:
                save_updated_yaml(str(work_yaml), str(output_folder), yaml_data, cm)
            except Exception as exc:
                aa_logger.warning(f"Failed to save intermediate data.yaml: {exc}")

        def _record_result(
            task: Dict[str, Any], outcome: str, err: Optional[str]
        ) -> None:
            _emit_progress(task, outcome, err if outcome == "error" else None)
            if outcome == "done":
                if (task["out_dir"] / f"{task['stem']}.txt").is_file():
                    file_name = _relative_file(task)
                    if file_name not in files:
                        files.append(file_name)
            _auto_save()

        cancelled = False
        stop_error: Optional[str] = None

        if max_workers <= 1:
            for task in tasks:
                if job.cancelled or app_state.pipeline_cancel_event.is_set():
                    cancelled = True
                    break
                outcome, err = _process(task)
                if outcome == "cancelled":
                    cancelled = True
                    break
                if outcome == "server_down":
                    stop_error = err or "Inference server appears dead/OOM."
                    break
                _record_result(task, outcome, err)
        else:
            executor = ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="reclass"
            )
            try:
                futures = {executor.submit(_process, task): task for task in tasks}
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        outcome, err = future.result()
                    except CancelledError:
                        outcome, err = "cancelled", None
                    except Exception as exc:
                        outcome, err = "error", str(exc)
                    if outcome == "cancelled":
                        cancelled = True
                        for pending in futures:
                            pending.cancel()
                        continue
                    if outcome == "server_down":
                        stop_error = err or "Inference server appears dead/OOM."
                        for pending in futures:
                            pending.cancel()
                        break
                    _record_result(task, outcome, err)
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

        # Reconcile the reported file list with what actually landed on disk
        # (covers in-flight images finishing during cancel/server-down).
        try:
            files[:] = sorted(
                child.relative_to(labels_out).as_posix()
                for child in labels_out.rglob("*")
                if child.is_file() and child.suffix.lower() == ".txt"
            )
        except Exception:
            pass

        snap, cm = _snapshot()
        done_count = int(snap.get("images_done", 0) or 0)
        if stop_error:
            status = "error"
            error = stop_error
            message = f"Reclassification failed: {stop_error}"
        elif cancelled or job.cancelled:
            status = "cancelled"
            message = "Reclassification cancelled by user."
        else:
            status = "done"
            succeeded = max(0, done_count - _failure_count(snap))
            message = (
                f"Reclassification complete — {succeeded}/{total} images succeeded"
            )

        # Persist the updated class map without ever touching the source yaml.
        if cm:
            save_updated_yaml(str(work_yaml), str(output_folder), yaml_data, cm)
        else:
            shutil.copy2(work_yaml, output_folder / "data.yaml")

        zip_file = _build_zip(output_folder, zip_path)
    except ServerDownError as exc:
        status = "error"
        error = str(exc)
        message = f"Reclassification failed: {exc}"
        aa_logger.error(message)
    except Exception as exc:
        status = "error"
        error = str(exc)
        message = f"Reclassification failed: {exc}"
        aa_logger.exception(message)
    finally:
        try:
            for line in stats.summary_lines():
                aa_logger.info(line)
        except Exception:
            pass
        aa_logger.removeHandler(log_capture)
        aa_logger.setLevel(previous_level)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        if decision_classifier is not None:
            try:
                decision_classifier.close()
            except Exception:
                pass

    finished_at = time.time()
    snap, cm = _snapshot()
    if not total:
        total = int(snap.get("images_total", 0) or 0)
    done_count = int(snap.get("images_done", 0) or 0)
    failed_count = _failure_count(snap)
    if not message:
        message = (
            "Reclassification complete."
            if status == "done"
            else "Reclassification failed."
        )
    if zip_file is None and output_folder.is_dir():
        try:
            zip_file = _build_zip(output_folder, zip_path)
        except Exception:
            zip_file = None

    meta = {
        "task": "reclassification",
        "status": status,
        "message": message,
        "error": error,
        "label": job.label,
        "total": total,
        "done": done_count,
        "failed": failed_count,
        "stats": snap,
        "class_map": cm,
        "files": list(files),
        "files_count": len(files),
        "zip_path": str(zip_file) if zip_file else "",
        "resolved": resolved,
        "request": _sanitize_request(request),
        "logs": log_capture.text()[-80000:],
        "started_at": started_at,
        "finished_at": finished_at,
    }
    try:
        run_folder.mkdir(parents=True, exist_ok=True)
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(meta_path)
    except Exception:
        pass

    job.on_event(
        "terminal",
        {
            "status": status,
            "message": message,
            "error": error,
            "zip_path": str(zip_file) if zip_file else None,
            "done": done_count,
            "failed": failed_count,
            "total": total,
            "stats": snap,
            "class_map": cm,
            "files": list(files),
            "logs": log_capture.text(),
        },
    )
