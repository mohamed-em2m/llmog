"""Safe path helpers for uploads, runs and video jobs."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Optional

from .. import config

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
UPLOAD_META = "meta.json"
UPLOAD_THUMB = "thumb.jpg"


def is_safe_id(value: str) -> bool:
    return bool(value) and bool(_SAFE_ID.match(value))


def read_upload_meta(folder: Path) -> dict:
    try:
        data = json.loads((folder / UPLOAD_META).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def resolve_upload(upload_id: str) -> Optional[Path]:
    """Map an upload id (directory name) to its stored image file."""
    if not is_safe_id(upload_id):
        return None
    folder = config.UPLOAD_DIR / upload_id
    if not folder.is_dir():
        return None
    meta = read_upload_meta(folder)
    stored = Path(str(meta.get("file") or "")).name
    if stored and (folder / stored).is_file():
        return folder / stored
    for child in sorted(folder.iterdir()):
        if (
            child.is_file()
            and not child.name.startswith(".")
            and child.name not in (UPLOAD_THUMB, UPLOAD_META)
        ):
            return child
    return None


def new_upload_dir() -> Path:
    folder = config.UPLOAD_DIR / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def run_dir(run_id: str) -> Optional[Path]:
    if not is_safe_id(run_id):
        return None
    folder = config.RUNS_DIR / f"run_{run_id}"
    return folder if folder.is_dir() else None


def new_video_job_dir() -> Path:
    folder = config.VIDEO_JOB_DIR / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def resolve_allowed_path(raw: str, *, expect: str = "any") -> Path:
    """Resolve a server-local path against the configured dataset roots.

    Shared by dataset import and reclassification so both features enforce the
    same ``LLMOG_ALLOW_LOCAL_IMPORT`` / ``LLMOG_IMPORT_ROOTS`` boundary.
    ``expect`` may be ``"dir"``, ``"file"`` or ``"any"``.
    """
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("Path is required.")
    if not config.ALLOW_LOCAL_IMPORT:
        raise ValueError(
            "Local dataset paths are disabled. Set LLMOG_ALLOW_LOCAL_IMPORT=1 to enable them."
        )
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = config.PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise ValueError(f"Path not found: {raw}")
    except OSError as exc:
        raise ValueError(f"Could not access path '{raw}': {exc}")
    roots = [Path(root).expanduser().resolve() for root in config.IMPORT_ROOTS]
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(root) for root in roots) or "(none)"
        raise ValueError(
            f"Path '{raw}' is outside the allowed dataset roots ({allowed}). "
            "Set LLMOG_IMPORT_ROOTS to allow additional folders."
        )
    if expect == "dir" and not resolved.is_dir():
        raise ValueError(f"Expected a folder: {raw}")
    if expect == "file" and not resolved.is_file():
        raise ValueError(f"Expected a file: {raw}")
    return resolved


def safe_join(base: Path, *parts: str) -> Optional[Path]:
    candidate = base.joinpath(*parts).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        return None
    return candidate
