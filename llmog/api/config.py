"""Runtime configuration for the web console (env vars + paths)."""

from __future__ import annotations

import os
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# ── Server ────────────────────────────────────────────────────────────────
HOST = os.environ.get("LLMOG_WEB_HOST", "127.0.0.1")
PORT = _env_int("LLMOG_WEB_PORT", 8000)

# Token auth is optional. When set, /api/* (except health/auth) requires it.
WEB_TOKEN = (os.environ.get("LLMOG_WEB_TOKEN") or "").strip()

# ── Storage ───────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIST = Path(os.environ.get("LLMOG_WEB_DIST", PROJECT_ROOT / "web" / "dist"))
RUNS_DIR = Path(os.environ.get("LLMOG_RUNS_DIR", PROJECT_ROOT / "gui_runs"))
WEB_DATA_DIR = Path(os.environ.get("LLMOG_WEB_DATA", PROJECT_ROOT / ".web_data"))
UPLOAD_DIR = WEB_DATA_DIR / "uploads"
IMPORT_TMP_DIR = WEB_DATA_DIR / "import_tmp"
VIDEO_JOB_DIR = WEB_DATA_DIR / "video_jobs"
SETTINGS_FILE = WEB_DATA_DIR / "web_settings.json"
SESSION_COOKIE = "llmog_web_session"
TUNNEL_URL_FILE = WEB_DATA_DIR / "tunnel_url"

# ── Limits ────────────────────────────────────────────────────────────────
MAX_UPLOAD_MB = _env_int("LLMOG_MAX_UPLOAD_MB", 64)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_BATCH_IMAGES = _env_int("LLMOG_MAX_BATCH_IMAGES", 200)
MAX_IMAGE_EDGE = 4096
MAX_IMPORT_MB = _env_int("LLMOG_MAX_IMPORT_MB", 512)
MAX_IMPORT_BYTES = MAX_IMPORT_MB * 1024 * 1024
MAX_IMPORT_FILES = _env_int("LLMOG_MAX_IMPORT_FILES", MAX_BATCH_IMAGES)
# YOLO dataset archive import limits (URLs / uploaded archives).
MAX_YOLO_DATASET_MB = _env_int("LLMOG_MAX_YOLO_DATASET_MB", 2048)
MAX_YOLO_DATASET_BYTES = MAX_YOLO_DATASET_MB * 1024 * 1024
MAX_YOLO_EXTRACTED_MB = _env_int("LLMOG_MAX_YOLO_EXTRACTED_MB", 4096)
MAX_YOLO_EXTRACTED_BYTES = MAX_YOLO_EXTRACTED_MB * 1024 * 1024
MAX_YOLO_ARCHIVE_ENTRIES = _env_int("LLMOG_MAX_YOLO_ARCHIVE_ENTRIES", 50000)

# Dataset path / URL import controls.
ALLOW_LOCAL_IMPORT = _env_bool("LLMOG_ALLOW_LOCAL_IMPORT", True)
ALLOW_PRIVATE_IMPORT_URLS = _env_bool("LLMOG_IMPORT_ALLOW_PRIVATE_URLS", False)
_import_roots_raw = [
    item.strip()
    for item in os.environ.get("LLMOG_IMPORT_ROOTS", "").split(os.pathsep)
    if item.strip()
]
IMPORT_ROOTS = (
    [Path(item).expanduser().resolve() for item in _import_roots_raw]
    if _import_roots_raw
    else [PROJECT_ROOT.resolve()]
)

# Dataset provider credentials (optional UI-saved values override these).
KAGGLE_USERNAME = (os.environ.get("KAGGLE_USERNAME") or "").strip()
KAGGLE_KEY = (os.environ.get("KAGGLE_KEY") or "").strip()
KAGGLE_API_TOKEN = (os.environ.get("KAGGLE_API_TOKEN") or "").strip()
HF_TOKEN = (
    os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
).strip()
ROBOFLOW_API_KEY = (os.environ.get("ROBOFLOW_API_KEY") or "").strip()


def ensure_dirs() -> None:
    for path in (
        WEB_DATA_DIR,
        UPLOAD_DIR,
        IMPORT_TMP_DIR,
        VIDEO_JOB_DIR,
        RUNS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def public_url() -> str:
    """Return the public tunnel URL, if one is configured or active."""
    env_url = os.environ.get("LLMOG_PUBLIC_URL", "").strip()
    if env_url:
        return env_url
    try:
        return TUNNEL_URL_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
