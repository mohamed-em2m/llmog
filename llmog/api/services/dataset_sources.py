"""Validation helpers for transient single-folder task sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import config
from . import image_dataset, paths, upload_store, yolo_dataset

_MAX_BROWSE_ENTRIES = 500


def _immediate_image_count(folder: Path) -> int:
    try:
        children = list(folder.iterdir())
    except OSError:
        return 0
    count = 0
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            if child.is_file() and child.suffix.lower() in upload_store.IMAGE_EXTS:
                count += 1
        except OSError:
            continue
    return count


def _has_subfolders(folder: Path) -> bool:
    try:
        for child in folder.iterdir():
            if child.name.startswith(".") or child.is_symlink():
                continue
            try:
                if child.is_dir():
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def _folder_entry(folder: Path) -> Dict[str, Any]:
    return {
        "name": folder.name,
        "path": str(folder),
        "image_count": _immediate_image_count(folder),
        "has_subfolders": _has_subfolders(folder),
    }


def browse_folders(raw: Optional[str] = None) -> Dict[str, Any]:
    """List browsable server folders within the configured dataset roots."""
    if not config.ALLOW_LOCAL_IMPORT:
        raise ValueError(
            "Local dataset paths are disabled. Set LLMOG_ALLOW_LOCAL_IMPORT=1 to enable them."
        )
    roots: List[Path] = []
    for root in config.IMPORT_ROOTS:
        try:
            resolved = Path(root).expanduser().resolve(strict=True)
        except (OSError, FileNotFoundError):
            continue
        if resolved.is_dir():
            roots.append(resolved)
    raw_path = (raw or "").strip()
    if not raw_path:
        return {
            "path": "",
            "parent": None,
            "roots": [str(root) for root in roots],
            "max_batch_images": config.MAX_BATCH_IMAGES,
            "folders": [_folder_entry(root) for root in roots][:_MAX_BROWSE_ENTRIES],
        }
    resolved = paths.resolve_allowed_path(raw_path, expect="dir")
    folders: List[Dict[str, Any]] = []
    try:
        children = sorted(resolved.iterdir(), key=lambda item: item.name.lower())
    except OSError as exc:
        raise ValueError(f"Could not read folder '{raw_path}': {exc}")
    for child in children:
        if len(folders) >= _MAX_BROWSE_ENTRIES:
            break
        if child.name.startswith(".") or child.is_symlink():
            continue
        try:
            if not child.is_dir():
                continue
        except OSError:
            continue
        folders.append(_folder_entry(child))
    parent_path: Optional[str] = None
    parent = resolved.parent
    if parent != resolved and any(
        parent == root or parent.is_relative_to(root) for root in roots
    ):
        parent_path = str(parent)
    return {
        "path": str(resolved),
        "parent": parent_path,
        "roots": [str(root) for root in roots],
        "max_batch_images": config.MAX_BATCH_IMAGES,
        "folders": folders,
    }


def validate_folder_source(
    task: str, path: str, image_extensions: Any = None
) -> Dict[str, Any]:
    kind = (task or "").strip().lower()
    raw = (path or "").strip()
    if not raw:
        raise ValueError("Provide a server folder path.")
    if kind == "free_annotation":
        return image_dataset.inspect_image_folder(raw)
    if kind == "reclassification":
        resolved = yolo_dataset.resolve_reclass_folder(
            raw, split="all", image_extensions=image_extensions
        )
        return {
            "task": "reclassification",
            "path": resolved["root_path"],
            "name": resolved["dataset_name"],
            "eligible_images": resolved["eligible_images"],
            "total_boxes": resolved["total_boxes"],
            "total_label_files": resolved["total_label_files"],
            "classes": resolved["classes"],
            "splits": resolved["splits"],
            "yaml_path": resolved["yaml_path"],
            "image_extensions": resolved["image_extensions"],
        }
    raise ValueError("task must be 'free_annotation' or 'reclassification'.")
