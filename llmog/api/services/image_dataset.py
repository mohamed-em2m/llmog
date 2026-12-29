"""Managed image datasets and transient image-folder validation.

Image datasets group existing managed uploads into a named, validated source
that can be selected by the Free annotation task. Server-side single-folder
sources are validated and referenced directly without creating a dataset.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlsplit

from PIL import Image, UnidentifiedImageError

from .. import config
from . import dataset_import, paths, upload_store

_SAFE_ID_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def _datasets_dir() -> Path:
    return Path(config.WEB_DATA_DIR) / "image_datasets"


def _safe_id(value: str) -> bool:
    return bool(value) and all(ch in _SAFE_ID_CHARS for ch in value)


def _meta_path(dataset_id: str) -> Path:
    return _datasets_dir() / dataset_id / "meta.json"


def _write_meta(record: Dict[str, Any]) -> None:
    path = _meta_path(record["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_meta(dataset_id: str) -> Optional[Dict[str, Any]]:
    if not _safe_id(dataset_id):
        return None
    path = _meta_path(dataset_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("id") != dataset_id:
        return None
    return data


def _public(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": record["id"],
        "kind": "images",
        "name": record.get("name") or record["id"],
        "source_type": record.get("source_type") or "path",
        "source": record.get("source") or "",
        "root_path": "",
        "yaml_path": "",
        "image_extensions": "",
        "created_at": record.get("created_at") or 0,
        "validated_at": record.get("validated_at") or 0,
        "eligible_images": int(record.get("eligible_images") or 0),
        "total_boxes": 0,
        "total_label_files": 0,
        "classes": [],
        "splits": [],
    }


def _name_from_source(source: str) -> str:
    raw = (source or "").strip()
    if raw.lower().startswith(("http://", "https://")):
        path = unquote(urlsplit(raw).path)
        name = Path(path).name
        if name:
            return Path(name).stem or name
    stripped = raw.rstrip("/\\")
    name = Path(stripped).name if stripped else ""
    if name:
        return Path(name).stem or name
    return "dataset"


def _validate_image_file(path: Path) -> bool:
    try:
        size = path.stat().st_size
        if size <= 0 or size > config.MAX_UPLOAD_BYTES:
            return False
        with Image.open(path) as image:
            fmt = (image.format or "").upper()
            width, height = image.size
            image.verify()
        return (
            fmt in upload_store.ALLOWED_FORMATS
            and max(width, height) <= config.MAX_IMAGE_EDGE
        )
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def _scan_image_folder(
    raw: str,
    *,
    recursive: bool = True,
    max_items: Optional[int] = None,
    enforce_batch_limit: bool = True,
) -> Dict[str, Any]:
    root = paths.resolve_allowed_path(raw, expect="dir")
    batch_limit = max(1, config.MAX_BATCH_IMAGES)
    if enforce_batch_limit:
        requested = (
            batch_limit
            if max_items is None
            else max(1, min(int(max_items), batch_limit))
        )
        ceiling = requested
    else:
        ceiling = (
            max(1, int(max_items))
            if max_items is not None
            else max(10_000, batch_limit * 10)
        )
        requested = ceiling
    images: List[Path] = []
    skipped_invalid = 0
    skipped_symlink = 0
    truncated = False

    if recursive:
        walker = os.walk(root, followlinks=False)
    else:
        walker = [
            (
                str(root),
                [],
                [child.name for child in sorted(root.iterdir()) if child.is_file()],
            )
        ]

    stop = False
    for current, dirs, files in walker:
        dirs[:] = sorted(name for name in dirs if not name.startswith("."))
        for dirname in list(dirs):
            if (Path(current) / dirname).is_symlink():
                skipped_symlink += 1
                dirs.remove(dirname)
        for file_name in sorted(files):
            if file_name.startswith("."):
                continue
            path = Path(current) / file_name
            if path.suffix.lower() not in upload_store.IMAGE_EXTS:
                continue
            if path.is_symlink():
                skipped_symlink += 1
                continue
            if not _validate_image_file(path):
                skipped_invalid += 1
                continue
            images.append(path)
            if enforce_batch_limit and len(images) > requested:
                raise ValueError(
                    f"Folder contains more than {requested} supported images. "
                    f"Split it or raise LLMOG_MAX_BATCH_IMAGES."
                )
            if not enforce_batch_limit and len(images) >= ceiling:
                truncated = True
                stop = True
                break
        if stop:
            break

    if not images:
        raise ValueError(
            f"No readable supported images found in '{raw}'. "
            "Expected .jpg, .jpeg, .png, .webp, .bmp, .tif/.tiff or .gif files."
        )
    images.sort(key=lambda item: item.relative_to(root).as_posix().lower())
    return {
        "root_path": str(root),
        "name": root.name or "images",
        "images": [str(item) for item in images],
        "eligible_images": len(images),
        "skipped_invalid": skipped_invalid,
        "skipped_symlink": skipped_symlink,
        "truncated": truncated,
    }


def inspect_image_folder(
    raw: str, *, recursive: bool = True, max_items: Optional[int] = None
) -> Dict[str, Any]:
    """Validate a server image folder and return its transient summary.

    Scanning does not enforce the per-run batch limit so large folders stay
    validatable and can be sampled/subset in the UI instead of failing here.
    """
    ceiling = max(10_000, config.MAX_BATCH_IMAGES * 10)
    if max_items is not None:
        ceiling = max(1, int(max_items))
    scanned = _scan_image_folder(
        raw,
        recursive=recursive,
        max_items=ceiling,
        enforce_batch_limit=False,
    )
    return {
        "task": "free_annotation",
        "path": scanned["root_path"],
        "name": scanned["name"],
        "eligible_images": scanned["eligible_images"],
        "total_boxes": 0,
        "total_label_files": 0,
        "classes": [],
        "splits": [],
        "skipped_invalid": scanned["skipped_invalid"],
        "skipped_symlink": scanned["skipped_symlink"],
        "truncated": scanned["truncated"],
        "max_batch_images": config.MAX_BATCH_IMAGES,
    }


def resolve_image_folder(
    raw: str,
    *,
    recursive: bool = True,
    enforce_limit: bool = True,
    scan_cap: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve a transient server folder into image file paths for a batch."""
    if enforce_limit:
        scanned = _scan_image_folder(
            raw,
            recursive=recursive,
            max_items=(scan_cap if scan_cap is not None else config.MAX_BATCH_IMAGES),
            enforce_batch_limit=True,
        )
    else:
        ceiling = (
            scan_cap
            if scan_cap is not None
            else max(10_000, config.MAX_BATCH_IMAGES * 10)
        )
        scanned = _scan_image_folder(
            raw,
            recursive=recursive,
            max_items=ceiling,
            enforce_batch_limit=False,
        )
    return {
        "source": scanned["root_path"],
        "name": scanned["name"],
        "images": scanned["images"],
        "eligible_images": scanned["eligible_images"],
        "truncated": scanned["truncated"],
    }


def create_dataset_from_uploads(name: str, upload_ids: List[str]) -> Dict[str, Any]:
    """Create a reusable managed image dataset from existing upload IDs."""
    seen: set[str] = set()
    ids: List[str] = []
    for raw_id in upload_ids:
        upload_id = str(raw_id or "").strip()
        if not upload_id or upload_id in seen:
            continue
        if paths.resolve_upload(upload_id) is None:
            raise ValueError(f"Upload '{upload_id}' was not found.")
        seen.add(upload_id)
        ids.append(upload_id)
    if not ids:
        raise ValueError("Select at least one uploaded image.")
    cap = max(1, min(config.MAX_IMPORT_FILES, config.MAX_BATCH_IMAGES))
    if len(ids) > cap:
        raise ValueError(
            f"Too many images for one dataset ({len(ids)}); maximum is {cap}."
        )
    clean_name = (name or "").strip()[:120] or "Uploaded images"
    return _create_dataset(
        {"items": [{"id": upload_id} for upload_id in ids]},
        name=clean_name,
        source_type="upload",
        source=clean_name,
    )


def _items_from_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = result.get("all_items")
    if not isinstance(raw, list):
        raw = result.get("items") or []
    items: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id") or "")
        if not item_id or item_id in seen:
            continue
        seen.add(item_id)
        items.append(item)
    return items


def _create_dataset(
    result: Dict[str, Any],
    *,
    name: str,
    source_type: str,
    source: str,
) -> Dict[str, Any]:
    items = _items_from_result(result)
    if not items:
        raise ValueError("No valid images were found in the selected source.")
    dataset_id = uuid.uuid4().hex[:12]
    now = time.time()
    record = {
        "id": dataset_id,
        "name": name or _name_from_source(source),
        "source_type": source_type or "path",
        "source": source,
        "created_at": now,
        "validated_at": now,
        "image_ids": [str(item["id"]) for item in items],
        "eligible_images": len(items),
    }
    _write_meta(record)
    return _public(record)


def import_image_dataset(
    source: str,
    *,
    source_type: str = "auto",
    provider: str = "auto",
    recursive: bool = True,
    max_items: Optional[int] = None,
    version: str = "",
    format: str = "",
    revision: str = "",
    subpath: str = "",
    token: str = "",
    username: str = "",
    save_credentials: bool = False,
) -> Dict[str, Any]:
    result = dataset_import.import_source(
        source,
        source_type=source_type,
        provider=provider,
        recursive=recursive,
        max_items=max_items,
        version=version,
        format=format,
        revision=revision,
        subpath=subpath,
        token=token,
        username=username,
        save_credentials=save_credentials,
    )
    source_kind = str(result.get("provider") or result.get("source_type") or "path")
    return _create_dataset(
        result,
        name=_name_from_source(source),
        source_type=source_kind,
        source=str(result.get("source") or source),
    )


async def import_image_archive_upload(
    upload: Any, *, max_items: Optional[int] = None
) -> Dict[str, Any]:
    filename = getattr(upload, "filename", "") or "images.zip"
    result = await dataset_import.import_archive_upload(upload, max_items=max_items)
    return _create_dataset(
        result,
        name=Path(filename).stem or "images",
        source_type="archive",
        source=filename,
    )


def _resolve_record_items(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    ids = record.get("image_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError("Image dataset is empty.")
    items: List[Dict[str, Any]] = []
    missing = 0
    for raw_id in ids:
        upload_id = str(raw_id)
        if not paths.is_safe_id(upload_id):
            raise ValueError("Image dataset contains an invalid upload id.")
        folder = Path(config.UPLOAD_DIR) / upload_id
        item = upload_store.item_for_folder(folder) if folder.is_dir() else None
        if item is None or paths.resolve_upload(upload_id) is None:
            missing += 1
            continue
        items.append(item)
    if missing:
        raise ValueError(
            f"{missing} image(s) in this dataset are missing from managed storage. "
            "Re-import the dataset or delete it."
        )
    return items


def validate_image_dataset(dataset_id: str) -> Dict[str, Any]:
    record = _read_meta(dataset_id)
    if record is None:
        raise ValueError("Dataset not found. Re-import or choose another dataset.")
    items = _resolve_record_items(record)
    record = dict(record)
    record["eligible_images"] = len(items)
    record["validated_at"] = time.time()
    _write_meta(record)
    return _public(record)


def get_image_dataset(dataset_id: str) -> Dict[str, Any]:
    return validate_image_dataset(dataset_id)


def list_image_datasets() -> List[Dict[str, Any]]:
    root = _datasets_dir()
    if not root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        record = _read_meta(folder.name)
        if record:
            items.append(_public(record))
    items.sort(key=lambda item: item.get("created_at") or 0, reverse=True)
    return items


def resolve_image_dataset(
    dataset_id: str, *, enforce_limit: bool = True
) -> Dict[str, Any]:
    record = _read_meta(dataset_id)
    if record is None:
        raise ValueError("Dataset not found. Re-import or choose another dataset.")
    items = _resolve_record_items(record)
    if enforce_limit and len(items) > config.MAX_BATCH_IMAGES:
        raise ValueError(
            f"Dataset has {len(items)} images; max batch size is {config.MAX_BATCH_IMAGES}."
        )
    return {
        "dataset_id": record["id"],
        "name": record.get("name") or record["id"],
        "image_ids": [str(item["id"]) for item in items],
        "eligible_images": len(items),
    }


def delete_image_dataset(dataset_id: str) -> None:
    if _read_meta(dataset_id) is None:
        raise ValueError("Dataset not found.")
    shutil.rmtree(_datasets_dir() / dataset_id, ignore_errors=False)


def upload_in_use(upload_id: str) -> bool:
    root = _datasets_dir()
    if not root.is_dir():
        return False
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        record = _read_meta(folder.name)
        if not record:
            continue
        if upload_id in {str(item) for item in (record.get("image_ids") or [])}:
            return True
    return False
