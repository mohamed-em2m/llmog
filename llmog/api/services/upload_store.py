"""Managed upload storage for browser uploads and dataset imports.

Every image gets its own directory under ``config.UPLOAD_DIR`` with a sanitized
original filename, a ``thumb.jpg`` preview and a ``meta.json`` describing the
source. Existing uploads that only contain ``original.<ext>`` remain readable.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .. import config
from . import paths

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF"}
EXT_FOR_FORMAT = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "TIFF": ".tiff",
    "GIF": ".gif",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_RESERVED = {paths.UPLOAD_META, paths.UPLOAD_THUMB}


def ext_for_format(fmt: str) -> str:
    return EXT_FOR_FORMAT.get((fmt or "").upper(), ".img")


def validate_image_bytes(data: bytes, label: str = "image") -> tuple[Image.Image, str]:
    if not data:
        raise ValueError(f"'{label}' is empty.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise ValueError(
            f"'{label}' exceeds {config.MAX_UPLOAD_MB} MB (per-image limit)."
        )
    try:
        probe = Image.open(io.BytesIO(data))
        fmt = (probe.format or "").upper()
        probe.verify()
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise ValueError(f"'{label}' is not a readable image.")
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported image format: {fmt or 'unknown'}.")
    if max(image.size) > config.MAX_IMAGE_EDGE:
        raise ValueError(
            f"'{label}' is {image.size[0]}×{image.size[1]}; "
            f"maximum edge is {config.MAX_IMAGE_EDGE}px."
        )
    return image, fmt


def normalize_display_name(name: str, fallback: str = "image") -> str:
    raw = (name or "").replace("\\", "/")
    parts = [
        part.strip()
        for part in raw.split("/")
        if part.strip() and part.strip() not in (".", "..")
    ]
    cleaned = "/".join(parts) or fallback
    return cleaned[-400:]


def _stored_filename(display_name: str, fmt: str) -> str:
    base = Path(display_name.replace("\\", "/")).name
    stem = Path(base).stem or "image"
    safe_stem = _SAFE_CHARS.sub("_", stem).strip("._-") or "image"
    safe_stem = safe_stem[:80]
    candidate = f"{safe_stem}{ext_for_format(fmt)}"
    if candidate.startswith(".") or candidate in _RESERVED:
        candidate = f"img_{candidate}"
    return candidate


def _item(
    upload_id: str,
    display_name: str,
    image: Image.Image,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": upload_id,
        "name": display_name,
        "width": image.size[0],
        "height": image.size[1],
        "url": f"/api/uploads/{upload_id}/source",
        "thumb_url": f"/api/uploads/{upload_id}/thumb",
        "source": source or {},
    }


def find_by_hash(sha256: str) -> dict[str, Any] | None:
    """Return an existing upload item matching *sha256*, if present."""
    if not sha256 or not config.UPLOAD_DIR.is_dir():
        return None
    for folder in config.UPLOAD_DIR.iterdir():
        if not folder.is_dir():
            continue
        meta = paths.read_upload_meta(folder)
        if str(meta.get("sha256") or "") == sha256:
            return item_for_folder(folder)
    return None


def store_image_bytes(
    data: bytes,
    name: str,
    source: dict[str, Any] | None = None,
    *,
    dedupe: bool = False,
) -> dict[str, Any]:
    display_name = normalize_display_name(name)
    image, fmt = validate_image_bytes(data, display_name)
    digest = hashlib.sha256(data).hexdigest()
    if dedupe:
        existing = find_by_hash(digest)
        if existing is not None:
            return {**existing, "deduplicated": True}
    folder = paths.new_upload_dir()
    upload_id = folder.name
    stored_name = _stored_filename(display_name, fmt)
    (folder / stored_name).write_bytes(data)
    thumb = image.copy()
    thumb.thumbnail((480, 480), Image.Resampling.LANCZOS)
    thumb.save(folder / paths.UPLOAD_THUMB, quality=82)
    meta = {
        "name": display_name,
        "file": stored_name,
        "sha256": digest,
        "width": image.size[0],
        "height": image.size[1],
        "source": source or {},
        "imported_at": time.time(),
    }
    (folder / paths.UPLOAD_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return _item(upload_id, display_name, image, source)


def item_for_folder(folder: Path) -> dict[str, Any] | None:
    source = paths.resolve_upload(folder.name)
    if source is None:
        return None
    meta = paths.read_upload_meta(folder)
    thumb = folder / paths.UPLOAD_THUMB
    width = meta.get("width")
    height = meta.get("height")
    if not thumb.is_file() or not width or not height:
        try:
            with Image.open(source) as img:
                size = img.size
                if not thumb.is_file():
                    preview = img.convert("RGB")
                    preview.thumbnail((480, 480), Image.Resampling.LANCZOS)
                    preview.save(thumb, quality=82)
        except Exception:
            return None
    else:
        size = (int(width), int(height))
    display_name = str(meta.get("name") or source.name)
    meta_source = meta.get("source")
    return {
        "id": folder.name,
        "name": display_name,
        "width": int(width or size[0]),
        "height": int(height or size[1]),
        "url": f"/api/uploads/{folder.name}/source",
        "thumb_url": f"/api/uploads/{folder.name}/thumb",
        "source": meta_source if isinstance(meta_source, dict) else {},
    }


def _upload_sort_key(folder: Path) -> float:
    meta = paths.read_upload_meta(folder)
    try:
        imported = float(meta.get("imported_at") or 0)
    except (TypeError, ValueError):
        imported = 0.0
    if imported > 0:
        return imported
    try:
        return folder.stat().st_mtime
    except OSError:
        return 0.0


def list_uploads(limit: int = 200) -> list[dict[str, Any]]:
    if not config.UPLOAD_DIR.is_dir():
        return []
    folders = [folder for folder in config.UPLOAD_DIR.iterdir() if folder.is_dir()]
    folders.sort(key=_upload_sort_key, reverse=True)
    items: list[dict[str, Any]] = []
    for folder in folders:
        item = item_for_folder(folder)
        if item is not None:
            items.append(item)
        if len(items) >= limit:
            break
    return items


def existing_hashes() -> set[str]:
    hashes: set[str] = set()
    if not config.UPLOAD_DIR.is_dir():
        return hashes
    for folder in config.UPLOAD_DIR.iterdir():
        if not folder.is_dir():
            continue
        digest = paths.read_upload_meta(folder).get("sha256")
        if digest:
            hashes.add(str(digest))
    return hashes


def items_by_hash() -> dict[str, dict[str, Any]]:
    """Map stored content hashes to their upload items."""
    mapping: dict[str, dict[str, Any]] = {}
    if not config.UPLOAD_DIR.is_dir():
        return mapping
    for folder in sorted(config.UPLOAD_DIR.iterdir(), key=lambda item: item.name):
        if not folder.is_dir():
            continue
        meta = paths.read_upload_meta(folder)
        digest = meta.get("sha256")
        if not digest:
            continue
        item = item_for_folder(folder)
        if item is not None:
            mapping[str(digest)] = item
    return mapping
