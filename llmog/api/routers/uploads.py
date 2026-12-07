"""Image upload endpoints for batch and draw workflows."""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError

from .. import config
from ..services import media, paths

router = APIRouter(prefix="/api/uploads", tags=["uploads"])

_ALLOWED = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF"}


def _ext_for(fmt: str) -> str:
    return {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
        "BMP": ".bmp",
        "TIFF": ".tiff",
        "GIF": ".gif",
    }.get(fmt.upper(), ".img")


def _item(upload_id: str, folder: Path, name: str, image: Image.Image) -> dict:
    return {
        "id": upload_id,
        "name": name,
        "width": image.size[0],
        "height": image.size[1],
        "url": f"/api/uploads/{upload_id}/source",
        "thumb_url": f"/api/uploads/{upload_id}/thumb",
    }


@router.post("")
async def upload_images(files: List[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    items = []
    for upload in files:
        data = await upload.read()
        if not data:
            continue
        if len(data) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"'{upload.filename}' exceeds {config.MAX_UPLOAD_MB} MB.",
            )
        try:
            probe = Image.open(io.BytesIO(data))
            fmt = (probe.format or "").upper()
            probe.verify()
            image = Image.open(io.BytesIO(data)).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(
                status_code=400,
                detail=f"'{upload.filename}' is not a readable image.",
            )
        if fmt not in _ALLOWED:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format: {fmt or 'unknown'}.",
            )
        if max(image.size) > config.MAX_IMAGE_EDGE:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"'{upload.filename}' is {image.size[0]}×{image.size[1]}; "
                    f"maximum edge is {config.MAX_IMAGE_EDGE}px."
                ),
            )
        folder = paths.new_upload_dir()
        upload_id = folder.name
        image.save(folder / f"original{_ext_for(fmt)}")
        thumb = image.copy()
        thumb.thumbnail((480, 480), Image.Resampling.LANCZOS)
        thumb.save(folder / "thumb.jpg", quality=82)
        original_name = Path(upload.filename or "image").name
        items.append(_item(upload_id, folder, original_name, image))
    if not items:
        raise HTTPException(status_code=400, detail="No valid images were uploaded.")
    return {"items": items}


@router.get("")
def list_uploads() -> dict:
    items = []
    if config.UPLOAD_DIR.is_dir():
        for folder in sorted(config.UPLOAD_DIR.iterdir(), reverse=True):
            if not folder.is_dir():
                continue
            source = paths.resolve_upload(folder.name)
            if source is None:
                continue
            thumb = folder / "thumb.jpg"
            if not thumb.is_file():
                try:
                    img = Image.open(source).convert("RGB")
                    img.thumbnail((480, 480), Image.Resampling.LANCZOS)
                    img.save(thumb, quality=82)
                except Exception:
                    continue
            try:
                with Image.open(source) as img:
                    width, height = img.size
            except Exception:
                continue
            items.append(
                {
                    "id": folder.name,
                    "name": source.name,
                    "width": width,
                    "height": height,
                    "url": f"/api/uploads/{folder.name}/source",
                    "thumb_url": f"/api/uploads/{folder.name}/thumb",
                }
            )
    return {"items": items[:200]}


@router.get("/{upload_id}/source")
def upload_source(upload_id: str):
    source = paths.resolve_upload(upload_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    return FileResponse(source)


@router.get("/{upload_id}/thumb")
def upload_thumb(upload_id: str):
    folder = config.UPLOAD_DIR / upload_id if paths.is_safe_id(upload_id) else None
    if folder is None or not folder.is_dir():
        raise HTTPException(status_code=404, detail="Upload not found.")
    thumb = folder / "thumb.jpg"
    if thumb.is_file():
        return FileResponse(thumb, media_type="image/jpeg")
    source = paths.resolve_upload(upload_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    try:
        img = Image.open(source).convert("RGB")
        img.thumbnail((480, 480), Image.Resampling.LANCZOS)
    except Exception:
        raise HTTPException(status_code=404, detail="Thumbnail unavailable.")
    return Response(media.pil_to_jpeg_bytes(img, max_edge=480), media_type="image/jpeg")


@router.delete("/{upload_id}")
def delete_upload(upload_id: str) -> dict:
    if not paths.is_safe_id(upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload id.")
    folder = config.UPLOAD_DIR / upload_id
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
    return {"ok": True}
