"""Image upload endpoints for batch and draw workflows."""

from __future__ import annotations

import asyncio
import shutil
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image

from .. import config
from ..services import batch_service, image_dataset, media, paths, upload_store

router = APIRouter(prefix="/api/uploads", tags=["uploads"])


@router.post("")
async def upload_images(
    files: List[UploadFile] = File(...),
    group: str | None = Form(None),
    dedupe: bool = Form(True),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    group_value = (group or "").strip()[:80]
    items = []
    errors: List[str] = []
    deduplicated_count = 0
    for upload in files:
        name = upload.filename or "image"
        data = await upload.read()
        if not data:
            errors.append(f"'{name}' is empty.")
            continue
        if len(data) > config.MAX_UPLOAD_BYTES:
            errors.append(f"'{name}' exceeds {config.MAX_UPLOAD_MB} MB.")
            continue
        source = {"type": "upload", "name": name}
        if group_value:
            source["group"] = group_value
        try:
            item = await asyncio.to_thread(
                upload_store.store_image_bytes, data, name, source, dedupe=dedupe
            )
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if item.get("deduplicated"):
            deduplicated_count += 1
        items.append(item)
    if not items:
        detail = errors[0] if errors else "No valid images were uploaded."
        raise HTTPException(status_code=400, detail=detail)
    return {
        "items": items,
        "errors": errors,
        "received": len(files),
        "deduplicated_count": deduplicated_count,
    }


@router.get("")
def list_uploads() -> dict:
    limit = max(200, config.MAX_IMPORT_FILES)
    return {"items": upload_store.list_uploads(limit=limit)}


@router.get("/{upload_id}/source")
def upload_source(upload_id: str):
    source = paths.resolve_upload(upload_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    return FileResponse(source)


@router.get("/{upload_id}/thumb")
def upload_thumb(upload_id: str):
    if not paths.is_safe_id(upload_id):
        raise HTTPException(status_code=404, detail="Upload not found.")
    folder = config.UPLOAD_DIR / upload_id
    item = upload_store.item_for_folder(folder)
    if item is None:
        raise HTTPException(status_code=404, detail="Upload not found.")
    thumb = folder / paths.UPLOAD_THUMB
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
    if batch_service.upload_in_use(upload_id):
        raise HTTPException(
            status_code=409,
            detail="Image is used by a queued or running batch. Wait for it to finish first.",
        )
    if image_dataset.upload_in_use(upload_id):
        raise HTTPException(
            status_code=409,
            detail="Image belongs to a saved image dataset. Delete that dataset first.",
        )
    folder = config.UPLOAD_DIR / upload_id
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
    return {"ok": True}
