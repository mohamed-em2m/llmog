"""Dataset import endpoints: server paths, URLs, manifests and archives."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from ..schemas import (
    DEFAULT_IMAGE_EXTENSIONS,
    DatasetFromUploadsRequest,
    DatasetImportRequest,
    FolderValidateRequest,
    YoloDatasetImportRequest,
)
from ..services import (
    batch_service,
    dataset_import,
    dataset_sources,
    image_dataset,
    yolo_dataset,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("/import")
async def import_dataset(payload: DatasetImportRequest) -> dict:
    try:
        result = await asyncio.to_thread(
            dataset_import.import_source,
            payload.source,
            source_type=payload.source_type,
            provider=payload.provider,
            recursive=payload.recursive,
            max_items=payload.max_items,
            version=payload.version,
            format=payload.format,
            revision=payload.revision,
            subpath=payload.subpath,
            token=payload.token,
            username=payload.username,
            save_credentials=payload.save_credentials,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Import failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"Import failed: {exc}")
    return result


@router.post("/import-upload")
async def import_uploaded_dataset(
    file: UploadFile = File(...),
    max_items: int | None = Form(None),
) -> dict:
    try:
        result = await dataset_import.import_archive_upload(file, max_items=max_items)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Import failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"Import failed: {exc}")
    return result


# ── Transient single-folder validation ───────────────────────────────────


@router.get("/browse-folders")
def browse_server_folders(path: str = Query(default="")) -> dict:
    try:
        return dataset_sources.browse_folders(path)
    except ValueError as exc:
        detail = str(exc)
        status = 403 if "Local dataset paths are disabled" in detail else 400
        raise HTTPException(status_code=status, detail=detail)


@router.post("/folder/validate")
def validate_folder_source(payload: FolderValidateRequest) -> dict:
    try:
        source = dataset_sources.validate_folder_source(
            payload.task,
            payload.path,
            payload.image_extensions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Could not read folder: {exc}")
    return {"source": source}


# ── Managed image datasets (free annotation) ─────────────────────────────


@router.post("/images/import")
def import_image_dataset(payload: DatasetImportRequest) -> dict:
    try:
        dataset = image_dataset.import_image_dataset(
            payload.source,
            source_type=payload.source_type,
            provider=payload.provider,
            recursive=payload.recursive,
            max_items=payload.max_items,
            version=payload.version,
            format=payload.format,
            revision=payload.revision,
            subpath=payload.subpath,
            token=payload.token,
            username=payload.username,
            save_credentials=payload.save_credentials,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset import failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"Dataset import failed: {exc}")
    return {"dataset": dataset}


@router.post("/images/upload")
async def upload_image_dataset(
    file: UploadFile = File(...),
    max_items: int | None = Form(None),
) -> dict:
    try:
        dataset = await image_dataset.import_image_archive_upload(
            file, max_items=max_items
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset upload failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"Dataset upload failed: {exc}")
    return {"dataset": dataset}


@router.post("/images/from-uploads")
async def create_image_dataset_from_uploads(
    payload: DatasetFromUploadsRequest,
) -> dict:
    try:
        dataset = await asyncio.to_thread(
            image_dataset.create_dataset_from_uploads,
            payload.name,
            payload.upload_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset creation failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"Dataset creation failed: {exc}")
    return {"dataset": dataset}


@router.get("/images")
def list_image_datasets() -> dict:
    return {"datasets": image_dataset.list_image_datasets()}


@router.get("/images/{dataset_id}")
def get_image_dataset(dataset_id: str) -> dict:
    try:
        return {"dataset": image_dataset.get_image_dataset(dataset_id)}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/images/{dataset_id}/validate")
def validate_image_dataset(dataset_id: str) -> dict:
    try:
        return {"dataset": image_dataset.validate_image_dataset(dataset_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/images/{dataset_id}")
def delete_image_dataset(dataset_id: str) -> dict:
    if batch_service.dataset_in_use(dataset_id):
        raise HTTPException(
            status_code=409,
            detail="Dataset is in use by a queued or running batch.",
        )
    try:
        image_dataset.delete_image_dataset(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"ok": True}


# ── YOLO datasets (reclassification) ─────────────────────────────────────


@router.post("/yolo/import")
def import_yolo_dataset(payload: YoloDatasetImportRequest) -> dict:
    try:
        dataset = yolo_dataset.import_yolo_source(
            payload.source,
            source_type=payload.source_type,
            provider=payload.provider,
            image_extensions=payload.image_extensions,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset import failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"Dataset import failed: {exc}")
    return {"dataset": dataset}


@router.post("/yolo/upload")
async def upload_yolo_dataset(
    file: UploadFile = File(...),
    image_extensions: str = Form(DEFAULT_IMAGE_EXTENSIONS),
) -> dict:
    try:
        dataset = await yolo_dataset.import_yolo_archive_upload(
            file, image_extensions=image_extensions
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Dataset upload failed: {exc}")
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=502, detail=f"Dataset upload failed: {exc}")
    return {"dataset": dataset}


@router.get("/yolo")
def list_yolo_datasets() -> dict:
    return {"datasets": yolo_dataset.list_yolo_datasets()}


@router.get("/yolo/{dataset_id}")
def get_yolo_dataset(dataset_id: str) -> dict:
    try:
        return {"dataset": yolo_dataset.get_yolo_dataset(dataset_id)}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/yolo/{dataset_id}/validate")
def validate_yolo_dataset(dataset_id: str) -> dict:
    try:
        return {"dataset": yolo_dataset.get_yolo_dataset(dataset_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/yolo/{dataset_id}")
def delete_yolo_dataset(dataset_id: str) -> dict:
    if batch_service.dataset_in_use(dataset_id):
        raise HTTPException(
            status_code=409,
            detail="Dataset is in use by a queued or running reclassification job.",
        )
    try:
        yolo_dataset.delete_yolo_dataset(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"ok": True}
