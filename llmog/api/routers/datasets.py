"""Dataset import endpoints: server paths, URLs, manifests and archives."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..schemas import DatasetImportRequest, YoloDatasetImportRequest
from ..services import batch_service, dataset_import, yolo_dataset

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
    image_extensions: str = Form(".jpg,.jpeg,.png"),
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
