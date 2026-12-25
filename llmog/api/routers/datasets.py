"""Dataset import endpoints: server paths, URLs, manifests and archives."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..schemas import DatasetImportRequest
from ..services import dataset_import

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
