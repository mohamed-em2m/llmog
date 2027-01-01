"""Draw & Recognize region classification endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from .. import config
from ..schemas import ClassifyRequest, ImageClassifyRequest
from ..services import classify_service, media

router = APIRouter(prefix="/api/classify", tags=["classify"])


@router.post("/regions")
async def classify_regions(payload: ClassifyRequest) -> dict:
    try:
        background = media.decode_base64_image(payload.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")
    if max(background.size) > config.MAX_IMAGE_EDGE:
        raise HTTPException(
            status_code=400,
            detail=f"Image is larger than {config.MAX_IMAGE_EDGE}px.",
        )
    try:
        result = await classify_service.classify_regions(
            background=background,
            regions=[r.model_dump() for r in payload.regions],
            classes_str=payload.classes,
            definitions=payload.definitions,
            mode=payload.mode,
            confidence_threshold=payload.confidence,
            padding=payload.padding,
            request_mode=payload.request_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Classification failed: {exc}")
    return result


@router.post("/images")
async def classify_images(payload: ImageClassifyRequest) -> dict:
    try:
        result = await classify_service.classify_images(
            upload_ids=payload.upload_ids,
            classes_str=payload.classes,
            definitions=payload.definitions,
            class_mode=payload.class_mode,
            classification_mode=payload.classification_mode,
            top_k=payload.top_k,
            multi_threshold=payload.multi_threshold,
            include_none=payload.include_none,
            none_labels=payload.none_labels,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Classification failed: {exc}")
    return result
