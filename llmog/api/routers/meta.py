"""Static metadata for bootstrapping the React client."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

from .. import config, settings_store
from ..services import dataset_credentials

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health() -> dict:
    return {"ok": True, "service": "llmog-web", "version": "1.0.0"}


@router.get("/meta")
def meta() -> dict:
    from free_detection.detection_pipeline import (
        DEFAULT_DETECTOR_TEMPLATE,
        DEFAULT_JUDGE_TEMPLATE,
    )
    from free_detection.trackers import MultiAlgorithmTracker
    from interface.batch.reclassification import CATEGORY_PRESETS
    from interface.state import MODEL_PRESETS

    return {
        "app_name": "LLM Detection Console",
        "model_presets": MODEL_PRESETS,
        "category_presets": CATEGORY_PRESETS,
        "tracker_algorithms": list(MultiAlgorithmTracker.SUPPORTED_ALGOS),
        "defaults": settings_store.DEFAULTS,
        "prompt_defaults": {
            "detector": DEFAULT_DETECTOR_TEMPLATE,
            "judge": DEFAULT_JUDGE_TEMPLATE,
        },
        "server_backends": [
            {"label": "llama.cpp (native binary)", "value": "llama_cpp"},
            {"label": "llama-cpp-python (bundled server)", "value": "llama_cpp_python"},
            {"label": "vLLM (CUDA)", "value": "vllm"},
        ],
        "kv_cache_types": [
            "f32",
            "f16",
            "bf16",
            "q8_0",
            "q4_0",
            "q4_1",
            "iq4_nl",
            "q5_0",
            "q5_1",
        ],
        "grid_styles": ["standard", "fine", "coarse", "Standard Red"],
        "contrast_methods": ["none", "clahe", "hist_eq", "gamma"],
        "denoise_methods": ["none", "median", "bilateral", "gaussian"],
        "limits": {
            "max_upload_mb": config.MAX_UPLOAD_MB,
            "max_batch_images": config.MAX_BATCH_IMAGES,
            "max_image_edge": config.MAX_IMAGE_EDGE,
            "max_import_mb": config.MAX_IMPORT_MB,
            "max_import_files": config.MAX_IMPORT_FILES,
            "allow_local_import": config.ALLOW_LOCAL_IMPORT,
            "import_roots": [str(root) for root in config.IMPORT_ROOTS],
        },
        "dataset_providers": {
            **dataset_credentials.provider_status(),
            "roboflow_formats": ["coco", "yolov8", "yolov11", "voc", "folder"],
        },
        "sample_image_url": "/api/sample-image",
        "public_url": config.public_url(),
    }


@router.get("/tunnel")
def tunnel() -> dict:
    url = config.public_url()
    return {"url": url, "provider": "cloudflare" if url else ""}


@router.get("/sample-image")
def sample_image():
    path = config.PROJECT_ROOT / "assets" / "image.png"
    if not path.is_file():
        return JSONResponse({"detail": "Sample image not found."}, status_code=404)
    return FileResponse(path, media_type="image/png", filename="sample.png")
