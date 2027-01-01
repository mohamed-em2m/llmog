"""Pydantic request/response schemas for the web API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

DEFAULT_IMAGE_EXTENSIONS = ".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff,.gif"


# ── Auth ──────────────────────────────────────────────────────────────────
class LoginRequest(BaseModel):
    token: str = ""


# ── Settings ──────────────────────────────────────────────────────────────
class SettingsPatch(BaseModel):
    endpoint_mode: Optional[Literal["local", "external", "decisions"]] = None
    external: Optional[Dict[str, Any]] = None
    decisions: Optional[Dict[str, Any]] = None
    local: Optional[Dict[str, Any]] = None
    categories: Optional[Dict[str, Any]] = None
    pipeline: Optional[Dict[str, Any]] = None
    free_annotation: Optional[Dict[str, Any]] = None
    draw: Optional[Dict[str, Any]] = None
    realtime: Optional[Dict[str, Any]] = None
    preprocessing: Optional[Dict[str, Any]] = None
    prompts: Optional[Dict[str, Any]] = None
    datasets: Optional[Dict[str, Any]] = None


class EndpointTestRequest(BaseModel):
    url: str
    api_key: str = ""
    model: str = ""
    mode: str = "external"


# ── Server ────────────────────────────────────────────────────────────────
class ServerStartRequest(BaseModel):
    backend: str = "llama_cpp"
    model: str = "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL"
    host: str = "0.0.0.0"
    port: int = 8080
    thinking: bool = False
    mtp: bool = True
    ctx_size: int = 10000
    parallel_slots: int = 1
    gpu_layers: int = -1
    kv_cache: str = "q4_0"
    batch_size: int = 1024
    ubatch_size: int = 1024
    image_min_tokens: int = 1024
    image_max_tokens: int = 4096
    disable_log: bool = False
    vllm_tp: int = 1
    vllm_gpu_util: float = 0.90
    vllm_max_seq: int = 20000


# ── Preprocessing ─────────────────────────────────────────────────────────
class PreprocessingOptions(BaseModel):
    enabled: bool = False
    short_edge: int = 1024
    pad_square: bool = False
    contrast_method: str = "clahe"
    gamma: float = 1.0
    denoise_method: str = "none"
    sharpen: bool = False
    white_balance: bool = False
    grid_style: str = "Standard Red"
    grid_coords: str = "numeric"
    grid_cells: int = 10
    grid_step: int = 250
    grid_line_width: int = 1
    grid_font_size: int = 0
    grid_line_color: str = "red"
    grid_line_color_custom: str = "red"
    grid_text_color: str = "white"
    grid_text_color_custom: str = "white"
    grid_backing_color: str = "black"
    grid_backing_color_custom: str = "black"
    som_enabled: bool = False
    tiling_enabled: bool = False
    tile_size: int = 512
    tile_overlap: float = 20
    crop_verify_enabled: bool = False
    crop_padding: float = 15
    send_pixel_bounds: bool = False
    min_pixels: int = 200704
    max_pixels: int = 4194304
    custom_resize_enabled: bool = False
    custom_resize_width: int = 1024
    custom_resize_height: int = 1024


# ── Batch ─────────────────────────────────────────────────────────────────
class BatchRunRequest(BaseModel):
    images: List[str] = Field(default_factory=list, description="Upload IDs")
    dataset_id: Optional[str] = Field(
        default=None, description="Managed image dataset id"
    )
    folder_path: Optional[str] = Field(
        default=None, description="Server image folder path"
    )
    label: str = ""
    categories: str = ""
    category_definitions: str = ""
    category_strategy: Literal["strict", "hybrid", "free"] = "free"
    max_rounds: int = Field(default=1, ge=1, le=10)
    score_threshold: int = Field(default=8, ge=1, le=10)
    detector_temp: float = Field(default=0.9, ge=0, le=2)
    judge_temp: float = Field(default=0.2, ge=0, le=2)
    concurrency: int = Field(default=16, ge=1, le=64)
    customize_prompts: bool = False
    detector_template: str = ""
    judge_template: str = ""
    write_yolo_labels: bool = False
    num_samples: Optional[int] = Field(default=None, ge=1)
    shuffle: bool = False
    seed: int = 42
    start_index: int = Field(default=0, ge=0)
    end_index: Optional[int] = Field(default=None, ge=1)
    preprocessing: PreprocessingOptions = Field(default_factory=PreprocessingOptions)


class DatasetFromUploadsRequest(BaseModel):
    name: str = ""
    upload_ids: List[str] = Field(min_length=1)


class FolderValidateRequest(BaseModel):
    task: Literal["free_annotation", "reclassification"]
    path: str = Field(min_length=1, description="Server folder path")
    image_extensions: str = DEFAULT_IMAGE_EXTENSIONS


class YoloDatasetImportRequest(BaseModel):
    source: str = Field(min_length=1, description="Server dataset path or archive URL")
    source_type: Literal["auto", "path", "url"] = "auto"
    provider: Literal["auto", "path", "url"] = "auto"
    image_extensions: str = DEFAULT_IMAGE_EXTENSIONS


class ReclassRunRequest(BaseModel):
    dataset_id: Optional[str] = Field(
        default=None, description="Validated YOLO dataset id"
    )
    folder_path: Optional[str] = Field(
        default=None, description="Server YOLO dataset folder path"
    )
    split: str = "all"
    label: str = ""
    class_mode: Literal["strict", "hybrid", "free"] = "hybrid"
    categories: str = ""
    definitions: str = ""
    init_class_map: bool = True
    conf_threshold: int = Field(default=2, ge=1, le=5)
    max_workers: int = Field(default=1, ge=1, le=64)
    height: int = Field(default=1024, gt=0)
    width: int = Field(default=1024, gt=0)
    image_size: Optional[int] = Field(default=None, gt=0)
    crop_padding_pct: float = Field(default=0.0, ge=0)
    recls_context: Literal["crop", "full_som"] = "crop"
    crop_resize_ratio: Optional[float] = Field(default=None, gt=0)
    min_box_size: int = Field(default=0, ge=0)
    small_box_action: Literal["keep", "drop"] = "keep"
    drop_small_images: bool = True
    drop_none: bool = True
    none_labels: str = (
        "none,no_detection,nodetection,no_defect,background,unknown,negative,normal"
    )
    num_samples: Optional[int] = Field(default=None, ge=1)
    shuffle: bool = False
    seed: int = 42
    start_index: Optional[int] = Field(default=None, ge=0)
    end_index: Optional[int] = Field(default=None, ge=0)
    max_consecutive_failures: int = Field(default=20, ge=1)
    abort_on_server_down: bool = True


class DatasetImportRequest(BaseModel):
    source: str = Field(min_length=1, description="Path, URL or dataset identifier")
    source_type: Literal["auto", "path", "url"] = "auto"
    provider: Literal["auto", "path", "url", "kaggle", "huggingface", "roboflow"] = (
        "auto"
    )
    recursive: bool = True
    max_items: Optional[int] = Field(default=None, ge=1)
    version: str = ""
    format: str = ""
    revision: str = ""
    subpath: str = ""
    token: str = ""
    username: str = ""
    save_credentials: bool = False


# ── Draw / classify ───────────────────────────────────────────────────────
class Region(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class ClassifyRequest(BaseModel):
    image_base64: str = Field(description="Data URL or bare base64 image")
    regions: List[Region] = Field(default_factory=list)
    classes: str = ""
    definitions: str = ""
    mode: Literal["strict", "hybrid", "free"] = "free"
    confidence: float = 20
    padding: float = 10
    request_mode: Literal["sequential", "parallel", "batched"] = "parallel"


# ── Realtime ──────────────────────────────────────────────────────────────
class RealtimeConfig(BaseModel):
    categories: str = ""
    definitions: str = ""
    strategy: Literal["strict", "hybrid", "free"] = "free"
    tracker: str = "CSRT (TrackerCSRT)"
    motion_gate: bool = True
    motion_sensitivity: float = 1.5
    stale_refresh: float = 3.0
    detector_temp: float = 0.9
    same_window: bool = False
    preprocessing: PreprocessingOptions = Field(default_factory=PreprocessingOptions)


class VideoJobRequest(BaseModel):
    sampling_interval: float = 1.0
    categories: str = ""
    definitions: str = ""
    strategy: Literal["strict", "hybrid", "free"] = "free"
    tracker: str = "ByteTrack"
    detector_temp: float = 0.9
    preprocessing: PreprocessingOptions = Field(default_factory=PreprocessingOptions)


class ImageClassifyRequest(BaseModel):
    upload_ids: List[str] = Field(default_factory=list)
    classes: str = ""
    definitions: str = ""
    class_mode: Literal["strict", "hybrid", "free"] = "strict"
    classification_mode: Literal["single", "multi", "top_k"] = "single"
    top_k: int = 3
    multi_threshold: float = 50.0
    include_none: bool = True
    none_labels: str = (
        "none,no_detection,nodetection,no_defect,background,unknown,negative,normal"
    )
