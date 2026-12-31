"""Thread-safe persisted web-console settings.

Settings mirror the Gradio UI defaults so the React console behaves identically.
Secrets (API keys / tunnel token) are masked on read and never sent to the
browser in cleartext except when the user types them.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict

from . import config

_LOCK = threading.RLock()
_SECRET_FIELDS = {
    ("external", "api_key"),
    ("external", "tunnel_token"),
    ("decisions", "api_key"),
    ("datasets", "kaggle_key"),
    ("datasets", "hf_token"),
    ("datasets", "roboflow_api_key"),
}
_MASK = "••••••••"

DEFAULTS: Dict[str, Any] = {
    "endpoint_mode": "local",  # local | external | decisions
    "external": {
        "url": "https://api.openai.com/v1",
        "api_key": "",
        "model": "gpt-4.1",
    },
    "decisions": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "",
        "model": "typesafe/jev-1.14",
        "min_confidence": 0.0,
        "box_min_confidence": 0.5,
        "existence_threshold": 0.5,
        "timeout": 90.0,
        "retries": 3,
        "max_instances": 5,
        "coord_mode": "box",
        "grid_cells": 10,
    },
    "local": {
        "preset": "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
        "backend": "llama_cpp",
        "model": "unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL",
        "port": 8080,
        "host": "0.0.0.0",
        "thinking": False,
        "mtp": True,
        "ctx_size": 10000,
        "parallel_slots": 1,
        "gpu_layers": -1,
        "kv_cache": "q4_0",
        "batch_size": 1024,
        "ubatch_size": 1024,
        "image_min_tokens": 1024,
        "image_max_tokens": 4096,
        "disable_log": False,
        "vllm_tp": 1,
        "vllm_gpu_util": 0.90,
        "vllm_max_seq": 20000,
    },
    "categories": {
        "strategy": "free",
        "preset": "Fabric & Surface Defects",
        "classes": "hole, stain, tear, cut, knot, weaving_defect",
        "definitions": (
            "- hole: missing fabric or puncture\n"
            "- stain: discoloration or surface contaminant\n"
            "- tear: frayed, uneven physical separation\n"
            "- cut: clean sharp slice or incision\n"
            "- knot: raised thread lump or snarl\n"
            "- weaving_defect: uneven thread density or missing yarn"
        ),
    },
    "pipeline": {
        "max_rounds": 1,
        "score_threshold": 8,
        "detector_temp": 0.9,
        "judge_temp": 0.2,
        "concurrency": 16,
        "customize_prompts": False,
        "detector_template": "",
        "judge_template": "",
        "write_yolo_labels": False,
    },
    "draw": {
        "mode": "free",
        "preset": "Fabric & Surface Defects",
        "classes": "hole, stain, tear, cut, knot, weaving_defect",
        "definitions": "",
        "confidence": 20,
        "padding": 10,
        "request_mode": "parallel",
    },
    "realtime": {
        "mode": "free",
        "preset": "General Objects (COCO)",
        "classes": (
            "person, car, bicycle, dog, cat, chair, bottle, laptop, cell_phone, book"
        ),
        "definitions": "",
        "tracker": "CSRT (TrackerCSRT)",
        "same_window": False,
        "motion_gate": True,
        "motion_sensitivity": 1.5,
        "stale_refresh": 3.0,
        "detector_temp": 0.9,
        "sample_interval": 1.0,
    },
    "preprocessing": {
        "enabled": False,
        "short_edge": 1024,
        "pad_square": False,
        "contrast_method": "clahe",
        "gamma": 1.0,
        "denoise_method": "none",
        "sharpen": False,
        "white_balance": False,
        "grid_style": "Standard Red",
        "grid_coords": "numeric",
        "grid_cells": 10,
        "grid_step": 250,
        "grid_line_width": 1,
        "grid_font_size": 0,
        "grid_line_color": "red",
        "grid_line_color_custom": "red",
        "grid_text_color": "white",
        "grid_text_color_custom": "white",
        "grid_backing_color": "black",
        "grid_backing_color_custom": "black",
        "som_enabled": False,
        "tiling_enabled": False,
        "tile_size": 512,
        "tile_overlap": 20,
        "crop_verify_enabled": False,
        "crop_padding": 15,
        "send_pixel_bounds": False,
        "min_pixels": 200704,
        "max_pixels": 4194304,
        "custom_resize_enabled": False,
        "custom_resize_width": 1024,
        "custom_resize_height": 1024,
    },
    "prompts": {
        "customize": False,
        "detector_template": "",
        "judge_template": "",
    },
    "datasets": {
        "kaggle_username": "",
        "kaggle_key": "",
        "hf_token": "",
        "roboflow_api_key": "",
    },
}


def _free_annotation_defaults() -> Dict[str, Any]:
    return {
        "categories": copy.deepcopy(DEFAULTS["categories"]),
        "pipeline": copy.deepcopy(DEFAULTS["pipeline"]),
        "preprocessing": copy.deepcopy(DEFAULTS["preprocessing"]),
        "preset": "custom",
    }


DEFAULTS["free_annotation"] = _free_annotation_defaults()


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (patch or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_file() -> Dict[str, Any]:
    path: Path = config.SETTINGS_FILE
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _migrate_free_annotation(
    stored: Dict[str, Any], merged: Dict[str, Any]
) -> Dict[str, Any]:
    """Seed Batch settings once from legacy shared values when absent."""
    if "free_annotation" in (stored or {}):
        return merged
    merged["free_annotation"] = {
        "categories": copy.deepcopy(merged["categories"]),
        "pipeline": copy.deepcopy(merged["pipeline"]),
        "preprocessing": copy.deepcopy(merged["preprocessing"]),
        "preset": "custom",
    }
    return merged


_stored_settings: Dict[str, Any] = _read_file()
_settings: Dict[str, Any] = _migrate_free_annotation(
    _stored_settings, _deep_merge(DEFAULTS, _stored_settings)
)


def _write_file(data: Dict[str, Any]) -> None:
    path = config.SETTINGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)


def _mask(data: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(data)
    for section, field in _SECRET_FIELDS:
        value = out.get(section, {}).get(field)
        if value:
            out[section][field] = _MASK
    return out


def get_settings(mask: bool = True) -> Dict[str, Any]:
    with _LOCK:
        data = copy.deepcopy(_settings)
    return _mask(data) if mask else data


def get_raw_settings() -> Dict[str, Any]:
    return get_settings(mask=False)


def update_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge ``patch`` into persisted settings.

    Masked secret values are treated as "unchanged" so round-tripping the form
    never overwrites a stored key with bullets.
    """
    with _LOCK:
        global _settings
        cleaned = copy.deepcopy(patch or {})
        for section, field in _SECRET_FIELDS:
            incoming = cleaned.get(section, {}).get(field)
            if incoming == _MASK:
                cleaned.get(section, {}).pop(field, None)
        _settings = _deep_merge(_settings, cleaned)
        _write_file(_settings)
        return _mask(_settings)


def endpoint_config() -> Dict[str, Any]:
    """Resolve the effective endpoint for the core pipeline helpers."""
    with _LOCK:
        mode = _settings.get("endpoint_mode", "local")
        ext = copy.deepcopy(_settings.get("external", {}))
        local = copy.deepcopy(_settings.get("local", {}))
        dec = copy.deepcopy(_settings.get("decisions", {}))
    decision_keys = {
        "use_decision_model": mode == "decisions",
        "decision_base_url": dec.get("base_url", "https://openrouter.ai/api/v1"),
        "decision_api_key": dec.get("api_key", ""),
        "decision_model": dec.get("model", "typesafe/jev-1.14"),
        "decision_min_confidence": dec.get("min_confidence", 0.0),
        "decision_box_min_confidence": dec.get("box_min_confidence", 0.5),
        "decision_existence_threshold": dec.get("existence_threshold", 0.5),
        "decision_timeout": dec.get("timeout", 90.0),
        "decision_retries": dec.get("retries", 3),
        "decision_max_instances": dec.get("max_instances", 5),
        "decision_coord_mode": dec.get("coord_mode", "box"),
        "decision_grid_cells": dec.get("grid_cells", 10),
    }
    if mode == "decisions":
        return {
            "use_external_api": False,
            "ext_api_url": "",
            "ext_api_key": "",
            "ext_model_name": "",
            "local_port": local.get("port", 8080),
            **decision_keys,
        }
    if mode == "external":
        return {
            "use_external_api": True,
            "ext_api_url": ext.get("url", ""),
            "ext_api_key": ext.get("api_key", ""),
            "ext_model_name": ext.get("model", ""),
            "local_port": local.get("port", 8080),
            **{**decision_keys, "use_decision_model": False},
        }
    # Local mode: prefer the live manager (resolve_endpoint does this too), but
    # surface the configured port as a fallback.
    return {
        "use_external_api": False,
        "ext_api_url": "",
        "ext_api_key": "",
        "ext_model_name": "",
        "local_port": local.get("port", 8080),
        **{**decision_keys, "use_decision_model": False},
    }


def get_token() -> str:
    if config.WEB_TOKEN:
        return config.WEB_TOKEN
    token_file = config.WEB_DATA_DIR / "web_token"
    try:
        if token_file.is_file():
            return token_file.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""
