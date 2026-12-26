"""Validation helpers for transient single-folder task sources."""

from __future__ import annotations

from typing import Any, Dict

from . import image_dataset, yolo_dataset


def validate_folder_source(
    task: str, path: str, image_extensions: Any = None
) -> Dict[str, Any]:
    kind = (task or "").strip().lower()
    raw = (path or "").strip()
    if not raw:
        raise ValueError("Provide a server folder path.")
    if kind == "free_annotation":
        return image_dataset.inspect_image_folder(raw)
    if kind == "reclassification":
        resolved = yolo_dataset.resolve_reclass_folder(
            raw, split="all", image_extensions=image_extensions
        )
        return {
            "task": "reclassification",
            "path": resolved["root_path"],
            "name": resolved["dataset_name"],
            "eligible_images": resolved["eligible_images"],
            "total_boxes": resolved["total_boxes"],
            "total_label_files": resolved["total_label_files"],
            "classes": resolved["classes"],
            "splits": resolved["splits"],
            "yaml_path": resolved["yaml_path"],
            "image_extensions": resolved["image_extensions"],
        }
    raise ValueError("task must be 'free_annotation' or 'reclassification'.")
