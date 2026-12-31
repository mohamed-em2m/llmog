"""Image / media encoding helpers shared by API routers."""

from __future__ import annotations

import base64
import io
import re
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

MAX_VIEW_EDGE = 1600

_DATA_URL_RE = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,", re.IGNORECASE)


def pil_to_jpeg_bytes(
    image: Image.Image, max_edge: int = MAX_VIEW_EDGE, quality: int = 88
) -> bytes:
    img = image.convert("RGB")
    if max_edge and max(img.size) > max_edge:
        img = img.copy()
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def pil_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def numpy_rgb_to_jpeg(
    frame: np.ndarray, max_edge: int = 960, quality: int = 85
) -> bytes:
    img = Image.fromarray(frame.astype("uint8"), mode="RGB")
    return pil_to_jpeg_bytes(img, max_edge=max_edge, quality=quality)


def open_image_bytes(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img.convert("RGB")


def decode_base64_image(value: str) -> Image.Image:
    raw = _DATA_URL_RE.sub("", (value or "").strip())
    if not raw:
        raise ValueError("Empty image payload.")
    data = base64.b64decode(raw, validate=False)
    return open_image_bytes(data)


def image_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def annotations_from_rounds(
    rounds: List[Dict[str, Any]], image_size: Tuple[int, int]
) -> List[Dict[str, Any]]:
    from interface.viewer_utils import pipeline_detections_to_annotations

    if not rounds:
        return []
    best = max(rounds, key=lambda r: r.get("score", -1))
    detections = best.get("detections") or []
    return pipeline_detections_to_annotations(detections, image_size)


def grid_image(image: Image.Image, config: Dict[str, Any]) -> Image.Image:
    from free_detection.agent.visuals import draw_grid

    return draw_grid(
        image.convert("RGB"),
        step=int(config.get("step", 250) or 250),
        style=config.get("style", "standard") or "standard",
        line_color=config.get("line_color", "red") or "red",
        line_width=int(config.get("line_width", 1) or 1),
        font_size=int(config.get("font_size", 0) or 0),
        text_color=config.get("text_color", "white") or "white",
        backing_color=config.get("backing_color", "black") or "black",
        coord_mode=config.get("coord_mode", "numeric") or "numeric",
        grid_cells=int(config.get("grid_cells", 10) or 10),
    )
