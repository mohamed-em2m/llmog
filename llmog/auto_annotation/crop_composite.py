"""Helpers for combining crops with full-scene context or tiling multiple crops."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


def build_crop_with_original(
    full_image: np.ndarray,
    crop_image: np.ndarray,
    box_xyxy: Optional[Tuple[int, int, int, int]] = None,
    *,
    target_height: int = 512,
    gap: int = 12,
) -> np.ndarray:
    """Create a side-by-side RGB image: [original scene | cropped box].

    If *box_xyxy* is provided, a subtle highlight rectangle is drawn on the
    original scene so the model can immediately locate the crop.
    """
    h_target = max(64, int(target_height or 512))
    orig = full_image.copy()
    if box_xyxy is not None:
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        cv2.rectangle(orig, (x1, y1), (x2, y2), (255, 64, 64), 3)

    def _fit_height(img: np.ndarray) -> np.ndarray:
        ih, iw = img.shape[:2]
        scale = h_target / float(max(1, ih))
        new_w = max(1, int(round(iw * scale)))
        return cv2.resize(img, (new_w, h_target), interpolation=cv2.INTER_AREA)

    left = _fit_height(orig)
    right = _fit_height(crop_image)
    spacer = np.full((h_target, max(0, int(gap)), 3), 24, dtype=np.uint8)
    return np.concatenate([left, spacer, right], axis=1)


def build_multi_crop_grid(
    crops: Sequence[np.ndarray],
    *,
    cols: Optional[int] = None,
    cell_size: int = 384,
    labels: Optional[Sequence[str]] = None,
    gap: int = 8,
) -> np.ndarray:
    """Tile multiple cropped RGB images into a single labeled contact-sheet grid."""
    if not crops:
        raise ValueError("build_multi_crop_grid requires at least one crop.")
    count = len(crops)
    grid_cols = (
        max(1, int(cols))
        if cols is not None and int(cols) > 0
        else max(1, int(math.ceil(math.sqrt(count))))
    )
    grid_rows = int(math.ceil(count / float(grid_cols)))
    cell = max(64, int(cell_size or 384))
    pad = max(0, int(gap))

    canvas_h = grid_rows * cell + (grid_rows + 1) * pad
    canvas_w = grid_cols * cell + (grid_cols + 1) * pad
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    for idx, crop in enumerate(crops):
        r = idx // grid_cols
        c = idx % grid_cols
        y0 = pad + r * (cell + pad)
        x0 = pad + c * (cell + pad)

        ch, cw = crop.shape[:2]
        scale = min(cell / float(max(1, cw)), cell / float(max(1, ch)))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

        oy = y0 + (cell - nh) // 2
        ox = x0 + (cell - nw) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        tag = labels[idx] if labels and idx < len(labels) else f"#{idx + 1}"
        cv2.rectangle(canvas, (x0 + 4, y0 + 4), (x0 + 60, y0 + 28), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            str(tag)[:8],
            (x0 + 8, y0 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas
