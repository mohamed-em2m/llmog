"""Shared helpers for 1..N grid-cell coordinates.

Cells are indexed ``(col, row)`` with ``(1, 1)`` at the top-left and
``(N, N)`` at the bottom-right.  Cell rectangles map linearly onto the
project's standard 0-1000 ``bbox_2d`` coordinate space.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence, Tuple

DEFAULT_GRID_CELLS = 10


def normalize_grid_cells(value: Any, default: int = DEFAULT_GRID_CELLS) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    return max(1, n)


def _parse_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            if value != value:  # NaN
                return None
        except Exception:
            pass
        return int(value)
    text = str(value or "").strip()
    if not text:
        return None
    match = re.search(r"-?\d+", text)
    if not match:
        return None
    return int(match.group(0))


def clamp_grid_cell(value: Any, n: int) -> Optional[Tuple[int, int]]:
    """Clamp a (col, row) value into 1..n, or return None if unparseable."""
    limit = normalize_grid_cells(n)
    if isinstance(value, dict):
        col_raw = value.get("col", value.get("column"))
        row_raw = value.get("row")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        col_raw, row_raw = value[0], value[1]
    elif isinstance(value, str):
        parts = [p for p in re.split(r"[,\s;:()\[\]]+", value) if p]
        if len(parts) < 2:
            return None
        col_raw, row_raw = parts[0], parts[1]
    else:
        return None
    col = _parse_int(col_raw)
    row = _parse_int(row_raw)
    if col is None or row is None:
        return None
    return (max(1, min(limit, col)), max(1, min(limit, row)))


def parse_grid_cell(value: Any, n: int) -> Optional[Tuple[int, int]]:
    """Parse a (col, row) cell value; returns None if malformed/out of range."""
    limit = normalize_grid_cells(n)
    if isinstance(value, dict):
        col_raw = value.get("col", value.get("column"))
        row_raw = value.get("row")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        col_raw, row_raw = value[0], value[1]
    elif isinstance(value, str):
        parts = [p for p in re.split(r"[,\s;:()\[\]]+", value) if p]
        if len(parts) < 2:
            return None
        col_raw, row_raw = parts[0], parts[1]
    else:
        return None
    col = _parse_int(col_raw)
    row = _parse_int(row_raw)
    if col is None or row is None:
        return None
    if not (1 <= col <= limit and 1 <= row <= limit):
        return None
    return (col, row)


def parse_grid_index(value: Any, n: int) -> Optional[int]:
    """Parse a 1..n row/column choice label."""
    limit = normalize_grid_cells(n)
    idx = _parse_int(value)
    if idx is None or not 1 <= idx <= limit:
        return None
    return idx


def grid_cell_to_bbox_1000(col: int, row: int, n: int) -> list[int]:
    limit = normalize_grid_cells(n)
    c = max(1, min(limit, int(col)))
    r = max(1, min(limit, int(row)))
    x1 = int(round((c - 1) * 1000 / limit))
    y1 = int(round((r - 1) * 1000 / limit))
    x2 = int(round(c * 1000 / limit))
    y2 = int(round(r * 1000 / limit))
    return [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)]


def grid_corners_to_fractions(
    tl_col: int,
    tl_row: int,
    br_col: int,
    br_row: int,
    n: int,
) -> Tuple[float, float, float, float]:
    """Convert cell corners into (left, top, right, bottom) image fractions."""
    limit = normalize_grid_cells(n)
    c1 = max(1, min(limit, int(tl_col)))
    r1 = max(1, min(limit, int(tl_row)))
    c2 = max(1, min(limit, int(br_col)))
    r2 = max(1, min(limit, int(br_row)))
    return (
        (min(c1, c2) - 1) / limit,
        (min(r1, r2) - 1) / limit,
        max(c1, c2) / limit,
        max(r1, r2) / limit,
    )


def grid_choice_criteria(n: int, axis: str = "row") -> dict[str, str]:
    """Build Choice criteria labels ``1..N`` for a row or column question."""
    limit = normalize_grid_cells(n)
    criteria: dict[str, str] = {}
    for i in range(1, limit + 1):
        if str(axis).lower().startswith("col"):
            if i == 1:
                desc = "leftmost"
            elif i == limit:
                desc = "rightmost"
            else:
                desc = f"column {i} from the left"
            criteria[str(i)] = f"Column {i} ({desc})."
        else:
            if i == 1:
                desc = "topmost"
            elif i == limit:
                desc = "bottommost"
            else:
                desc = f"row {i} from the top"
            criteria[str(i)] = f"Row {i} ({desc})."
    return criteria


def grid_corners_to_bbox_1000(
    tl_col: int,
    tl_row: int,
    br_col: int,
    br_row: int,
    n: int,
) -> Optional[list[int]]:
    """Convert top-left and bottom-right cell corners into a 0-1000 bbox."""
    left, top, right, bottom = grid_corners_to_fractions(
        tl_col, tl_row, br_col, br_row, n
    )
    x1 = left * 1000
    x2 = right * 1000
    y1 = top * 1000
    y2 = bottom * 1000
    bx1 = max(0, min(1000, int(round(x1))))
    by1 = max(0, min(1000, int(round(y1))))
    bx2 = max(0, min(1000, int(round(x2))))
    by2 = max(0, min(1000, int(round(y2))))
    if bx2 - bx1 < 1 or by2 - by1 < 1:
        return None
    return [bx1, by1, bx2, by2]


def cells_from_item(item: dict, n: int) -> Optional[Tuple[int, int, int, int]]:
    """Extract (tl_col, tl_row, br_col, br_row) from a detection item."""
    if not isinstance(item, dict):
        return None
    tl_raw = item.get("top_left_cell")
    br_raw = item.get("bottom_right_cell")
    if tl_raw is None or br_raw is None:
        cells = item.get("bbox_cells")
        if isinstance(cells, (list, tuple)) and len(cells) == 2:
            tl_raw, br_raw = cells[0], cells[1]
        else:
            corners = item.get("corners")
            if isinstance(corners, dict):
                tl_raw = corners.get("top_left") or corners.get("tl")
                br_raw = corners.get("bottom_right") or corners.get("br")
    tl = parse_grid_cell(tl_raw, n)
    br = parse_grid_cell(br_raw, n)
    if tl is None or br is None:
        return None
    return (tl[0], tl[1], br[0], br[1])


def grid_detections_to_bboxes(
    detections: Sequence[Any], n: int
) -> list[dict]:
    """Convert grid-cell detections to standard bbox_2d detections.

    Items that already have ``bbox_2d`` are passed through unchanged.
    """
    limit = normalize_grid_cells(n)
    converted = []
    for item in detections or []:
        if not isinstance(item, dict):
            converted.append(item)
            continue
        if isinstance(item.get("bbox_2d"), (list, tuple)):
            converted.append(item)
            continue
        cells = cells_from_item(item, limit)
        if cells is None:
            converted.append(item)
            continue
        bbox = grid_corners_to_bbox_1000(*cells, limit)
        if bbox is None:
            continue
        new_item = {k: v for k, v in item.items() if k in ("label", "confidence")}
        new_item["bbox_2d"] = bbox
        converted.append(new_item)
    return converted
