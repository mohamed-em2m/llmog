"""Decision-model object detection using Jev Count + Box questions."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from grid_coords import (
    grid_choice_criteria,
    grid_corners_to_fractions,
    parse_grid_index,
)

from .client import DecisionsError, model_supports_box
from .images import (
    answer_box,
    answer_choice,
    answer_count,
    box_question,
    choice_question,
    count_question,
    image_to_pil,
    prepare_image_for_decisions,
)

logger = logging.getLogger("llmog.decisions")

DEFAULT_MAX_INSTANCES = 5
DEDUP_IOU_THRESHOLD = 0.5


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _iou_1000(a: Sequence[int], b: Sequence[int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _detection_context(definitions: str, lead: str) -> str:
    context = lead
    if (definitions or "").strip():
        context += "\nCategory definitions:\n" + definitions.strip()
    return context


def _count_instances(
    classifier: Any,
    prepared: Any,
    categories: Sequence[str],
    definitions: str,
    max_instances: int,
) -> List[Dict[str, Any]]:
    """Request 1: ask how many instances of each category are visible."""
    context = _detection_context(
        definitions,
        "Count how many instances of each requested object category are visible "
        "in the attached image.",
    )
    questions: Dict[str, Any] = {}
    for idx, cat in enumerate(categories):
        questions[f"count_{idx}"] = count_question(
            f"How many {cat} are visible in the image?",
            max_count=max_instances,
        )
    response = classifier.client.request(
        state=[context, prepared.image_part()],
        questions=questions,
        model=classifier.model,
    )
    answers = response.get("answers") if isinstance(response, dict) else None
    if not isinstance(answers, dict):
        raise DecisionsError("Decisions API returned no answers for count request.")

    counts: List[Dict[str, Any]] = []
    for idx, cat in enumerate(categories):
        parsed = answer_count(answers.get(f"count_{idx}"), max_instances)
        if parsed is None:
            logger.warning(
                "Decision count answer for category %r was missing or invalid; skipping.",
                cat,
            )
            counts.append({"category": cat, "count": 0, "exists_probability": 0.0})
            continue
        counts.append({"category": cat, **parsed})
    return counts


def _collect_targets(
    counts: Sequence[Dict[str, Any]], threshold: float
) -> List[Tuple[int, Dict[str, Any]]]:
    return [
        (idx, entry)
        for idx, entry in enumerate(counts)
        if entry["count"] > 0 and entry["exists_probability"] >= threshold
    ]


def _choice_and_confidence(
    answer: Any, max_count: int
) -> Tuple[Optional[int], Optional[float]]:
    """Parse a grid Choice answer into (1..N index, confidence)."""
    parsed = answer_choice(answer)
    if parsed is None:
        return None, None
    index = parse_grid_index(parsed.get("choice"), max_count)
    if index is None:
        return None, None
    prob: Optional[float] = None
    probs = parsed.get("probabilities") or {}
    if isinstance(probs, dict):
        target = str(parsed.get("choice")).strip()
        for key, value in probs.items():
            if str(key).strip() != target:
                continue
            try:
                prob = float(value)
            except (TypeError, ValueError):
                prob = None
            break
    if prob is None and parsed.get("confidence") is not None:
        try:
            prob = float(parsed["confidence"])
        except (TypeError, ValueError):
            prob = None
    if prob is None:
        prob = 1.0
    if prob != prob:  # NaN
        prob = 1.0
    return index, max(0.0, min(1.0, prob))


def _select_candidates(
    candidates: Sequence[Dict[str, Any]], count: int
) -> List[Dict[str, Any]]:
    """Keep the highest-confidence non-overlapping candidates (in ordinal order)."""
    ordered = sorted(
        candidates,
        key=lambda d: (d["_box_confidence"], d["confidence"], -d["_order"]),
        reverse=True,
    )
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        if any(
            _iou_1000(cand["bbox_2d"], other["bbox_2d"]) > DEDUP_IOU_THRESHOLD
            for other in kept
        ):
            continue
        kept.append(cand)
        if len(kept) >= count:
            break
    kept.sort(key=lambda d: d["_order"])
    return kept


def _detect_boxes(
    classifier: Any,
    prepared: Any,
    counts: Sequence[Dict[str, Any]],
    definitions: str,
) -> List[Dict[str, Any]]:
    """Request 2: ask one Box question per expected instance."""
    targets = _collect_targets(counts, classifier.existence_threshold)
    if not targets:
        return []

    context = _detection_context(
        definitions,
        "Locate each requested object instance in the attached image and return "
        "a tight box around its visible extent. Coordinates are relative to the "
        "entire attached image frame (including any letterbox padding). When "
        "several instances are requested, number them from left to right.",
    )
    questions: Dict[str, Any] = {}
    for idx, entry in targets:
        cat = entry["category"]
        count = entry["count"]
        for j in range(count):
            if count == 1:
                instruction = f"the {cat} in the image"
            else:
                instruction = (
                    f"the {_ordinal(j + 1)} {cat} from left to right in the image"
                )
            questions[f"box_{idx}_{j}"] = box_question(instruction)

    response = classifier.client.request(
        state=[context, prepared.image_part()],
        questions=questions,
        model=classifier.model,
    )
    answers = response.get("answers") if isinstance(response, dict) else None
    if not isinstance(answers, dict):
        raise DecisionsError("Decisions API returned no answers for detection request.")

    detections: List[Dict[str, Any]] = []
    for idx, entry in targets:
        cat = entry["category"]
        count = entry["count"]
        prob = entry["exists_probability"]
        candidates: List[Dict[str, Any]] = []
        for j in range(count):
            box_answer = answer_box(answers.get(f"box_{idx}_{j}"))
            if box_answer is None:
                continue
            box_conf = float(box_answer["confidence"])
            if box_conf < classifier.box_min_confidence:
                continue
            bbox = prepared.box_to_bbox_1000(box_answer["box"])
            if bbox is None:
                continue
            candidates.append(
                {
                    "label": cat,
                    "bbox_2d": bbox,
                    "confidence": round(prob, 3),
                    "_box_confidence": box_conf,
                    "_order": j,
                }
            )

        # The model may point several ordinal questions at the same object.
        for cand in _select_candidates(candidates, count):
            detections.append(
                {
                    "label": cand["label"],
                    "bbox_2d": cand["bbox_2d"],
                    "confidence": cand["confidence"],
                }
            )
    return detections


def _grid_target_instruction(cat: str, count: int, j: int) -> str:
    if count == 1:
        return f"the {cat} in the image"
    return f"the {_ordinal(j + 1)} {cat} from left to right in the image"


def _detect_grid_boxes(
    classifier: Any,
    prepared: Any,
    counts: Sequence[Dict[str, Any]],
    definitions: str,
) -> List[Dict[str, Any]]:
    """Request 2 (grid mode): row/column Choice questions per instance corner."""
    targets = _collect_targets(counts, classifier.existence_threshold)
    if not targets:
        return []

    n = max(2, int(getattr(classifier, "grid_cells", 10) or 10))
    context = _detection_context(
        definitions,
        f"Consider the entire attached image frame (including any letterbox "
        f"padding) as a conceptual {n} x {n} grid; no grid lines are drawn. "
        f"Rows are numbered 1..{n} from top to bottom and columns 1..{n} from "
        f"left to right, so cell (col,row) = (1,1) is the top-left cell and "
        f"({n},{n}) is the bottom-right cell. Locate each requested object "
        "instance and choose the grid row and column containing its bounding "
        "box: the row/column of its topmost/leftmost visible edge for the "
        "top-left corner, and the row/column of its bottommost/rightmost "
        "visible edge for the bottom-right corner. When several instances are "
        "requested, number them from left to right.",
    )
    row_criteria = grid_choice_criteria(n, "row")
    col_criteria = grid_choice_criteria(n, "col")
    questions: Dict[str, Any] = {}
    for idx, entry in targets:
        cat = entry["category"]
        count = entry["count"]
        for j in range(count):
            what = _grid_target_instruction(cat, count, j)
            questions[f"tl_row_{idx}_{j}"] = choice_question(
                f"Which grid row contains the TOP edge of {what}?",
                row_criteria,
            )
            questions[f"tl_col_{idx}_{j}"] = choice_question(
                f"Which grid column contains the LEFT edge of {what}?",
                col_criteria,
            )
            questions[f"br_row_{idx}_{j}"] = choice_question(
                f"Which grid row contains the BOTTOM edge of {what}?",
                row_criteria,
            )
            questions[f"br_col_{idx}_{j}"] = choice_question(
                f"Which grid column contains the RIGHT edge of {what}?",
                col_criteria,
            )

    response = classifier.client.request(
        state=[context, prepared.image_part()],
        questions=questions,
        model=classifier.model,
    )
    answers = response.get("answers") if isinstance(response, dict) else None
    if not isinstance(answers, dict):
        raise DecisionsError("Decisions API returned no answers for detection request.")

    detections: List[Dict[str, Any]] = []
    for idx, entry in targets:
        cat = entry["category"]
        count = entry["count"]
        prob = entry["exists_probability"]
        candidates: List[Dict[str, Any]] = []
        for j in range(count):
            cells: Dict[str, int] = {}
            confidences: List[float] = []
            valid = True
            for prefix in ("tl_row", "tl_col", "br_row", "br_col"):
                index, choice_conf = _choice_and_confidence(
                    answers.get(f"{prefix}_{idx}_{j}"), n
                )
                if index is None or choice_conf is None:
                    valid = False
                    break
                cells[prefix] = index
                confidences.append(choice_conf)
            if not valid:
                continue
            box_conf = min(confidences) if confidences else 0.0
            if box_conf < classifier.box_min_confidence:
                continue
            fractions = grid_corners_to_fractions(
                cells["tl_col"],
                cells["tl_row"],
                cells["br_col"],
                cells["br_row"],
                n,
            )
            bbox = prepared.fractions_to_bbox_1000(*fractions)
            if bbox is None:
                continue
            candidates.append(
                {
                    "label": cat,
                    "bbox_2d": bbox,
                    "confidence": round(prob, 3),
                    "_box_confidence": box_conf,
                    "_order": j,
                }
            )

        for cand in _select_candidates(candidates, count):
            detections.append(
                {
                    "label": cand["label"],
                    "bbox_2d": cand["bbox_2d"],
                    "confidence": cand["confidence"],
                }
            )
    return detections


def _detect_prepared(
    classifier: Any,
    prepared: Any,
    categories: Sequence[str],
    definitions: str,
    max_instances: int = DEFAULT_MAX_INSTANCES,
) -> List[Dict[str, Any]]:
    counts = _count_instances(
        classifier, prepared, categories, definitions, max_instances
    )
    coord_mode = str(getattr(classifier, "coord_mode", "box") or "box").lower()
    if coord_mode == "grid":
        return _detect_grid_boxes(classifier, prepared, counts, definitions)
    return _detect_boxes(classifier, prepared, counts, definitions)


def detect_image_with_decisions(
    classifier: Any,
    image: Any,
    categories: Sequence[str],
    definitions: str = "",
    *,
    use_tiling: bool = False,
    tile_size: int = 512,
    tile_overlap: float = 0.2,
    max_instances: int | None = None,
) -> List[Dict[str, Any]]:
    """Run count + coordinate detection (optionally tiled) and return 0-1000 boxes.

    With ``coord_mode='grid'`` the second request uses classification-only
    row/column Choice questions, so any Decisions model is accepted.
    """
    cats = [str(c).strip() for c in (categories or []) if str(c).strip()]
    if not cats:
        raise ValueError("Decision-model detection requires at least one category.")
    if "*" in cats:
        raise ValueError(
            "Decision-model detection requires explicit categories; open-world '*' "
            "is not supported because coordinate questions need a target description."
        )
    coord_mode = str(getattr(classifier, "coord_mode", "box") or "box").strip().lower()
    model = getattr(classifier, "model", "")
    if coord_mode != "grid" and model and not model_supports_box(model):
        raise ValueError(
            "Box questions require typesafe/jev-1.14 (or ~typesafe/jev-latest); "
            f"{model!r} does not support Box detection. Choose a Jev 1.14+ model "
            "or use decision_coord_mode='grid'."
        )
    if max_instances is None:
        max_instances = getattr(classifier, "max_instances", DEFAULT_MAX_INSTANCES)
    try:
        max_instances = int(max_instances)
    except (TypeError, ValueError):
        max_instances = DEFAULT_MAX_INSTANCES
    max_instances = max(1, max_instances)

    if not use_tiling:
        prepared = prepare_image_for_decisions(image)
        return _detect_prepared(
            classifier, prepared, cats, definitions, max_instances=max_instances
        )

    from free_detection.image_preprocessing import (
        apply_nms,
        get_image_tiles,
        map_tile_detection_to_original,
    )

    # Tile the *original* RGB input so mapped tile boxes line up with the
    # caller's full-image 0-1000 coordinate space.
    pil = image_to_pil(image)
    orig_w, orig_h = pil.size
    tiles = get_image_tiles(
        pil, tile_size=int(tile_size or 512), overlap_pct=float(tile_overlap or 0.2)
    )
    merged: List[Dict[str, Any]] = []
    for tile in tiles:
        prepared = prepare_image_for_decisions(tile["tile_image"])
        tile_dets = _detect_prepared(
            classifier,
            prepared,
            cats,
            definitions,
            max_instances=max_instances,
        )
        for det in tile_dets:
            mapped = map_tile_detection_to_original(
                det["bbox_2d"],
                tile_x=tile["tile_x"],
                tile_y=tile["tile_y"],
                tile_w=tile["tile_w"],
                tile_h=tile["tile_h"],
                orig_w=orig_w,
                orig_h=orig_h,
            )
            merged.append({**det, "bbox_2d": mapped})
    return apply_nms(merged, iou_threshold=0.5)


def detections_to_raw_text(detections: Sequence[Dict[str, Any]]) -> str:
    """Serialize detections in the raw JSON shape used in history records."""
    clean = [
        {"label": d.get("label"), "bbox_2d": d.get("bbox_2d")}
        for d in detections
        if isinstance(d, dict)
    ]
    return json.dumps(clean)
