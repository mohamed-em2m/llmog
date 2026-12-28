"""Decision-model object detection using Jev Box + Noul questions."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Sequence

from .client import DecisionsError, model_supports_box
from .images import (
    answer_box,
    answer_probability,
    box_question,
    image_to_pil,
    noul_question,
    prepare_image_for_decisions,
)

logger = logging.getLogger("llmog.decisions")


def _detect_prepared(
    classifier: Any,
    prepared: Any,
    categories: Sequence[str],
    definitions: str,
) -> List[Dict[str, Any]]:
    context = "Locate each requested object in the attached image."
    if (definitions or "").strip():
        context += "\nCategory definitions:\n" + definitions.strip()
    state = [context, prepared.image_part()]
    questions: Dict[str, Any] = {}
    for idx, cat in enumerate(categories):
        questions[f"exists_{idx}"] = noul_question(
            f"Does the image contain a {cat}?",
            criteria={
                "true": f"A {cat} is clearly visible in the image.",
                "false": f"No {cat} is visible in the image.",
            },
        )
        questions[f"box_{idx}"] = box_question(f"the {cat} in the image")

    response = classifier.client.request(
        state=state, questions=questions, model=classifier.model
    )
    answers = response.get("answers") if isinstance(response, dict) else None
    if not isinstance(answers, dict):
        raise DecisionsError("Decisions API returned no answers for detection request.")

    detections: List[Dict[str, Any]] = []
    for idx, cat in enumerate(categories):
        prob = answer_probability(answers.get(f"exists_{idx}"))
        if prob is None or prob < classifier.existence_threshold:
            continue
        box_answer = answer_box(answers.get(f"box_{idx}"))
        if box_answer is None:
            continue
        if box_answer["confidence"] < classifier.box_min_confidence:
            continue
        bbox = prepared.box_to_bbox_1000(box_answer["box"])
        if bbox is None:
            continue
        detections.append({"label": cat, "bbox_2d": bbox, "confidence": round(prob, 3)})
    return detections


def detect_image_with_decisions(
    classifier: Any,
    image: Any,
    categories: Sequence[str],
    definitions: str = "",
    *,
    use_tiling: bool = False,
    tile_size: int = 512,
    tile_overlap: float = 0.2,
) -> List[Dict[str, Any]]:
    """Run Box+Noul detection (optionally tiled) and return 0-1000 boxes."""
    cats = [str(c).strip() for c in (categories or []) if str(c).strip()]
    if not cats:
        raise ValueError("Decision-model detection requires at least one category.")
    if "*" in cats:
        raise ValueError(
            "Decision-model detection requires explicit categories; open-world '*' "
            "is not supported because Box questions need a target description."
        )
    model = getattr(classifier, "model", "")
    if model and not model_supports_box(model):
        raise ValueError(
            "Box questions require typesafe/jev-1.14 (or ~typesafe/jev-latest); "
            f"{model!r} does not support Box detection. Choose a Jev 1.14+ model."
        )

    if not use_tiling:
        prepared = prepare_image_for_decisions(image)
        return _detect_prepared(classifier, prepared, cats, definitions)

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
        tile_dets = _detect_prepared(classifier, prepared, cats, definitions)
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
