"""Tests for 1..N grid-cell coordinate mode (chat VLM + Decisions API)."""

from __future__ import annotations

from types import SimpleNamespace

from PIL import Image

from grid_coords import (
    grid_cell_to_bbox_1000,
    grid_choice_criteria,
    grid_corners_to_bbox_1000,
    grid_corners_to_fractions,
    grid_detections_to_bboxes,
    parse_grid_cell,
    parse_grid_index,
)


def test_grid_cell_conversions_and_parsing():
    assert grid_cell_to_bbox_1000(1, 1, 10) == [0, 0, 100, 100]
    assert grid_corners_to_bbox_1000(1, 1, 10, 10, 10) == [0, 0, 1000, 1000]
    assert grid_corners_to_bbox_1000(3, 2, 9, 8, 10) == [200, 100, 900, 800]
    # Corner order is normalized.
    assert grid_corners_to_bbox_1000(9, 8, 3, 2, 10) == [200, 100, 900, 800]
    # Single-cell boxes occupy exactly one grid cell.
    assert grid_corners_to_bbox_1000(4, 5, 4, 5, 10) == [300, 400, 400, 500]
    assert grid_corners_to_fractions(1, 1, 5, 5, 10) == (0.0, 0.0, 0.5, 0.5)

    assert parse_grid_cell([3, 7], 10) == (3, 7)
    assert parse_grid_cell("3,7", 10) == (3, 7)
    assert parse_grid_cell({"col": 3, "row": 7}, 10) == (3, 7)
    assert parse_grid_cell([0, 7], 10) is None
    assert parse_grid_cell([11, 7], 10) is None
    assert parse_grid_cell("nope", 10) is None
    assert parse_grid_index("5", 10) == 5
    assert parse_grid_index("Row 5", 10) == 5
    assert parse_grid_index(11, 10) is None


def test_grid_choice_criteria_rows_and_columns():
    rows = grid_choice_criteria(10, "row")
    assert list(rows) == [str(i) for i in range(1, 11)]
    assert "topmost" in rows["1"]
    assert "bottommost" in rows["10"]
    cols = grid_choice_criteria(4, "col")
    assert list(cols) == ["1", "2", "3", "4"]
    assert "leftmost" in cols["1"]
    assert "rightmost" in cols["4"]


def test_grid_detections_to_bboxes_converts_and_passes_through():
    detections = [
        {
            "label": "cat",
            "top_left_cell": [1, 1],
            "bottom_right_cell": [5, 5],
        },
        {
            "label": "dog",
            "top_left_cell": "2,3",
            "bottom_right_cell": "4,6",
        },
        {"label": "bird", "bbox_2d": [10, 20, 30, 40]},
        {"label": "bad", "top_left_cell": [0, 1], "bottom_right_cell": [5, 5]},
        {"label": "single", "top_left_cell": [5, 5], "bottom_right_cell": [5, 5]},
    ]
    converted = grid_detections_to_bboxes(detections, 10)
    assert converted == [
        {"label": "cat", "bbox_2d": [0, 0, 500, 500]},
        {"label": "dog", "bbox_2d": [100, 200, 400, 600]},
        {"label": "bird", "bbox_2d": [10, 20, 30, 40]},
        {"label": "bad", "top_left_cell": [0, 1], "bottom_right_cell": [5, 5]},
        {"label": "single", "bbox_2d": [400, 400, 500, 500]},
    ]


def test_cell_mode_parsing_and_validation_in_detector_helpers():
    import json

    from free_detection.agent.nodes.detector import _parse_detections_with_grid
    from free_detection.agent.parser import parse_detections

    raw = json.dumps(
        [
            {
                "label": "cat",
                "top_left_cell": [2, 3],
                "bottom_right_cell": [8, 9],
            }
        ]
    )
    numeric_pipeline = SimpleNamespace(preprocessing_config={"grid_coords": "numeric"})
    # Raw grid cells are left untouched in numeric mode -> no bbox -> dropped.
    assert _parse_detections_with_grid(raw, numeric_pipeline, ["cat"]) == []

    cell_pipeline = SimpleNamespace(
        preprocessing_config={"grid_coords": "cell", "grid_cells": 10}
    )
    dets = _parse_detections_with_grid(raw, cell_pipeline, ["cat"])
    assert dets == [{"label": "cat", "bbox_2d": [100, 200, 800, 900]}]
    assert parse_detections(raw)[0]["top_left_cell"] == [2, 3]

    bbox_raw = json.dumps([{"label": "cat", "bbox_2d": [0, 0, 500, 500]}])
    assert _parse_detections_with_grid(bbox_raw, cell_pipeline, ["cat"]) == [
        {"label": "cat", "bbox_2d": [0, 0, 500, 500]}
    ]


def test_cell_prompt_rendering_and_realtime_prompt():
    from free_detection.agent.prompts import (
        DEFAULT_DETECTOR_TEMPLATE,
        DEFAULT_JUDGE_TEMPLATE,
        get_realtime_prompt,
        render_detector_prompt,
        render_judge_prompt,
    )

    cell_prompt = render_detector_prompt(
        template=DEFAULT_DETECTOR_TEMPLATE,
        categories=["cat"],
        category_definitions="cat: a feline",
        grid_coords="cell",
        grid_cells=5,
    )
    assert cell_prompt.startswith("You are a precise")
    assert "5 × 5 grid" in cell_prompt
    assert "top_left_cell" in cell_prompt
    assert "bottom_right_cell" in cell_prompt
    assert "{{" not in cell_prompt
    assert "cat: a feline" in cell_prompt

    numeric_prompt = render_detector_prompt(
        template=DEFAULT_DETECTOR_TEMPLATE,
        categories=["cat"],
        category_definitions="",
    )
    assert "top_left_cell" not in numeric_prompt
    assert "bbox_2d" in numeric_prompt

    cell_feedback_prompt = render_detector_prompt(
        template=DEFAULT_DETECTOR_TEMPLATE,
        categories=["cat"],
        category_definitions="cat: a feline",
        feedback="Box #1 shifted slightly right.",
        actions="MODIFY #1 bbox -> [100, 200, 500, 600]\nADD dog at [400, 400, 800, 900]",
        som_proposals=[{"id": 1, "bbox_2d": [100, 100, 300, 300]}],
        grid_coords="cell",
        grid_cells=8,
    )
    assert "top_left_cell" in cell_feedback_prompt
    assert "floor(x / 1000 * 8) + 1" in cell_feedback_prompt
    assert "cell containing `(x1,y1)`" in cell_feedback_prompt
    assert "never `bbox_2d`" in cell_feedback_prompt
    assert "8×8 grid" in cell_feedback_prompt
    assert "never output `bbox_2d`" in cell_feedback_prompt
    assert "{{" not in cell_feedback_prompt

    numeric_feedback_prompt = render_detector_prompt(
        template=DEFAULT_DETECTOR_TEMPLATE,
        categories=["cat"],
        category_definitions="cat: a feline",
        feedback="Box #1 shifted slightly right.",
        actions="MODIFY #1 bbox -> [100, 200, 500, 600]",
    )
    assert "replace its bbox_2d" in numeric_feedback_prompt
    assert "never output grid-cell indices" in numeric_feedback_prompt
    assert "top_left_cell" not in numeric_feedback_prompt

    judge_prompt = render_judge_prompt(
        DEFAULT_JUDGE_TEMPLATE,
        "cat: a feline",
        [{"label": "cat", "bbox_2d": [0, 0, 500, 500]}],
    )
    assert "raw **0–1000 numeric coordinates**" in judge_prompt
    assert "Never emit grid-cell indices" in judge_prompt

    rt_cell = get_realtime_prompt(
        ["cat"],
        grid_coords="cell",
        grid_cells=8,
        category_definitions="cat: a feline",
    )
    assert rt_cell.startswith("You are a precise")
    assert "8 × 8 grid" in rt_cell
    assert "top_left_cell" in rt_cell
    assert "cat: a feline" in rt_cell
    assert "{{" not in rt_cell
    rt_numeric = get_realtime_prompt(["cat"], category_definitions="cat: a feline")
    assert "top_left_cell" not in rt_numeric
    assert "cat: a feline" in rt_numeric
    assert "never output grid-cell indices" in rt_numeric


def test_tile_action_translation_for_numeric_and_cell_feedback():
    from free_detection.agent.nodes.detector import (
        _filter_and_translate_actions_for_tile,
    )

    actions = (
        "MODIFY #1 bbox -> [100, 100, 500, 500]\n"
        "ADD dog at [600, 600, 900, 900]\n"
        "REMOVE #2"
    )
    left_tile = _filter_and_translate_actions_for_tile(
        actions,
        tile_x=0,
        tile_y=0,
        tile_w=500,
        tile_h=1000,
        orig_w=1000,
        orig_h=1000,
    )
    # ADD box lies outside the left tile and is dropped; REMOVE is preserved.
    assert "MODIFY #1 bbox -> [200, 100, 1000, 500]" in left_tile
    assert "ADD dog" not in left_tile
    assert "REMOVE #2" in left_tile

    right_tile = _filter_and_translate_actions_for_tile(
        actions,
        tile_x=500,
        tile_y=0,
        tile_w=500,
        tile_h=1000,
        orig_w=1000,
        orig_h=1000,
    )
    assert "ADD dog at [200, 600, 800, 900]" in right_tile
    assert "MODIFY #1" not in right_tile


def test_draw_premium_grid_cell_mode():
    from free_detection.image_preprocessing import draw_premium_grid

    img = Image.new("RGB", (400, 300), color=(20, 20, 20))
    out = draw_premium_grid(
        img,
        style="standard",
        line_color="red",
        coord_mode="cell",
        grid_cells=10,
    )
    assert out.size == img.size
    assert out.tobytes() != img.tobytes()

    transparent = draw_premium_grid(
        img, style="transparent", coord_mode="cell", grid_cells=5
    )
    assert transparent.size == img.size
    # "none" short-circuits before drawing.
    assert (
        draw_premium_grid(img, style="none", coord_mode="cell").tobytes()
        == img.tobytes()
    )


def test_prep_config_and_cli_grid_flags():
    from interface.viewer_utils import build_prep_config
    from main import parse_args
    from schemes.argument import PipelineConfig

    cfg = PipelineConfig(task="free_detection", images=["img.jpg"])
    assert cfg.prep_grid_coords == "numeric"
    assert cfg.prep_grid_cells == 10
    assert cfg.decision_coord_mode == "box"
    assert cfg.decision_grid_cells == 10

    disabled = build_prep_config(False)
    assert disabled["grid_coords"] == "numeric"
    assert disabled["grid_cells"] == 10
    enabled = build_prep_config(True, prep_grid_coords="cell", prep_grid_cells=12)
    assert enabled["grid_coords"] == "cell"
    assert enabled["grid_cells"] == 12
    disabled_cell = build_prep_config(False, prep_grid_coords="cell", prep_grid_cells=7)
    assert disabled_cell["grid_coords"] == "cell"
    assert disabled_cell["grid_cells"] == 7

    parsed = parse_args(
        [
            "--task",
            "classify",
            "-i",
            "img.jpg",
            "--prep_grid_coords",
            "cell",
            "--prep_grid_cells",
            "8",
            "--decision_coord_mode",
            "grid",
            "--decision_grid_cells",
            "6",
        ]
    )
    assert parsed.prep_grid_coords == "cell"
    assert parsed.prep_grid_cells == 8
    assert parsed.decision_coord_mode == "grid"
    assert parsed.decision_grid_cells == 6


def test_decision_config_grid_fields_and_web_prep_kwargs():
    from api.schemas import PreprocessingOptions
    from api.services.batch_service import _prep_kwargs
    from decisions import DecisionClassifier

    clf = DecisionClassifier.from_config(
        {
            "decision_coord_mode": "grid",
            "decision_grid_cells": 7,
            "decision_model": "cloudflare/clef-flash",
        }
    )
    try:
        assert clf.coord_mode == "grid"
        assert clf.grid_cells == 7
        assert clf.model == "cloudflare/clef-flash"
    finally:
        clf.close()

    opts = PreprocessingOptions(grid_coords="cell", grid_cells=9)
    kwargs = _prep_kwargs(opts.model_dump())
    assert kwargs["prep_grid_coords"] == "cell"
    assert kwargs["prep_grid_cells"] == 9
    defaults = _prep_kwargs(PreprocessingOptions().model_dump())
    assert defaults["prep_grid_coords"] == "numeric"
    assert defaults["prep_grid_cells"] == 10


def test_visuals_and_media_grid_support_cell_mode():
    from api.services.media import grid_image
    from free_detection.agent.visuals import draw_grid

    img = Image.new("RGB", (200, 200), color=(30, 30, 30))
    via_visual = draw_grid(img, coord_mode="cell", grid_cells=4)
    via_media = grid_image(
        img, {"style": "standard", "coord_mode": "cell", "grid_cells": 4}
    )
    assert via_visual.tobytes() != img.tobytes()
    assert via_media.tobytes() != img.tobytes()
