# Usage

There are three primary ways to drive the project: the unified CLI, the
shortcut entry points, and the Gradio web interface. All configuration flows
through [`PipelineConfig`](api/schemes/argument.md), a pydantic model that is the
single source of truth for every flag.

## Unified CLI

```bash
# Free detection
uv run llmog --task free_detection -i image.jpg -c "person, car, dog"

# Auto-annotation (batch YOLO relabeling)
uv run llmog --task auto_label --train_image imgs/ --train_label lbls/ \
    --yaml_path data.yaml --model local-model -o ./out
```

## Shortcut entry points

The shortcut commands inject the task for you.

```bash
# Single-image detector/judge loop
uv run detection-cli -i image.jpg -c "person, car, dog"

# Batch YOLO relabeling
uv run auto-annotation --train_image imgs/ --train_label lbls/ \
    --yaml_path data.yaml --model local-model -o ./out

# Gradio web interface (default: http://0.0.0.0:7860)
uv run detection-gui
uv run detection-gui --port 7861 --share
```

## Batch detection with preprocessing

```bash
uv run detection-cli \
  -i img1.jpg -i img2.jpg \
  -c "crack, scratch, dent" \
  --prep_enabled --prep_contrast_method clahe \
  --prep_tiling_enabled --prep_tile_size 512 \
  --prep_grid_line_color blue --prep_grid_step 50 \
  -o ./results
```

### Grid-cell coordinate mode

Instead of predicting numeric 0–1000 coordinates, the detector can classify
the cells containing each box's top-left and bottom-right corners on an
`N × N` grid. Cells are ordered `(col, row)` with `(1, 1)` at the top-left and
`(N, N)` at the bottom-right. Results are converted back to standard
`bbox_2d` coordinates, so viewers, judging, tiling, and saved outputs are
unchanged.

```bash
uv run detection-cli -i image.jpg -c "crack, scratch" \
  --prep_grid_coords cell --prep_grid_cells 10 -o ./results
```

- `--prep_grid_coords` — `numeric` (default) or `cell` (uses the grid-cell
  detector/realtime prompts and cell-labelled overlay).
- `--prep_grid_cells` — grid size `N` (`>= 2`, default `10`).

## Mixing a YAML config with CLI overrides

A YAML config file provides base values, and explicit CLI flags always win on
conflict. Precedence is: **pydantic defaults < YAML config < explicit CLI flags**.

```bash
uv run llmog --task free_detection --config pipeline.yaml -i img.jpg --max_rounds 3
```

## Output structure

For each image, a subdirectory under `--output_folder` is created containing:

- `best_annotated.jpg` — the best-scoring round annotated image
- `best_detections.json` — the best round's detections
- `history.json` — the full per-round history

## Pointing at an external OpenAI-compatible endpoint

```bash
uv run detection-cli -i image.jpg -c "person" \
    --base_url http://my-server:8000/v1 --api_key sk-...
```

## OpenRouter Decisions API backend (optional)

The optional Decisions backend calls OpenRouter's typed Decisions API
(`POST {base_url}/decisions`) with decision models such as
`typesafe/jev-1.14` instead of chat completions. It is **closed-set** and
single-pass. Enable it with `--use_decision_model`; existing VLM/chat
endpoints are unaffected when the flag is omitted.

```bash
# Whole-image closed-set classification (Choice for single; per-class Noul
# questions for multi/top_k)
uv run llmog --task classify --use_decision_model \
    -i img1.jpg -c "hole, stain, tear" \
    --classification_mode top_k --top_k 3 -o ./cls_out

# Box-based detection (Jev 1.14+ only; count request + box request, no judge loop)
uv run llmog --task free_detection --use_decision_model \
    -i image.jpg -c "crack, scratch" --decision_max_instances 5 -o ./out

# Crop / region reclassification (auto_label, web Draw / Batch / Realtime)
uv run llmog --task auto_label --use_decision_model \
    --train_image imgs/ --train_label lbls/ --yaml_path data.yaml \
    -o ./out
```

If `--decision_api_key` is omitted, `OPENROUTER_API_KEY` is used. The default
base URL is `https://openrouter.ai/api/v1`.

| Flag | Description | Default |
|------|-------------|---------|
| `--use_decision_model` | Route classification/detection through the Decisions API | off |
| `--decision_base_url` | Base URL (a trailing `/decisions` is stripped) | `https://openrouter.ai/api/v1` |
| `--decision_api_key` | Decisions API key (falls back to `OPENROUTER_API_KEY`) | — |
| `--decision_model` | Decision model id | `typesafe/jev-1.14` |
| `--decision_min_confidence` | Extra confidence floor (0–100) for `multi`/`top_k` classification | `0.0` |
| `--decision_box_min_confidence` | Minimum Box answer confidence (0–1) for detection | `0.5` |
| `--decision_existence_threshold` | Minimum Noul existence probability (0–1) for detection | `0.5` |
| `--decision_max_instances` | Maximum instances requested per category (caps count choices and coordinate questions) | `5` |
| `--decision_coord_mode` | Coordinate questions: `box` (Jev Box questions) or `grid` (row/column Choice questions) | `box` |
| `--decision_grid_cells` | Grid size `N` for `--decision_coord_mode grid` (`>= 2`) | `10` |
| `--decision_timeout` | Request timeout in seconds | `90.0` |
| `--decision_retries` | Attempts on 429/5xx/transport errors | `3` |

Limitations:

- `class_mode=free` is rejected; use `strict` or `hybrid` with an explicit
  class list. In `hybrid`, decision classification behaves like `strict`
  (closed-set; no new class discovery).
- Detection requires explicit categories; open-world `*` is not supported.
- Detection makes two Decisions requests: a Choice count question per category
  (0..`--decision_max_instances`), then coordinate questions per expected
  instance. Duplicate boxes are NMS-deduplicated per category.
- With `--decision_coord_mode box`, coordinates are asked as one Box question
  per expected instance and require a model that supports Box questions
  (Jev 1.14+ or `~typesafe/jev-latest`). Classification-only models fail
  clearly.
- With `--decision_coord_mode grid`, coordinates are asked as four
  classification-only Choice questions per instance (`tl_row`, `tl_col`,
  `br_row`, `br_col`, options `1..N`). Any Decisions model is accepted; each
  corner choice must meet `--decision_box_min_confidence`.
- `--use_batch_api` cannot be combined with `--use_decision_model` (the
  Decisions API has no Batch API equivalent).
- Images are resized/padded to Jev's limits before sending; Box or grid-cell
  coordinates are mapped back to the standard 0–1000 space (accounting for
  letterbox padding in grid mode).


## Parameter reference

Every CLI flag mirrors a `PipelineConfig` field. See the
[`PipelineConfig` reference](api/schemes/argument.md) for the complete list of
fields, defaults, and validators.
