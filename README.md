# 🔍 llmog (LLM Object Detection)

**A library for object detection tasks using LLMs.**

![Preview](https://raw.githubusercontent.com/mohamed-em2m/llmog/main/assets/image.png)

This project implements an iterative **Detector-Judge pipeline**: a VLM "detector" agent proposes bounding boxes, a VLM "judge" agent critiques them against the original image, and the loop repeats with structured feedback until the annotations meet a quality threshold or the round limit is reached.

![Detection Demo](https://raw.githubusercontent.com/mohamed-em2m/llmog/main/assets/results.gif)

## Table of Contents

- [What This Project Can Do For You](#-what-this-project-can-do-for-you)
- [Key Features](#-key-features)
- [Quick Start](#-quick-start)
- [Try It Online](#-try-it-online)
- [Coding Snippets](#️-coding-snippets)
  - [1. Free-Detection CLI](#1-free-detection-cli)
  - [2. Auto-Labeling CLI](#2-auto-labeling-cli---task-auto_label)
  - [3. Whole-Image Classification CLI](#3-whole-image-classification-cli---task-classify)
  - [4. Launching the Web GUI](#4-launching-the-web-gui)
  - [5. YAML Config + CLI Overrides](#5-yaml-config--cli-overrides)
- [Output Structure](#-output-structure)
- [Technology Stack](#️-technology-stack)

---

## 🎯 What This Project Can Do For You

**Stop hand-labeling and let a vision-language model do the heavy lifting.** `llmog` turns any OpenAI-compatible VLM (llama.cpp, vLLM, Ollama, cloud APIs) into a practical object-detection tool for real workflows:

- **Detect anything, zero training** — give it a comma-separated category list (`"person, car, dog"` or `"crack, scratch, dent"`) and it detects those objects in any image, with no fine-tuning, no dataset, and no YOLO weights required.
- **Produce high-quality annotations, automatically** — the built-in judge agent critiques every round of detections and the loop self-corrects, so the final boxes are far more reliable than a single naive VLM pass.
- **Relabel your existing YOLO datasets** — have a binary defect/no-defect dataset? `auto_label` walks every box, asks the VLM to classify each crop into a multi-class label, and writes back an updated `data.yaml` — turning 2-class datasets into rich multi-class ones.
- **Scale to small, hard-to-see objects** — tiling, CLAHE contrast, denoising, sharpening, Set-of-Mark prompting, and crop-verify passes help the VLM find tiny defects that would otherwise be missed.
- **Run on your own hardware** — spin up and manage local `llama-server` or `vLLM` instances directly from the CLI or the web UI; no cloud keys required.

- **Optional typed Decisions backend** — use OpenRouter decision models (e.g. `typesafe/jev-1.14`) for closed-set classification and Box-based detection via `--use_decision_model` or the web console's Decisions endpoint mode, while keeping existing VLM/chat endpoints unchanged.
- **Interact visually** — launch a Gradio web console to batch-test images, watch live per-round annotated results, tweak preprocessing, and download a `.zip` of everything.

### Common use cases

| You want to… | Use this |
|--------------|----------|
| Probe how well a VLM localizes objects before building a production system | `free_detection` on a handful of images |
| Compare detector vs. judge models, prompts, preprocessing, or grid styles side by side | `free_detection` + `--config` YAML |
| Enrich a coarse binary defect dataset into fine-grained labels | `auto_label` |
| Find small defects in industrial parts or microscopy images | `free_detection` + tiling, CLAHE, crop-verify |
| Test Qwen-VL / vLLM vision backends without a GPU workstation | `external` mode pointing at any OpenAI-compatible URL |
| Use a typed closed-set decision model (Jev) instead of a chat VLM | `--use_decision_model` (see `docs/usage.md`) or Decisions endpoint in the web console |

---

## 🌟 Key Features

**Core pipeline**
- **Iterative Refinement Loop** — enhances detection accuracy by feeding visual and text-based critiques back to the detector across multiple rounds.
- **Unified CLI** — a single entry point (`uv run llmog --task ...`) routes to either workflow; the legacy `detection-cli` and `auto-annotation` aliases are kept as shortcuts.
- **YAML Config + CLI Precedence** — every flag can live in a YAML file loaded via `--config`. Explicit CLI flags always win over YAML, which wins over framework defaults.
- **Batch YOLO Auto-Labeling** — `auto_label` mode walks an existing defect/no-defect dataset, asks the VLM to classify each cropped box, accumulates a `class_map`, and updates `data.yaml` in place — with resumable checkpoints and batched I/O.
- **Visual Annotations & Grids** — automatically overlays a customizable 0–1000 coordinate grid on images to aid the VLM's spatial reasoning, and draws lime-green bounding boxes with legible text labels for final detections.
- **Robust File Persistence** — saves the best annotated image, raw JSON detections, and complete round-by-round history for every processed image.

**Advanced image preprocessing & augmentation**
- **Dynamic Resolution Tuning** — custom upscaling target for the short edge, with optional letterbox padding to preserve aspect ratio on square inputs.
- **Contrast & Color Enhancements** — LAB color-space CLAHE, global autocontrast, gamma correction (0.5–2.0), and Gray World white balance correction.
- **Noise Filtering & Sharpening** — bilateral or Non-Local Means (NLM) denoising with edge preservation, plus unsharp mask sharpening.
- **Tiling Engine for Small Objects** — slices high-resolution inputs into overlapping sub-patches, runs sequential detection on each tile, and merges overlapping detections with Non-Maximum Suppression (NMS).
- **Crop & Verify Validation** — runs a second-pass confirmation on cropped candidate coordinates with context padding to reduce hallucinated detections.
- **Set-of-Mark (SoM) Prompting** — classic CV contour detection overlays numbered candidate regions onto the image, turning the spatial regression task into a simpler classification/selection task.
- **Fully Customizable Grid Overlays** — adjustable style (standard, transparent, fine, none), step size, line thickness, font size, and custom colors (line, text, and text-backing box — CSS name or hex).
- **VLM Processor Pixel Bounds** — manually configure `min_pixels` and `max_pixels` request parameters (passed via the API request's `extra_body`) to tune vision encoder resolution and prevent OOMs on backends like vLLM / Qwen-VL.

**Server lifecycle managers (`llmog/servers/`)**
- 🦙 **`LlamaServerManager`** — manage the native `llama-server` binary: ports, context sizes (`--ctx-size`), KV cache quantization (`--cache-type-k`/`--cache-type-v`), parallel request slots, draft models, flash attention, and reasoning toggles.
- 🐍 **`LlamaCppPythonManager`** — the same API surface driven by `llama-cpp-python`'s bundled server (`python -m llama_cpp.server`); pick it with `--server_type llama_cpp_python` and `pip install -e ".[llama-cpp-python]"`.
- ⚡ **`VllmServerManager`** — launch and control local `vLLM` instances with tensor/pipeline parallelism, custom dtypes, prefix caching, and chunked prefill options.

**Gradio web interface**
- 🦙 **Server Management** — start, stop, and monitor multiple local `llama-server` / `vLLM` instances directly within the GUI.
- ⚙️ **Detection Settings** — customize target categories, category definitions, prompt templates, per-role model/server routing, and sampling parameters.
- 🧪 **Batch Test** — upload multiple images, run them sequentially, view live per-round annotated results, and download all outputs as a `.zip` archive.
- 🖼️ **Interactive Preprocessing & Custom Grids** — tweak all resolution scaling, filters, tiling options, grid colors, text sizes, and pixel bounds directly through visual controls.

---

## 🚀 Quick Start

**Requirements:** Python 3.12+, [uv](https://github.com/astral-sh/uv), and (optionally) a CUDA-capable GPU for local inference.

```bash
git clone https://github.com/mohamed-em2m/llmog.git
cd llmog

uv sync
```

**Install one serving backend:**

```bash
uv pip install -e ".[llama-cpp-python]"    # Python binding, ships its own server (--server_type llama_cpp_python)
uv pip install -e ".[llama-cpp]"           # native llama.cpp binary (default; build with ./scripts/install_llama_cpp.sh)
uv pip install -e ".[vllm]"                # vLLM on CUDA (--server_type vllm)
```

---

## 🚀 Try It Online

No local setup required. Run the auto-annotation pipeline directly in the cloud:

| Platform            | Notebook                                                                                                       |
| ------------------- | ---------------------------------------------------------------------------------------------------------------|
| 🔵 **Google Colab** | [**▶️ Open in Colab**](https://colab.research.google.com/drive/1YIKlyTVtRjJdRC5IjCZ39i48ydyt_J5D?usp=sharing)  |
| 🟠 **Kaggle**       | [**▶️ Open in Kaggle**](https://www.kaggle.com/code/elemam/auto-annotation-using-llms/)                        |

> **💡 Tip:** Google Colab is recommended for a quick interactive demo, while Kaggle provides another convenient environment for running the notebook with GPU acceleration.

## 🖥️ Coding Snippets

There is one unified entry point — `llmog` — that dispatches by `--task`. Both workflows also have shortcut aliases that pre-set the right `--task` for you.

> **Single source of truth**: every CLI flag is defined on `llmog/schemes/argument.py:PipelineConfig` (a pydantic v2 model). `llmog/main.py:build_parser` mirrors that model onto an `argparse.ArgumentParser`, and `parse_args()` overlays an optional `--config <yaml>` file before constructing the validated `PipelineConfig`. Both dashed (`--prep-tile-size`) and underscored (`--prep_tile_size`) forms are accepted.

### 1. Free-Detection CLI

Run the detector→judge pipeline on one or more images:

```bash
uv run llmog --task free_detection -i image.jpg -c "person, car, dog"

# Shortcut alias
uv run detection-cli -i image.jpg -c "person, car, dog"
```

#### Common options

| Flag | Description | Default |
|------|-------------|---------|
| `-i`, `--image` | Path to an input image (repeatable for batch processing) | — |
| `-c`, `--categories` | Comma-separated list of object categories to detect | `person, car, bicycle, dog, cat` |
| `-d`, `--definitions` | Optional category definitions to help the VLM distinguish similar categories | — |
| `--detector_model` / `--judge_model` | Models to use for detection and judging | `local-model` for both |
| `--judge_url` | Separate base URL for the judge model | same as `--base_url` |
| `--max_rounds` | Max detector→judge iterations per image | `2` |
| `--score_threshold` | Quality score (0–10) to stop the loop early | `8` |
| `--model` / `--api_key` / `--base_url` / `--server_type` | Single-model name, API key, OpenAI-compatible base URL, backend (`llama_cpp`, `llama_cpp_python`, `vllm`, `external`) | `local-model` / `not-needed` / `http://localhost:8080/v1` / `llama_cpp` |
| `--image_extensions` | Comma-separated extensions to pick up in batch runs | `.jpg,.jpeg,.png` |
| `--dry_run` | Don't call the model or write files; just print the plan | off |
| `-o`, `--output_folder` (also `--output_dir`) | Output directory for results | `./detection_results` |
| `--no_plot` | Skip displaying the matplotlib preview window after completion | off |

#### Preprocessing pipeline options

| Flag | Description | Default |
|------|-------------|---------|
| `--prep_enabled` | Enable image preprocessing | off |
| `--prep_short_edge` | Target size for the short edge of the image | `1024` |
| `--prep_pad_square` | Pad preprocessed image to square with neutral gray | off |
| `--prep_contrast_method` | Contrast enhancement method (`none`, `clahe`, `autocontrast`) | `none` |
| `--prep_gamma` | Gamma correction factor | `1.0` |
| `--prep_denoise_method` | Denoising method (`none`, `bilateral`, `nlm`) | `none` |
| `--prep_sharpen` | Apply unsharp mask sharpening | off |
| `--prep_white_balance` | Apply white balance correction | off |
| `--prep_som_enabled` | Enable Set-of-Mark visual prompting overlay | off |
| `--prep_tiling_enabled` | Enable image tiling for small object detection | off |
| `--prep_tile_size` | Tile size in pixels | `512` |
| `--prep_tile_overlap` | Overlap ratio between tiles | `0.2` |
| `--prep_crop_verify_enabled` | Enable multi-pass Crop & Verify validation pipeline | off |
| `--prep_crop_padding` | Context padding ratio for cropped patches | `0.15` |

#### Custom grid & VLM pixel bounds options

| Flag | Description | Default |
|------|-------------|---------|
| `--prep_grid_style` | Visual grid overlay style (`standard`, `transparent`, `fine`, `none`) | `standard` |
| `--prep_grid_step` | Grid line separation on a 0–1000 scale | `100` |
| `--prep_grid_line_width` | Grid line thickness in pixels | `1` |
| `--prep_grid_font_size` | Grid text label font size (`0` = auto) | `0` |
| `--prep_grid_line_color` | Grid line color — CSS name or hex | `red` |
| `--prep_grid_text_color` | Grid text label color — CSS name or hex | `white` |
| `--prep_grid_backing_color` | Grid text label backing box color — CSS name, hex, or `'none'` | `black` |
| `--prep_send_pixel_bounds` | Send `min_pixels`/`max_pixels` in the OpenAI-compatible API request payload | off |
| `--prep_min_pixels` | VLM `min_pixels` parameter passed to the model processor | `200704` |
| `--prep_max_pixels` | VLM `max_pixels` parameter passed to the model processor | `4194304` |

Example running CLAHE, NMS tiling, a custom blue grid, and custom Qwen-VL pixel bounds:

```bash
uv run llmog --task free_detection \
  -i industrial_part.jpg \
  -c "crack, scratch, dent" \
  --prep_enabled \
  --prep_contrast_method clahe \
  --prep_tiling_enabled \
  --prep_tile_size 512 \
  --prep_tile_overlap 0.25 \
  --prep_grid_line_color "blue" \
  --prep_grid_step 50 \
  --prep_send_pixel_bounds \
  --prep_min_pixels 200704 \
  --prep_max_pixels 2097152 \
  -o ./inspection_results
```

### 2. Auto-Labeling CLI (`--task auto_label`)

Walk an existing YOLO-format dataset (binary defect/no-defect), re-classify each annotated crop with a VLM, accumulate a class map, and persist the updated `data.yaml`.

```bash
uv run llmog --task auto_label \
    --train_image imgs/ --train_label lbls/ \
    --yaml_path data.yaml \
    --model local-model \
    -o ./out

# Shortcut alias
uv run auto-annotation --train_image imgs/ --train_label lbls/ \
    --yaml_path data.yaml --model local-model -o ./out
```

> Full reference: `uv run llmog --help` (every flag mirrors a `PipelineConfig` field in `llmog/schemes/argument.py`).

#### Auto-label-specific options

| Flag | Description | Default |
|------|-------------|---------|
| `--train_image` | Folder containing the training images (required) | — |
| `--train_label` | Folder containing the YOLO `.txt` label files (required) | — |
| `--yaml_path` | Path to the dataset's `data.yaml` (required) | — |
| `--image_extensions` | Comma-separated image extensions to process | `.jpg,.jpeg,.png` |
| `--init_class_map` | Initialize the class map from the YAML's `names` list | off |
| `--conf_threshold` | Confidence (1–5); boxes at or below this are also logged to a `*_low_confidence.json` for manual review | `2` |
| `--class_mode` (`strict`/`hybrid`/`free`) | How tightly the crop classifier is bound to known classes: `strict` locks to the class list (unknown → `none`), `hybrid` reuses known names but may discover new ones, `free` names whatever it sees | `strict` (unified CLI) / `hybrid` (standalone `auto-annotation`) |
| `--class_definitions` | Per-class descriptions to help the classifier (plain text, or path to a `.txt`/`.md` file) — merged over `data.yaml` descriptions | — |
| `--preset` | Built-in preset populating definitions (`fabric_defects`, `coco`, `road_traffic`, `retail_packaging`, `pcb_defects`) — used only when neither `data.yaml` nor CLI provides descriptions | — |
| `--height` / `--width` | Crop resize dimensions in pixels (aspect-ratio-preserving letterbox via `preprocess_custom_resize`) | `1024` / `1024` |
| `--image_size` (alias `--image-size`) | Square crop size, YOLO-style `imgsz`: sets **both** `--height` and `--width` (takes precedence) | — (e.g. `--image_size 640`) |
| `--none_labels` (alias `--none-labels`) | Comma-separated labels treated as "no detection". Matching is case-insensitive; spaces/dashes normalize to underscores (`No Detection` → `no_detection`) | `none,no_detection,nodetection,no_defect,background,unknown,negative,normal` |
| `--drop_none` (default ON) / `--keep_none` (alias `--no_drop_none`) | Drop none-like boxes (write **no** YOLO line → empty prediction) vs. keep them as regular classes (legacy) | `drop_none=True` |
| `--inplace_saving` | Write relabeled `.txt` files back over the originals | off (writes to `--output_folder`) |
| `--num_samples` | Only process this many images (sanity-check run) | — |
| `--shuffle` / `--seed` | Shuffle image order with a fixed seed | off / `42` |
| `--start_index` / `--end_index` | 0-based `[start, end)` slice of the image list — useful for splitting a large dataset across multiple runs/machines | — |
| `--batch_size` | Images per batch; each finished batch is checkpointed so resumed runs can skip it | `0` (disabled) |
| `--max_workers` | Thread-pool size for concurrent image processing (raise for remote APIs) | `1` |
| `--model` / `--api_key` / `--base_url` / `--server_type` | Relabeler model name, API key, OpenAI-compatible base URL, backend (`llama_cpp`, `llama_cpp_python`, `vllm`, `external`) | `local-model` / `not-needed` / `http://localhost:8080/v1` / `llama_cpp` |
| `--dry_run` | Don't call the model or write files; just print the plan | off |
| `--resume` | Legacy per-file resume (skip if output `.txt` already exists) | off |
| `--auto_resume` (default on) / `--no_auto_resume` | Resume from `<output_folder>/.checkpoint.json` after an interrupted run; pass `--no_auto_resume` to start fresh | on |

Crop size + empty-prediction example:

```bash
# 640px square crops; "none"-like crops produce empty .txt files (YOLO "no objects")
uv run llmog --task auto_label \
    --train_image imgs/ --train_label lbls/ \
    --yaml_path data.yaml --model local-model -o ./out \
    --image_size 640

# Custom none vocabulary + keep legacy behavior (none becomes a real class)
uv run llmog --task auto_label \
    --train_image imgs/ --train_label lbls/ \
    --yaml_path data.yaml --model local-model -o ./out \
    --none_labels "none,empty,background" --keep_none
```

### 3. Whole-Image Classification CLI (`--task classify`)

Classify full images (no boxes) into `single`, `multi`, or `top_k` predictions, with CSV and/or YOLO-cls outputs.
`--class_mode` works exactly as in auto-label: `strict` locks to `--categories` (else `none`), `hybrid` may discover new classes, `free` names whatever it sees.

```bash
uv run llmog --task classify -i img1.jpg -i img2.jpg \
    -c "hole, stain, tear" --classification_mode single -o ./cls_out

uv run llmog --task classify --input_folder imgs/ \
    -c "car, truck, pedestrian" --classification_mode top_k --top_k 3 \
    --output_format both -o ./cls_out
```

| Flag | Description | Default |
|------|-------------|---------|
| `-i`, `--image` (repeatable) / `--input_folder` | Images to classify (both can be combined) | — |
| `-c`, `--categories` | Candidate class list | `person, car, bicycle, dog, cat` |
| `--classification_mode` (`single`/`multi`/`top_k`) | `single` → one best class; `multi` → all above `--multi_threshold`; `top_k` → top-K ranked | `single` |
| `--top_k` | Ranked predictions to return in `top_k` mode | `3` |
| `--multi_threshold` | Confidence cutoff 0–100 for `multi` mode | `50.0` |
| `--class_mode` (`strict`/`hybrid`/`free`) | Binding to `--categories` (see above) | `strict` |
| `--class_definitions` / `--preset` | Per-class help text or built-in preset (`fabric_defects`, `coco`, `road_traffic`, `retail_packaging`, `pcb_defects`) | — |
| `--output_format` (`csv`/`yolo`/`both`) | `csv` → `predictions.csv`; `yolo` → YOLO-cls `.txt` files; `both` → both | `csv` |
| `--classification_temperature` / `--classification_max_tokens` | Sampling temperature / max tokens for the classifier call | `0.2` / `1024` |
| `-o`, `--output_folder` | Output directory | `./detection_results` |

### Decisions API backend (optional)

Decision models (for example `typesafe/jev-1.14`) answer typed questions
(Choice/Noul/Box) instead of generating chat text. Enable the optional backend
with `--use_decision_model`; existing VLM/chat paths are unchanged:

```bash
# Closed-set whole-image classification
uv run llmog --task classify --use_decision_model \
    -i img1.jpg -c "hole, stain, tear" --classification_mode top_k --top_k 3

# Single-pass Box detection (Jev 1.14+ only)
uv run llmog --task free_detection --use_decision_model \
    -i image.jpg -c "crack, scratch"

# Crop/region relabeling (auto_label, web Draw/Batch/Realtime)
uv run llmog --task auto_label --use_decision_model \
    --train_image imgs/ --train_label lbls/ --yaml_path data.yaml -o ./out
```

Set `--decision_api_key` (or `OPENROUTER_API_KEY`) and optionally
`--decision_model`, `--decision_base_url`, `--decision_box_min_confidence`,
`--decision_existence_threshold`, `--decision_min_confidence`,
`--decision_timeout` and `--decision_retries`. Decision models are closed-set
only (`class_mode=free` and open-world `*` are rejected), Box detection needs a
Jev 1.14+ model, and `--use_batch_api` is incompatible (no Decisions Batch
API). See [`docs/usage.md`](docs/usage.md) for details.

### 4. Launching the Web GUI

The project ships two web interfaces that share the same Python detection
engine.

**React console (primary)** — modern, responsive, served by FastAPI with an
optional free Cloudflare Tunnel:

```bash
./scripts/setup_web.sh        # deps + token + frontend build + cloudflared
./scripts/start_web.sh        # local + public https://<random>.trycloudflare.com
```

Useful variants:

```bash
./scripts/start_web.sh --no-tunnel   # local only
./scripts/start_web.sh --no-auth     # disable token auth
./scripts/dev_web.sh                 # hot-reload frontend + backend
```

Full details (routes, configuration, API, security, troubleshooting) are in
[`docs/web.md`](docs/web.md).

**Gradio console (legacy, still supported)**:

```bash
uv run detection-gui
```

Options:

| Flag | Description | Default |
|------|-------------|---------|
| `--host` | Host to bind the Gradio server to | `0.0.0.0` |
| `--port` | Port to run the server on | `7860` |
| `--share` | Create a public Gradio share link | off |
| `--no-queue` | Disable Gradio's request queue | off |

Example:

```bash
uv run detection-gui --port 7861 --share
```

### 5. YAML Config + CLI Overrides

Any field on `PipelineConfig` can live in a YAML file loaded by `--config`. A fully-commented example is at [`examples/config.example.yaml`](https://github.com/mohamed-em2m/llmog/blob/main/examples/config.example.yaml).

```yaml
# pipeline.yaml
task: free_detection
categories: "crack, scratch, dent"
max_rounds: 5
score_threshold: 9
output_folder: ./yaml_out
prep_enabled: true
prep_contrast_method: clahe
prep_tiling_enabled: true
```

```bash
# YAML provides defaults; CLI flags override only what they explicitly set.
uv run llmog --task free_detection --config pipeline.yaml -i img.jpg --max_rounds 2
# → max_rounds == 2             (CLI won)
# → score_threshold == 9        (from YAML)
# → output_folder == ./yaml_out (from YAML)
# → prep_enabled == true        (from YAML)

# Full example: detect on the included sample config
uv run llmog --config examples/config.example.yaml
```

---

## 📁 Output Structure

### `free_detection` task

For every image processed, a dedicated subdirectory is created under `--output_folder`:

```
detection_results/
├── summary.json             # Per-image status, best round + score
└── [image_name]/
    ├── best_annotated.jpg    # Best annotated image with lime-green bounding boxes
    ├── best_detections.json  # Final parsed JSON detections
    └── history.json          # Complete round-by-round scores, detections, and feedback
```

### `auto_label` task

Relabeled `.txt` files (YOLO format with the discovered class IDs) plus a checkpoint and an updated `data.yaml`:

```
out/
├── labels/                 # (when not using --inplace_saving)
│   ├── img_0001.txt
│   └── ...
├── .checkpoint.json        # Auto-resume state (only if --auto_resume is on)
└── data.yaml                # Updated copy with the discovered class_map
```

---

## 🛠️ Technology Stack

- **Core Logic**: Python 3.12+, Pillow (PIL) for image manipulation, OpenCV (`opencv-python`) for CLAHE/contour/bilateral processing, Matplotlib for rendering.
- **VLM Integrations**: OpenAI Python SDK, compatible with any OpenAI-style endpoint (`llama-server`, vLLM, Ollama, etc.), with support for custom payloads via `extra_body`.
- **Web UI**: Gradio.
- **Environment & Package Management**: `uv`, Setuptools.

---

*Repository: [mohamed-em2m/llmog](https://github.com/mohamed-em2m/llmog) — a framework for testing LLMs on object grounding.*
*Docs: [github.com/mohamed-em2m/llmog/tree/main/docs](https://github.com/mohamed-em2m/llmog/tree/main/docs)*
