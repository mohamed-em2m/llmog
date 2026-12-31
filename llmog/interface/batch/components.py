"""Batch tab Gradio layout components and UI builders."""

from __future__ import annotations

import os
from typing import Any, Dict
import gradio as gr

from detection_viewer import DetectionViewer
from interface.batch.helpers import render_status_header, render_status_table
from interface.batch.reclassification import CATEGORY_PRESETS
from interface.state import (
    DEFAULT_CONCURRENCY,
    _render_progress_bar,
    _section_title,
)


def toggle_run_btn(is_running: bool):
    """Toggle Run and Cancel button states during pipeline execution."""
    return gr.update(interactive=not is_running), gr.update(interactive=is_running)


def toggle_external_api(use_external: bool):
    """Enable or disable local server vs external API inputs."""
    return (
        gr.update(interactive=not use_external),  # start_server_btn
        gr.update(interactive=not use_external),  # stop_server_btn
        gr.update(interactive=not use_external),  # server_preset
        gr.update(interactive=not use_external),  # server_backend
        gr.update(interactive=not use_external),  # server_model_input
        gr.update(interactive=not use_external),  # server_port_input
        gr.update(interactive=not use_external),  # server_thinking_chk
        gr.update(interactive=not use_external),  # server_mtp_chk
        gr.update(visible=use_external),  # ext_api_group
    )


def on_batch_preset_change(preset_name: str):
    """Populate batch categories and definitions when a domain preset is chosen."""
    preset = CATEGORY_PRESETS.get(preset_name, CATEGORY_PRESETS["Custom / Blank"])
    return (
        gr.update(value=preset["classes"]),
        gr.update(value=preset["defs"]),
    )


def on_batch_strategy_change(strategy: str):
    """Update batch inputs according to the selected category strategy."""
    if strategy == "free":
        return (
            gr.update(
                label="Domain / Focus Hint (Optional)",
                placeholder="e.g. Focus on industrial defects, biological specimens, vehicles... (or leave blank)",
                info="Free Mode: Agent autonomously detects all salient objects/anomalies.",
            ),
            gr.update(
                label="Domain Guidance / Prompt Context (Optional)",
                placeholder="Optional domain context or special instructions...",
                info="Optional domain guidance.",
            ),
            gr.update(visible=False),
        )
    elif strategy == "hybrid":
        return (
            gr.update(
                label="Priority Target Categories (comma-separated)",
                placeholder="e.g. hole, stain, tear, cut",
                info="Hybrid Mode: Target categories are prioritized; agent can discover new anomaly classes.",
            ),
            gr.update(
                label="Category Definitions & Novel Discovery Guidelines",
                placeholder="Definitions for priority categories...",
                info="Definitions for priority categories.",
            ),
            gr.update(visible=True),
        )
    else:  # strict
        return (
            gr.update(
                label="Target Categories (Strict - Comma Separated)",
                placeholder="hole, stain, tear, cut, knot, weaving_defect",
                info="Strict Mode: Agent is restricted strictly to listed categories.",
            ),
            gr.update(
                label="Category Definitions",
                placeholder="Write instructions for categories...",
                info="Category definitions.",
            ),
            gr.update(visible=True),
        )


def _extract_file_path(f: Any) -> str:
    """Safely extract system path from Gradio Upload file objects."""
    if hasattr(f, "name"):
        return f.name
    if isinstance(f, dict):
        return f.get("path") or f.get("name", "")
    return str(f)


def handle_batch_upload(new_files, cur_state):
    """Accumulate UploadButton files into persistent State — fixes transient UploadButton bug.

    Returns ``(upload_state, preview_path, status_header)``.
    """
    if new_files is None:
        count = len(cur_state) if isinstance(cur_state, list) else 0
        if count == 0:
            return (
                cur_state if isinstance(cur_state, list) else [],
                None,
                render_status_header(
                    "Idle — upload images, open sections below if needed, then Run.",
                    state="idle",
                ),
            )
        first = cur_state[0] if cur_state else None
        preview = _extract_file_path(first) if first else None
        return (
            cur_state,
            preview,
            render_status_header(
                f"📥 {count} image(s) queued — ready to Run.", state="idle"
            ),
        )

    to_add = (
        [f for f in new_files if f is not None]
        if isinstance(new_files, (list, tuple))
        else [new_files]
    )
    base = list(cur_state) if isinstance(cur_state, list) else []

    seen = {_extract_file_path(f) for f in base}
    updated = list(base)
    for f in to_add:
        key = _extract_file_path(f)
        if key and key not in seen:
            updated.append(f)
            seen.add(key)

    count = len(updated)
    header = (
        render_status_header(
            f"📥 {count} image(s) queued — ready to Run.", state="idle"
        )
        if count
        else render_status_header(
            "Idle — upload images, open sections below if needed, then Run.",
            state="idle",
        )
    )
    first = updated[0] if updated else None
    preview = _extract_file_path(first) if first else None
    return updated, preview, header


def handle_remove_current_image(file_list, cur_idx):
    """Removes the currently selected image from the queue and selects the nearest image."""
    if not file_list:
        return (
            [],
            None,
            gr.update(choices=[], value=None),
            '<span class="xp-pos">–&hairsp;/&hairsp;–</span>',
            0,
            render_status_header("Idle — queue is empty.", state="idle"),
        )

    updated = list(file_list)
    cur_idx = max(0, min(int(cur_idx or 0), len(updated) - 1))
    updated.pop(cur_idx)

    if not updated:
        return (
            [],
            None,
            gr.update(choices=[], value=None),
            '<span class="xp-pos">–&hairsp;/&hairsp;–</span>',
            0,
            render_status_header("Idle — queue is empty.", state="idle"),
        )

    next_idx = min(cur_idx, len(updated) - 1)
    paths = [_extract_file_path(f) for f in updated]
    choices = [f"{i + 1}: {os.path.basename(p)}" for i, p in enumerate(paths)]
    preview = paths[next_idx]
    pos_html = (
        f'<span class="xp-pos">{next_idx + 1}&hairsp;/&hairsp;{len(paths)}</span>'
    )
    header = render_status_header(
        f"📥 {len(paths)} image(s) queued — ready to Run.", state="idle"
    )

    return (
        updated,
        preview,
        gr.update(choices=choices, value=choices[next_idx]),
        pos_html,
        next_idx,
        header,
    )


def handle_clear_all_images():
    """Wipes the entire image queue and resets viewers."""
    return (
        [],  # upload_state
        None,  # source_image_viewer
        gr.update(choices=[], value=None),  # explorer_image_select
        '<span class="xp-pos">–&hairsp;/&hairsp;–</span>',  # explorer_pos_display
        0,  # selected_img_idx_state
        render_status_header("Idle — queue cleared.", state="idle"),  # pipeline_status
    )


def build_batch_tab() -> Dict[str, Any]:
    """Batch tab — twin symmetric screens with stabilized state tracking."""

    # ── Dedicated State Containers (Prevents flickering & blank overrides) ──
    upload_state = gr.State([])  # Holds uploaded raw file objects/paths
    batch_results_state = gr.State({})  # Holds full output dict per image
    selected_img_idx_state = gr.State(0)  # Pin current active image index
    selected_round_state = gr.State(0)  # Pin current active round index

    with gr.Column():
        # ── TWIN SCREENS: Input (left) | Output (right) — same size (520px) ──
        with gr.Row(
            equal_height=True, elem_classes=["draw-tab-row", "twin-screens-row"]
        ):
            with gr.Column(scale=1, min_width=420, elem_classes=["batch-bottom-col"]):
                source_image_viewer = gr.Image(
                    label="Source Image (Reference)",
                    type="pil",
                    height=520,
                    interactive=False,
                )
            with gr.Column(scale=1, min_width=420, elem_classes=["batch-bottom-col"]):
                best_annotated_viewer = DetectionViewer(
                    label="Detections (Interactive)",
                    panel_title="Detections",
                    list_height=520,
                )

        # ── Explorer transport bar — single horizontal strip ──
        with gr.Group(elem_classes=["batch-explorer-bar", "explorer-nav-top"]):
            with gr.Row(equal_height=True, elem_classes=["explorer-transport"]):
                explorer_first_btn = gr.Button(
                    "⏮",
                    scale=0,
                    size="sm",
                    variant="secondary",
                    elem_classes=["xp-btn", "xp-dim"],
                    min_width=28,
                )
                explorer_prev_btn = gr.Button(
                    "◀",
                    scale=0,
                    size="sm",
                    variant="secondary",
                    elem_classes=["xp-btn"],
                    min_width=28,
                )
                explorer_image_select = gr.Dropdown(
                    label="Image",
                    show_label=False,
                    choices=[],
                    value=None,
                    interactive=True,
                    scale=6,
                    min_width=140,
                    elem_classes=["xp-image-select"],
                )
                explorer_pos_display = gr.HTML(
                    value='<span class="xp-pos">–&hairsp;/&hairsp;–</span>',
                    elem_classes=["xp-pos-wrap"],
                )
                explorer_next_btn = gr.Button(
                    "▶",
                    scale=0,
                    size="sm",
                    variant="secondary",
                    elem_classes=["xp-btn"],
                    min_width=28,
                )
                explorer_last_btn = gr.Button(
                    "⏭",
                    scale=0,
                    size="sm",
                    variant="secondary",
                    elem_classes=["xp-btn", "xp-dim"],
                    min_width=28,
                )
                explorer_round_select = gr.Dropdown(
                    label="Round",
                    show_label=False,
                    choices=[],
                    value=None,
                    interactive=True,
                    scale=2,
                    min_width=96,
                    elem_classes=["xp-round-select"],
                )
                round_score_display = gr.HTML(
                    value='<span class="xp-score">Score: -/10</span>',
                    elem_classes=["xp-score-wrap"],
                )
                show_grid_chk = gr.Checkbox(
                    label="🔲 Grid",
                    value=True,
                    elem_classes=["xp-grid-chk"],
                )

        # ── Compact upload, removal + Run controls ──
        with gr.Row(elem_classes=["btn-group", "upload-run-row"]):
            input_images = gr.UploadButton(
                "📁 Upload Images",
                file_types=["image"],
                file_count="multiple",
                variant="secondary",
                size="sm",
                scale=2,
                elem_id="batch-upload-btn",
            )
            remove_current_btn = gr.Button(
                "🗑️ Remove",
                variant="secondary",
                size="sm",
                scale=1,
            )
            clear_all_btn = gr.Button(
                "🧹 Clear All",
                variant="secondary",
                size="sm",
                scale=1,
            )
            run_btn = gr.Button(
                "▶  Run Batch",
                variant="primary",
                interactive=True,
                scale=3,
            )
            stop_run_btn = gr.Button(
                "⏹  Stop",
                variant="secondary",
                size="sm",
                interactive=False,
                scale=1,
            )

        with gr.Group(elem_classes=["batch-progress-card"]):
            pipeline_status = gr.HTML(
                value=render_status_header(
                    "Idle — upload images, open sections below if needed, then Run.",
                    state="idle",
                )
            )
            progress_html = gr.HTML(value=_render_progress_bar(0, "Idle"))

        # ── ACCORDION 1: Input & Categories ──
        with gr.Accordion(
            "📥 Input & Categories — Strategy, Presets & Definitions", open=False
        ):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    category_strategy = gr.Radio(
                        label="🎯 Category Detection Strategy",
                        choices=[
                            ("🔒 Strict (Closed-Set)", "strict"),
                            ("🔀 Hybrid (Extendable)", "hybrid"),
                            ("🌐 Free (Open-World)", "free"),
                        ],
                        value="free",
                        info="Free: Autonomous open-world detection. Strict: Restricted to listed categories. Hybrid: Priority targets + discover novel.",
                    )
                    category_preset_dropdown = gr.Dropdown(
                        label="📋 Category Domain Presets",
                        choices=list(CATEGORY_PRESETS.keys()),
                        value="Fabric & Surface Defects",
                        interactive=True,
                        visible=False,
                        info="Quickly load target categories & distinguishing definitions.",
                    )
                with gr.Column(scale=1):
                    categories_input = gr.Textbox(
                        label="Domain / Focus Hint (Optional)",
                        placeholder="e.g. Focus on industrial defects, biological specimens, vehicles... (or leave blank)",
                        value="",
                        info="Free Mode: Agent autonomously detects all salient objects/anomalies.",
                    )
                    category_defs_input = gr.Textbox(
                        label="Domain Guidance / Prompt Context (Optional)",
                        placeholder="Optional domain context or special instructions...",
                        lines=4,
                        value="",
                        info="Optional domain guidance.",
                    )

        # ── ACCORDION 2: Pipeline Parameters ──
        with gr.Accordion(
            "⚙️ Pipeline Parameters — Rounds, Thresholds & Concurrency", open=False
        ) as rounds_accordion:
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    rounds_slider = gr.Slider(
                        label="Optimization Max Rounds",
                        minimum=1,
                        maximum=5,
                        step=1,
                        value=1,
                    )
                    score_threshold_slider = gr.Slider(
                        label="Stop Score Threshold (0-10)",
                        minimum=0,
                        maximum=10,
                        step=1,
                        value=8,
                    )
                with gr.Column(scale=1):
                    with gr.Row():
                        det_temp_slider = gr.Slider(
                            label="Detector Temperature",
                            minimum=0.0,
                            maximum=1.5,
                            step=0.05,
                            value=0.9,
                        )
                        jdg_temp_slider = gr.Slider(
                            label="Judge Temperature",
                            minimum=0.0,
                            maximum=1.5,
                            step=0.05,
                            value=0.2,
                        )
                    concurrency_slider = gr.Slider(
                        label="Concurrent Images",
                        info=(
                            "Images processed in parallel. Set 1 for single-slot local server, "
                            "8–32 for external APIs or multi-slot servers."
                        ),
                        minimum=1,
                        maximum=64,
                        step=1,
                        value=DEFAULT_CONCURRENCY,
                    )

        # ── ACCORDION 3: Preprocessing ──
        with gr.Accordion(
            "🎨 Image Preprocessing & Augmentation", open=False
        ) as prep_accordion:
            prep_enabled_chk = gr.Checkbox(
                label="Enable Preprocessing",
                value=False,
                info="Master toggle for all preprocessing steps below.",
            )

            with gr.Group(
                visible=True, elem_classes=["prep-options-group"]
            ) as prep_options_group:
                gr.HTML(_section_title("📐", "Resolution & Padding"))
                prep_short_edge_slider = gr.Slider(
                    label="Target Short Edge (px)",
                    minimum=512,
                    maximum=2048,
                    step=128,
                    value=1024,
                    info="Upscale short edge to at least this value.",
                )
                prep_pad_square_chk = gr.Checkbox(
                    label="Pad to Square",
                    value=False,
                    info="Pad with neutral gray to maintain aspect ratio on square inputs.",
                )

                gr.HTML(_section_title("✂️", "Custom Resize"))
                prep_custom_resize_chk = gr.Checkbox(
                    label="Enable Custom Resize (override short edge)",
                    value=False,
                    info="Resize all images to exact width × height. Overrides the short-edge target.",
                )
                with gr.Row(visible=False) as prep_custom_resize_row:
                    prep_custom_resize_width = gr.Number(
                        label="Target Width (px)",
                        value=1024,
                        precision=0,
                    )
                    prep_custom_resize_height = gr.Number(
                        label="Target Height (px)",
                        value=1024,
                        precision=0,
                    )

                gr.HTML(_section_title("🎨", "Contrast & Color"))
                prep_contrast_dropdown = gr.Dropdown(
                    label="Contrast Correction Method",
                    choices=["none", "clahe", "autocontrast"],
                    value="clahe",
                    interactive=True,
                )
                prep_gamma_slider = gr.Slider(
                    label="Gamma Correction",
                    minimum=0.5,
                    maximum=2.0,
                    step=0.05,
                    value=1.0,
                )
                prep_wb_chk = gr.Checkbox(
                    label="Gray World White Balance Correction",
                    value=False,
                )

                gr.HTML(_section_title("🔇", "Noise & Sharpness"))
                prep_denoise_dropdown = gr.Dropdown(
                    label="Denoising Filter",
                    choices=["none", "bilateral", "nlm"],
                    value="none",
                    interactive=True,
                )
                prep_sharpen_chk = gr.Checkbox(
                    label="Apply Unsharp Mask (Sharpen)", value=False
                )

                gr.HTML(_section_title("🔲", "Coordinate Grid Overlay"))
                prep_grid_dropdown = gr.Dropdown(
                    label="Grid Style",
                    choices=["Standard Red", "transparent", "fine", "none"],
                    value="Standard Red",
                    interactive=True,
                    info="Select standard, semi-transparent, fine 10×10 grid, or disable.",
                )
                prep_grid_coords_dropdown = gr.Dropdown(
                    label="Grid Coordinate Mode",
                    choices=["numeric", "cell"],
                    value="numeric",
                    interactive=True,
                    info="numeric = 0-1000 axes; cell = N×N grid labelled (col,row) 1..N.",
                )
                prep_grid_cells_slider = gr.Slider(
                    label="Grid Cells (N)",
                    minimum=2,
                    maximum=50,
                    step=1,
                    value=10,
                    info="N×N cell grid size when Grid Coordinate Mode is 'cell'.",
                )
                prep_grid_step_slider = gr.Slider(
                    label="Grid Step Size (px)",
                    minimum=20,
                    maximum=500,
                    step=10,
                    value=250,
                    info="Distance between grid lines.",
                )
                prep_grid_line_width_slider = gr.Slider(
                    label="Grid Line Thickness (px)",
                    minimum=1,
                    maximum=10,
                    step=1,
                    value=1,
                )
                prep_grid_font_size_slider = gr.Slider(
                    label="Grid Label Font Size (0 = Auto)",
                    minimum=0,
                    maximum=48,
                    step=1,
                    value=0,
                )
                with gr.Row():
                    prep_grid_line_color_dropdown = gr.Dropdown(
                        label="Grid Line Color",
                        choices=[
                            "red",
                            "blue",
                            "green",
                            "white",
                            "black",
                            "yellow",
                            "cyan",
                            "magenta",
                            "custom",
                        ],
                        value="red",
                        interactive=True,
                    )
                    prep_grid_line_color_custom = gr.Textbox(
                        label="Custom Line Color (Hex/Name)",
                        value="red",
                        visible=False,
                    )
                with gr.Row():
                    prep_grid_text_color_dropdown = gr.Dropdown(
                        label="Grid Text Color",
                        choices=[
                            "white",
                            "black",
                            "red",
                            "blue",
                            "green",
                            "yellow",
                            "cyan",
                            "magenta",
                            "custom",
                        ],
                        value="white",
                        interactive=True,
                    )
                    prep_grid_text_color_custom = gr.Textbox(
                        label="Custom Text Color (Hex/Name)",
                        value="white",
                        visible=False,
                    )
                with gr.Row():
                    prep_grid_backing_color_dropdown = gr.Dropdown(
                        label="Grid Text Backing Color",
                        choices=[
                            "black",
                            "none",
                            "white",
                            "red",
                            "blue",
                            "green",
                            "custom",
                        ],
                        value="black",
                        interactive=True,
                    )
                    prep_grid_backing_color_custom = gr.Textbox(
                        label="Custom Backing (Hex/Name)",
                        value="black",
                        visible=False,
                    )

                gr.HTML(_section_title("🎯", "Visual Prompting (SoM)"))
                prep_som_chk = gr.Checkbox(
                    label="Enable Set-of-Mark (SoM) Prompting",
                    value=False,
                    info="Detect candidate regions and overlay numbered circles as hints.",
                )

                gr.HTML(_section_title("🧩", "Tiling (Small Objects)"))
                prep_tiling_chk = gr.Checkbox(
                    label="Enable Image Tiling",
                    value=False,
                    info="Split image into overlapping tiles, detect independently, and merge via NMS.",
                )
                prep_tile_size_slider = gr.Slider(
                    label="Tile Size (px)",
                    minimum=256,
                    maximum=1024,
                    step=128,
                    value=512,
                )
                prep_tile_overlap_slider = gr.Slider(
                    label="Tile Overlap (%)",
                    minimum=0,
                    maximum=50,
                    step=5,
                    value=20,
                )

                gr.HTML(_section_title("🔍", "Multi-Pass Crop & Verify"))
                prep_cv_chk = gr.Checkbox(
                    label="Enable Crop & Verify Validation",
                    value=False,
                    info="Perform a second VLM validation pass on cropped detections.",
                )
                prep_cv_padding_slider = gr.Slider(
                    label="Crop Context Padding (%)",
                    minimum=0,
                    maximum=50,
                    step=5,
                    value=15,
                )

                gr.HTML(_section_title("📡", "VLM Processor Pixel Bounds"))
                prep_send_pixel_bounds_chk = gr.Checkbox(
                    label="Send Pixel Bounds in API Request",
                    value=False,
                    info="Pass min_pixels/max_pixels in extra_body (Qwen-VL / vLLM backends).",
                )
                with gr.Row(visible=False) as prep_pixel_bounds_row:
                    prep_min_pixels_num = gr.Number(
                        label="min_pixels",
                        value=200704,
                        precision=0,
                        info="Default: 256×28×28",
                    )
                    prep_max_pixels_num = gr.Number(
                        label="max_pixels",
                        value=4194304,
                        precision=0,
                        info="Default: 2048×2048",
                    )

        # ── ACCORDION 4: Explorer & Diagnostics ──
        with gr.Accordion(
            "🔍 Explorer & Diagnostics — Image, Rounds & Results", open=False
        ):
            hero_info = gr.HTML(
                value='<div class="hero-empty">Results will appear here after Run.</div>',
                elem_classes=["hero-info"],
            )

            with gr.Tabs(elem_classes=["batch-explorer-tabs"]) as explorer_tabs:
                with gr.TabItem("💬 Judge Feedback"):
                    round_feedback_display = gr.Textbox(
                        label="Judge's Feedback & Assessment",
                        lines=3,
                        interactive=False,
                        placeholder="Detailed critique from the VLM judge will appear here...",
                    )
                with gr.TabItem("📄 Detections JSON"):
                    detections_json_box = gr.Code(
                        language="json",
                        show_label=False,
                        value="[]",
                    )
                with gr.TabItem("🔍 Raw Diagnostics"):
                    round_parse_error_display = gr.Textbox(
                        label="Parsing Errors",
                        interactive=False,
                        placeholder="None",
                    )
                    round_raw_response_display = gr.Textbox(
                        label="Raw Detector Text Response",
                        lines=5,
                        interactive=False,
                        placeholder="Raw model text response...",
                    )
                with gr.TabItem("📜 Logs"):
                    pipeline_logs_viewer = gr.Textbox(
                        lines=8,
                        max_lines=20,
                        interactive=False,
                        show_label=False,
                        container=False,
                    )

            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    batch_status_table = gr.HTML(value=render_status_table({}, []))
                with gr.Column(scale=1):
                    download_results_box = gr.File(
                        label="📥 Download Results (.zip)",
                        interactive=False,
                    )

    return dict(
        # Structure & Accordions
        explorer_tabs=explorer_tabs,
        rounds_accordion=rounds_accordion,
        prep_accordion=prep_accordion,
        # Inputs & Config
        input_images=input_images,
        remove_current_btn=remove_current_btn,
        clear_all_btn=clear_all_btn,
        category_strategy=category_strategy,
        category_preset_dropdown=category_preset_dropdown,
        categories_input=categories_input,
        category_defs_input=category_defs_input,
        rounds_slider=rounds_slider,
        score_threshold_slider=score_threshold_slider,
        det_temp_slider=det_temp_slider,
        jdg_temp_slider=jdg_temp_slider,
        concurrency_slider=concurrency_slider,
        # Preprocessing
        prep_enabled_chk=prep_enabled_chk,
        prep_options_group=prep_options_group,
        prep_short_edge_slider=prep_short_edge_slider,
        prep_pad_square_chk=prep_pad_square_chk,
        prep_custom_resize_chk=prep_custom_resize_chk,
        prep_custom_resize_row=prep_custom_resize_row,
        prep_custom_resize_width=prep_custom_resize_width,
        prep_custom_resize_height=prep_custom_resize_height,
        prep_contrast_dropdown=prep_contrast_dropdown,
        prep_gamma_slider=prep_gamma_slider,
        prep_wb_chk=prep_wb_chk,
        prep_denoise_dropdown=prep_denoise_dropdown,
        prep_sharpen_chk=prep_sharpen_chk,
        prep_grid_dropdown=prep_grid_dropdown,
        prep_grid_coords_dropdown=prep_grid_coords_dropdown,
        prep_grid_cells_slider=prep_grid_cells_slider,
        prep_grid_step_slider=prep_grid_step_slider,
        prep_grid_line_width_slider=prep_grid_line_width_slider,
        prep_grid_font_size_slider=prep_grid_font_size_slider,
        prep_grid_line_color_dropdown=prep_grid_line_color_dropdown,
        prep_grid_line_color_custom=prep_grid_line_color_custom,
        prep_grid_text_color_dropdown=prep_grid_text_color_dropdown,
        prep_grid_text_color_custom=prep_grid_text_color_custom,
        prep_grid_backing_color_dropdown=prep_grid_backing_color_dropdown,
        prep_grid_backing_color_custom=prep_grid_backing_color_custom,
        prep_som_chk=prep_som_chk,
        prep_tiling_chk=prep_tiling_chk,
        prep_tile_size_slider=prep_tile_size_slider,
        prep_tile_overlap_slider=prep_tile_overlap_slider,
        prep_cv_chk=prep_cv_chk,
        prep_cv_padding_slider=prep_cv_padding_slider,
        prep_send_pixel_bounds_chk=prep_send_pixel_bounds_chk,
        prep_pixel_bounds_row=prep_pixel_bounds_row,
        prep_min_pixels_num=prep_min_pixels_num,
        prep_max_pixels_num=prep_max_pixels_num,
        # Execution & Progress
        run_btn=run_btn,
        stop_run_btn=stop_run_btn,
        pipeline_status=pipeline_status,
        progress_html=progress_html,
        batch_status_table=batch_status_table,
        download_results_box=download_results_box,
        # Display Viewers
        source_image_viewer=source_image_viewer,
        best_annotated_viewer=best_annotated_viewer,
        hero_viewer=best_annotated_viewer,
        hero_source_image=source_image_viewer,
        hero_info=hero_info,
        # Explorer Controls
        explorer_image_select=explorer_image_select,
        explorer_first_btn=explorer_first_btn,
        explorer_prev_btn=explorer_prev_btn,
        explorer_next_btn=explorer_next_btn,
        explorer_last_btn=explorer_last_btn,
        explorer_pos_display=explorer_pos_display,
        explorer_round_select=explorer_round_select,
        round_score_display=round_score_display,
        show_grid_chk=show_grid_chk,
        round_feedback_display=round_feedback_display,
        round_parse_error_display=round_parse_error_display,
        round_raw_response_display=round_raw_response_display,
        detections_json_box=detections_json_box,
        pipeline_logs_viewer=pipeline_logs_viewer,
        # Stabilized State Handles
        upload_state=upload_state,
        batch_results_state=batch_results_state,
        selected_img_idx_state=selected_img_idx_state,
        selected_round_state=selected_round_state,
    )
