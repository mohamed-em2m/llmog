"""Structured region classification for the Draw & Recognize page.

Mirrors ``interface.batch.reclassification.classify_regions_gui`` exactly, but
returns JSON rows instead of server-rendered HTML so the React client can render
them natively. All heavy lifting is delegated to the existing primitives.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List

from PIL import Image

logger = logging.getLogger("detection_pipeline.web_classify")


def _safe_regions(regions: List[Dict[str, Any]]) -> List[Dict[str, int]]:
    out = []
    for reg in regions or []:
        try:
            x1 = int(round(float(reg.get("x1", reg.get("xmin", 0)))))
            y1 = int(round(float(reg.get("y1", reg.get("ymin", 0)))))
            x2 = int(round(float(reg.get("x2", reg.get("xmax", 0)))))
            y2 = int(round(float(reg.get("y2", reg.get("ymax", 0)))))
        except (TypeError, ValueError):
            continue
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


async def classify_regions(
    background: Image.Image,
    regions: List[Dict[str, Any]],
    classes_str: str,
    definitions: str = "",
    mode: str = "free",
    confidence_threshold: float = 20.0,
    padding: float = 10.0,
    request_mode: str = "parallel",
) -> Dict[str, Any]:
    from interface.batch.reclassification import (
        _classify_one_async,
        classify_region,
        classify_regions_batched,
        crop_with_padding,
        extract_regions,
        make_recls_client,
    )
    from interface.viewer_utils import region_results_to_annotations

    mode_norm = (mode or "strict").lower().strip()
    classes = [c.strip().lower() for c in (classes_str or "").split(",") if c.strip()]

    if not classes and "free" not in mode_norm:
        raise ValueError(
            f"Provide at least one target class for {mode.capitalize()} mode "
            "or switch to Free mode."
        )

    if background is None:
        raise ValueError("Upload an image first.")

    from .. import settings_store

    endpoint = settings_store.endpoint_config()
    if endpoint.get("use_decision_model"):
        if "free" in mode_norm:
            raise ValueError(
                "Decision models are closed-set only: choose Strict or Hybrid mode."
            )
        if not classes:
            raise ValueError(
                "Decision models are closed-set: provide at least one target class "
                "(select a preset or list classes)."
            )

    editor_value = {"background": background, "regions": _safe_regions(regions)}
    clamped = extract_regions(editor_value)
    if not clamped:
        return {
            "status": "No drawn regions detected. Draw boxes or strokes over objects.",
            "annotations": [],
            "rows": [],
            "yolo": "",
            "class_map": {},
            "regions": [],
            "width": background.size[0],
            "height": background.size[1],
            "discovered_classes": [],
        }

    decision_classifier = None
    if endpoint.get("use_decision_model"):
        from decisions import DecisionClassifier

        decision_classifier = DecisionClassifier.from_config(endpoint)
        client, model_name = None, decision_classifier.model
    else:
        client, model_name = make_recls_client(
            endpoint["use_external_api"],
            endpoint["ext_api_url"],
            endpoint["ext_api_key"],
            endpoint["ext_model_name"],
            endpoint["local_port"],
        )

    try:
        w_img, h_img = background.size
        class_ids: Dict[str, int] = {c: i for i, c in enumerate(classes)}
        discovered: List[str] = []
        conf_min = float(confidence_threshold or 0)
        crops = [crop_with_padding(background, reg, padding) for reg in clamped]
        mode_req = (request_mode or "parallel").lower().strip()

        results: List[Dict[str, Any]] = []
        if mode_req == "batched" and decision_classifier is None:
            try:
                results = classify_regions_batched(
                    crops, client, model_name, classes, definitions, mode
                )
                if len(results) != len(clamped):
                    raise ValueError(
                        f"Batched returned {len(results)} results for {len(clamped)} regions"
                    )
            except Exception as exc:
                logger.warning(
                    "Batched classification failed (%s); sequential fallback", exc
                )
                results = []
                for crop in crops:
                    try:
                        results.append(
                            classify_region(
                                crop,
                                client,
                                model_name,
                                classes,
                                definitions,
                                mode,
                                decision_classifier,
                            )
                        )
                    except Exception as ex:
                        results.append(
                            {
                                "class": "error",
                                "confidence": 0,
                                "reasoning": f"API error: {ex}",
                            }
                        )
        elif mode_req in ("parallel", "batched"):
            try:
                tasks = [
                    _classify_one_async(
                        crop,
                        client,
                        model_name,
                        classes,
                        definitions,
                        mode,
                        decision_classifier,
                    )
                    for crop in crops
                ]
                results = await asyncio.gather(*tasks)
            except Exception as exc:
                logger.warning(
                    "Parallel classification failed (%s); sequential fallback", exc
                )
                results = []
                for crop in crops:
                    try:
                        results.append(
                            classify_region(
                                crop,
                                client,
                                model_name,
                                classes,
                                definitions,
                                mode,
                                decision_classifier,
                            )
                        )
                    except Exception as ex:
                        results.append(
                            {
                                "class": "error",
                                "confidence": 0,
                                "reasoning": f"API error: {ex}",
                            }
                        )
        else:
            for crop in crops:
                try:
                    results.append(
                        classify_region(
                            crop,
                            client,
                            model_name,
                            classes,
                            definitions,
                            mode,
                            decision_classifier,
                        )
                    )
                except Exception as exc:
                    results.append(
                        {
                            "class": "error",
                            "confidence": 0,
                            "reasoning": f"API error: {exc}",
                        }
                    )

        rows: List[Dict[str, Any]] = []
        yolo_lines: List[str] = []
        viewer_labels: List[str] = []
        viewer_scores: List[float] = []
        viewer_regions: List[Dict[str, int]] = []

        for idx, (reg, result) in enumerate(zip(clamped, results)):
            cls = str(result.get("class") or "").strip().lower()
            try:
                confidence = float(result.get("confidence", 0))
            except (TypeError, ValueError):
                confidence = 0.0
            reasoning = str(result.get("reasoning") or "").strip()

            is_new = bool(result.get("is_new_class")) or (
                cls not in classes and cls not in ("none", "error")
            )
            if is_new and cls not in ("none", "error") and cls not in class_ids:
                class_ids[cls] = len(class_ids)
                if cls not in discovered:
                    discovered.append(cls)

            low_conf = confidence < conf_min
            if low_conf:
                viewer_label = f"{cls} (LOW {confidence:.0f}%)"
            elif is_new:
                viewer_label = f"✨{cls} ({confidence:.0f}%)"
            else:
                viewer_label = f"{cls} ({confidence:.0f}%)"

            viewer_labels.append(viewer_label)
            viewer_scores.append(confidence)
            viewer_regions.append(reg)

            if cls in class_ids and cls != "none" and confidence >= conf_min:
                w_px = reg["x2"] - reg["x1"]
                h_px = reg["y2"] - reg["y1"]
                if w_px > 0 and h_px > 0:
                    xc = (reg["x1"] + reg["x2"]) / 2.0 / w_img
                    yc = (reg["y1"] + reg["y2"]) / 2.0 / h_img
                    nw = w_px / w_img
                    nh = h_px / h_img
                    xc = max(0.0, min(1.0, xc))
                    yc = max(0.0, min(1.0, yc))
                    nw = max(0.0, min(1.0, nw))
                    nh = max(0.0, min(1.0, nh))
                    yolo_lines.append(
                        f"{class_ids[cls]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"
                    )

            rows.append(
                {
                    "index": idx + 1,
                    "class": cls,
                    "is_new": is_new and cls not in ("none", "error"),
                    "confidence": confidence,
                    "low_confidence": low_conf,
                    "reasoning": reasoning[:300],
                    "error": cls == "error",
                    "region": reg,
                }
            )

        annotations = region_results_to_annotations(
            viewer_regions, viewer_labels, viewer_scores
        )

        header = ["# Class Index Mapping:"]
        for name, idx in class_ids.items():
            tag = " (new)" if name in discovered else ""
            header.append(f"# {idx}: {name}{tag}")
        header.append("")
        yolo = "\n".join(header + yolo_lines) if yolo_lines else "\n".join(header)

        new_info = (
            f" (discovered {len(discovered)} new class(es): {', '.join(discovered)})"
            if discovered
            else ""
        )
        status = (
            f"Mode: {mode.capitalize()} | Recognized {len(clamped)} region(s) -> "
            f"{len(yolo_lines)} YOLO label(s){new_info}"
        )

        return {
            "status": status,
            "annotations": annotations,
            "rows": rows,
            "yolo": yolo,
            "class_map": class_ids,
            "regions": clamped,
            "width": w_img,
            "height": h_img,
            "discovered_classes": discovered,
        }
    finally:
        if decision_classifier is not None:
            decision_classifier.close()
