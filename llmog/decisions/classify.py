"""Decision-model classification (closed-set Choice / Noul questions)."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence

from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_DECISION_MODEL,
    DecisionsClient,
    DecisionsError,
)
from .detect import DEFAULT_MAX_INSTANCES
from .images import (
    PreparedImage,
    answer_choice,
    answer_probability,
    choice_question,
    noul_question,
    prepare_image_for_decisions,
)

logger = logging.getLogger("llmog.decisions")

DEFAULT_NONE_LABELS = (
    "none,no_detection,nodetection,no_defect,background,unknown,negative,normal"
)


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def resolve_decision_config(source: Any) -> Dict[str, Any]:
    """Extract decision-model settings from a PipelineConfig/Namespace/dict."""
    if source is None:
        return {}
    if isinstance(source, dict):
        if isinstance(source.get("decision_config"), dict):
            return dict(source["decision_config"])
        get = source.get
    else:
        get = lambda key, default=None: getattr(source, key, default)  # noqa: E731

    def _pick(*keys: str, default: Any = None) -> Any:
        for key in keys:
            value = get(key, None)
            if value is not None:
                return value
        return default

    # An explicit ``decision_api_key`` field (even when None) wins over the
    # chat-completions ``api_key``; otherwise a PipelineConfig default such as
    # "not-needed" would be sent to OpenRouter and shadow OPENROUTER_API_KEY.
    if isinstance(source, dict):
        api_key = (
            source.get("decision_api_key")
            if "decision_api_key" in source
            else source.get("api_key")
        )
    elif hasattr(source, "decision_api_key"):
        api_key = getattr(source, "decision_api_key", None)
    else:
        api_key = getattr(source, "api_key", None)

    return {
        "base_url": _pick("decision_base_url", "base_url", default=DEFAULT_BASE_URL),
        "api_key": api_key,
        "model": _pick("decision_model", "model", default=DEFAULT_DECISION_MODEL),
        "min_confidence": _pick(
            "decision_min_confidence", "min_confidence", default=0.0
        ),
        "box_min_confidence": _pick(
            "decision_box_min_confidence", "box_min_confidence", default=0.5
        ),
        "existence_threshold": _pick(
            "decision_existence_threshold", "existence_threshold", default=0.5
        ),
        "timeout": _pick("decision_timeout", "timeout", default=90.0),
        "retries": _pick("decision_retries", "retries", default=3),
        "max_instances": _pick(
            "decision_max_instances",
            "max_instances",
            default=DEFAULT_MAX_INSTANCES,
        ),
        "coord_mode": _pick(
            "decision_coord_mode", "coord_mode", default="box"
        ),
        "grid_cells": _pick(
            "decision_grid_cells", "grid_cells", default=10
        ),
    }


def parse_class_definitions(
    class_definitions: str, classes: Sequence[str]
) -> Dict[str, Optional[str]]:
    """Parse a ``- class: description`` block into per-class criteria strings."""
    defs: Dict[str, str] = {}
    for raw_line in (class_definitions or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^[-*•]\s*", "", line)
        if ":" not in line:
            continue
        name, desc = line.split(":", 1)
        key = name.strip().lower()
        if key:
            defs[key] = desc.strip() or None
    out: Dict[str, Optional[str]] = {}
    for cls in classes:
        out[cls] = defs.get(str(cls).strip().lower())
    return out


class DecisionClassifier:
    """Closed-set classifier backed by the OpenRouter Decisions API."""

    def __init__(
        self,
        client: Optional[Any] = None,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        min_confidence: float = 0.0,
        box_min_confidence: float = 0.5,
        existence_threshold: float = 0.5,
        timeout: float = 90.0,
        retries: int = 3,
        max_instances: int = DEFAULT_MAX_INSTANCES,
        coord_mode: str = "box",
        grid_cells: int = 10,
    ):
        self.client = client or DecisionsClient(
            base_url=base_url or DEFAULT_BASE_URL,
            api_key=api_key or "",
            model=model or DEFAULT_DECISION_MODEL,
            timeout=timeout,
            retries=retries,
        )
        self.model = (
            model or getattr(self.client, "model", None) or DEFAULT_DECISION_MODEL
        )
        self.base_url = base_url or getattr(self.client, "base_url", DEFAULT_BASE_URL)
        self.min_confidence = float(min_confidence or 0.0)
        self.box_min_confidence = float(
            box_min_confidence if box_min_confidence is not None else 0.5
        )
        self.existence_threshold = float(
            existence_threshold if existence_threshold is not None else 0.5
        )
        try:
            self.max_instances = max(1, int(max_instances))
        except (TypeError, ValueError):
            self.max_instances = DEFAULT_MAX_INSTANCES
        self.coord_mode = (
            "grid" if str(coord_mode or "box").strip().lower() == "grid" else "box"
        )
        try:
            self.grid_cells = max(2, int(grid_cells or 10))
        except (TypeError, ValueError):
            self.grid_cells = 10

    @classmethod
    def from_config(cls, config: Any = None, **overrides: Any) -> "DecisionClassifier":
        cfg = resolve_decision_config(config)
        cfg.update({k: v for k, v in overrides.items() if v is not None})
        client = cfg.pop("client", None)
        return cls(client=client, **cfg)

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    # -- public API ---------------------------------------------------------

    def classify(
        self,
        image: Any,
        classes: Sequence[str],
        class_definitions: str = "",
        class_mode: str = "strict",
        classification_mode: str = "single",
        top_k: int = 3,
        multi_threshold: float = 50.0,
        none_labels: str = DEFAULT_NONE_LABELS,
        include_none: bool = True,
    ) -> List[Dict[str, Any]]:
        """Whole-image classification returning the repo's prediction shape.

        ``single`` uses one Choice question; ``multi`` and ``top_k`` ask one
        Noul question per class in a single request and rank by probability.
        """
        _ensure_closed_set_mode(class_mode)
        class_list = _unique_classes(classes)
        if not class_list:
            raise ValueError(
                "Decision models require a non-empty known class list; free-form "
                "classification is not supported by the Decisions API."
            )
        prepared = prepare_image_for_decisions(image)
        shape = (classification_mode or "single").lower().strip()
        if shape in ("multi", "top_k"):
            return self._classify_multilabel(
                prepared,
                class_list,
                class_definitions,
                shape,
                top_k,
                max(float(multi_threshold or 0.0), self.min_confidence),
            )
        return [
            self._classify_single(
                prepared,
                class_list,
                class_definitions,
                none_labels=none_labels,
                include_none=include_none,
            )
        ]

    def classify_crop(
        self,
        image: Any,
        classes: Sequence[str],
        class_definitions: str = "",
        class_mode: str = "strict",
        none_labels: str = DEFAULT_NONE_LABELS,
        instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Classify one crop / marked region into a closed set of classes."""
        _ensure_closed_set_mode(class_mode)
        class_list = _unique_classes(classes)
        if not class_list:
            raise ValueError(
                "Decision models require a non-empty known class list; free-form "
                "classification is not supported by the Decisions API."
            )
        prepared = prepare_image_for_decisions(image)
        pred = self._classify_single(
            prepared,
            class_list,
            class_definitions,
            none_labels=none_labels,
            include_none=True,
            instruction=(
                instruction
                or "Which class best describes the object or region shown in the image?"
            ),
        )
        pred["is_new_class"] = False
        pred["reasoning"] = f"Decision probability {pred['confidence'] / 100.0:.2f}"
        return pred

    # -- internals ----------------------------------------------------------

    def _classify_single(
        self,
        prepared: PreparedImage,
        class_list: List[str],
        class_definitions: str,
        *,
        none_labels: str,
        include_none: bool,
        instruction: str = "Which class best describes the content of the image?",
    ) -> Dict[str, Any]:
        defs = parse_class_definitions(class_definitions, class_list)
        criteria: Dict[str, Optional[str]] = {}
        key_to_class: Dict[str, str] = {}
        for cls in class_list:
            key = cls
            if key.lower() in key_to_class:
                continue
            key_to_class[key.lower()] = cls
            criteria[key] = defs.get(cls) or f"The image shows {cls}."
        none_set = _normalize_label_set(none_labels)
        none_key = "none"
        if include_none or any(c.lower() in none_set for c in class_list):
            # Always offer a "none" escape hatch; it is mapped to "none" below.
            if not any(k.lower() in none_set for k in criteria):
                criteria[none_key] = (
                    "No listed class applies (blank, unclear, or unknown)."
                )
                key_to_class[none_key] = "none"

        state = [
            "Classify the attached image using one of the provided options.",
            prepared.image_part(),
        ]
        questions = {"label": choice_question(instruction, criteria)}
        response = self.client.request(
            state=state, questions=questions, model=self.model
        )
        answers = response.get("answers") if isinstance(response, dict) else None
        answer = (answers or {}).get("label")
        parsed = answer_choice(answer)
        if parsed is None:
            raise DecisionsError("Decisions API returned no Choice answer for 'label'.")
        selected_raw = parsed["choice"]
        selected = key_to_class.get(selected_raw.lower(), selected_raw)
        prob_map = parsed["probabilities"] or {}
        prob = _lookup_prob(prob_map, selected_raw, selected)
        if prob is None:
            prob = parsed.get("confidence")
        if prob is None:
            prob = 0.0
        prob = max(0.0, min(1.0, float(prob)))
        selected_norm = _normalize_label(selected)
        if selected_norm in none_set:
            selected = "none"
        return {
            "class": selected.strip().lower(),
            "confidence": round(prob * 100.0, 1),
            "reasoning": f"Decision probability {prob:.2f}",
            "is_new_class": False,
        }

    def _classify_multilabel(
        self,
        prepared: PreparedImage,
        class_list: List[str],
        class_definitions: str,
        shape: str,
        top_k: int,
        threshold_pct: float,
    ) -> List[Dict[str, Any]]:
        defs = parse_class_definitions(class_definitions, class_list)
        questions: Dict[str, Any] = {}
        for idx, cls in enumerate(class_list):
            desc = defs.get(cls)
            criteria = {
                "true": desc or f"The image clearly shows {cls}.",
                "false": f"The image does not show {cls}.",
            }
            instructions = f"Does the image contain {cls}?"
            if desc:
                instructions += f" Meaning: {desc}"
            questions[f"c_{idx}"] = noul_question(instructions, criteria=criteria)
        state = [
            "Answer each yes/no question about the attached image independently.",
            prepared.image_part(),
        ]
        response = self.client.request(
            state=state, questions=questions, model=self.model
        )
        answers = response.get("answers") if isinstance(response, dict) else None
        preds: List[Dict[str, Any]] = []
        for idx, cls in enumerate(class_list):
            prob = answer_probability((answers or {}).get(f"c_{idx}"))
            if prob is None:
                prob = 0.0
            conf = round(prob * 100.0, 1)
            preds.append(
                {
                    "class": cls.strip().lower(),
                    "confidence": conf,
                    "reasoning": f"Decision probability {prob:.2f}",
                    "is_new_class": False,
                }
            )
        preds.sort(key=lambda p: p["confidence"], reverse=True)
        if shape == "top_k":
            return preds[: max(1, int(top_k or 3))]
        kept = [p for p in preds if p["confidence"] >= float(threshold_pct)]
        return kept or preds[:1]


def _ensure_closed_set_mode(class_mode: str) -> None:
    """Decision models are closed-set only; free-form mode is not supported."""
    mode = (class_mode or "strict").lower().strip()
    if "free" in mode:
        raise ValueError(
            "Decision models are closed-set only: class_mode='free' is not "
            "supported. Use 'strict' or 'hybrid' with an explicit class list."
        )


def _unique_classes(classes: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in classes or []:
        name = str(raw).strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(name)
    return out


def _normalize_label(name: str) -> str:
    return str(name or "").strip().lower().replace("-", "_").replace(" ", "_")


def _normalize_label_set(raw: Any) -> set:
    if isinstance(raw, (list, tuple, set)):
        parts = list(raw)
    else:
        parts = str(raw or "").split(",")
    return {_normalize_label(p) for p in parts if str(p).strip()}


def _lookup_prob(prob_map: Dict[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        if key in prob_map:
            try:
                return float(prob_map[key])
            except (TypeError, ValueError):
                return None
    lower = {str(k).lower(): v for k, v in prob_map.items()}
    for key in keys:
        if key.lower() in lower:
            try:
                return float(lower[key.lower()])
            except (TypeError, ValueError):
                return None
    return None


def classify_image_decisions(
    image: Any,
    classes: Sequence[str],
    classifier: DecisionClassifier,
    class_definitions: str = "",
    class_mode: str = "strict",
    classification_mode: str = "single",
    top_k: int = 3,
    multi_threshold: float = 50.0,
    none_labels: str = DEFAULT_NONE_LABELS,
) -> List[Dict[str, Any]]:
    return classifier.classify(
        image,
        classes,
        class_definitions=class_definitions,
        class_mode=class_mode,
        classification_mode=classification_mode,
        top_k=top_k,
        multi_threshold=multi_threshold,
        none_labels=none_labels,
    )
