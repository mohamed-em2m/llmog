"""OpenRouter Decisions API integration (typed decision models, e.g. Jev).

Supports closed-set classification (Choice/Noul) and Jev Box-based object
detection.  These models are not chat models: they answer typed questions
with probabilities instead of generating text.
"""

from .classify import (
    DEFAULT_NONE_LABELS,
    DecisionClassifier,
    classify_image_decisions,
    parse_class_definitions,
    resolve_decision_config,
)
from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_DECISION_MODEL,
    DecisionsClient,
    DecisionsError,
    model_supports_box,
    normalize_base_url,
)
from .detect import detect_image_with_decisions, detections_to_raw_text
from .images import (
    PreparedImage,
    answer_box,
    answer_choice,
    answer_count,
    answer_probability,
    box_question,
    choice_question,
    count_question,
    noul_question,
    prepare_image_for_decisions,
    score_question,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_DECISION_MODEL",
    "DEFAULT_NONE_LABELS",
    "DecisionClassifier",
    "DecisionsClient",
    "DecisionsError",
    "PreparedImage",
    "answer_box",
    "answer_choice",
    "answer_count",
    "answer_probability",
    "box_question",
    "choice_question",
    "count_question",
    "classify_image_decisions",
    "detect_image_with_decisions",
    "detections_to_raw_text",
    "model_supports_box",
    "normalize_base_url",
    "noul_question",
    "parse_class_definitions",
    "prepare_image_for_decisions",
    "resolve_decision_config",
    "score_question",
]
