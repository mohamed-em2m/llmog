"""Unit and integration tests for the OpenRouter Decisions API backend."""

from __future__ import annotations

import base64
import copy
import io
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

import decisions
from decisions import (
    DecisionClassifier,
    DecisionsClient,
    DecisionsError,
    answer_box,
    answer_choice,
    answer_count,
    answer_probability,
    box_question,
    choice_question,
    count_question,
    detect_image_with_decisions,
    detections_to_raw_text,
    model_supports_box,
    normalize_base_url,
    noul_question,
    parse_class_definitions,
    prepare_image_for_decisions,
    resolve_decision_config,
    score_question,
)
from decisions.images import (
    MAX_PIXELS,
    MAX_SIDE,
    MIN_PIXELS,
    MIN_SIDE,
)


class FakeDecisionClient:
    """In-memory DecisionsClient stand-in with scripted answers."""

    def __init__(self, model="typesafe/jev-1.14", responder=None):
        self.model = model
        self.base_url = "https://fake.test/api/v1"
        self.responder = responder or (lambda state, questions, model: {})
        self.requests = []
        self.closed = False

    def request(self, state, questions, model=None):
        self.requests.append(
            {"state": state, "questions": questions, "model": model or self.model}
        )
        return self.responder(state, questions, model or self.model)

    def close(self):
        self.closed = True


def test_question_builders():
    assert noul_question("is it a cat?") == {
        "type": "noul",
        "instructions": "is it a cat?",
    }
    assert noul_question("q", criteria={"true": "yes"})["criteria"] == {"true": "yes"}
    assert choice_question("pick", {"cat": "a cat"}) == {
        "type": "choice",
        "instructions": "pick",
        "criteria": {"cat": "a cat"},
    }
    assert score_question("rate", ["low", "high"])["type"] == "score"
    assert box_question("the cat") == {"type": "box", "instructions": "the cat"}
    cq = count_question("how many cats?", max_count=3)
    assert cq["type"] == "choice"
    assert list(cq["criteria"]) == ["0", "1", "2", "3+"]


def test_answer_parsers_are_typed_and_fail_closed():
    assert answer_probability({"type": "noul", "noul": 0.8}) == 0.8
    assert answer_probability({"type": "noul", "noul": 1.7}) == 1.0
    assert answer_probability({"type": "noul", "noul": "bad"}) is None
    assert answer_probability({"type": "noul", "noul": float("nan")}) is None
    # Missing type is tolerated, but a wrong answer type is rejected.
    assert answer_probability({"noul": 0.4}) == 0.4
    assert answer_probability({"type": "box", "noul": 0.9}) is None

    assert answer_choice(
        {
            "type": "choice",
            "choice": "Cat",
            "probabilities": {"Cat": 0.7},
            "confidence": 0.7,
        }
    ) == {"choice": "Cat", "probabilities": {"Cat": 0.7}, "confidence": 0.7}
    assert answer_choice({"choice": "Dog"})["confidence"] is None
    assert answer_choice({"type": "noul", "choice": "Dog"}) is None

    assert answer_box(
        {
            "type": "box",
            "box": {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.6},
            "confidence": 0.9,
        }
    ) == {
        "box": {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.6},
        "confidence": 0.9,
    }
    assert answer_box({"box": {"top": 0, "bottom": 1, "left": 0, "right": 1}}) == {
        "box": {"top": 0, "bottom": 1, "left": 0, "right": 1},
        "confidence": 1.0,
    }
    assert answer_box({"type": "choice", "box": {}}) is None
    assert answer_box({"type": "box", "box": "not-a-dict"}) is None

    parsed_count = answer_count(
        {
            "type": "choice",
            "choice": "2",
            "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
        },
        max_count=5,
    )
    assert parsed_count["count"] == 2
    assert parsed_count["exists_probability"] == pytest.approx(0.9)
    capped = answer_count({"type": "choice", "choice": "5+"}, max_count=5)
    assert capped["count"] == 5
    assert capped["exists_probability"] == 1.0
    zero = answer_count(
        {"type": "choice", "choice": "0", "probabilities": {"0": 1.0}}, max_count=5
    )
    assert zero["count"] == 0
    assert zero["exists_probability"] == 0.0
    assert answer_count({"type": "noul", "noul": 0.9}, max_count=5) is None


def test_parse_class_definitions():
    text = """# defects
    - hole: missing fabric or puncture
    - Stain: discolouration
    tear : frayed edge
    """
    parsed = parse_class_definitions(text, ["Hole", "STAIN", "tear", "cut"])
    assert parsed == {
        "Hole": "missing fabric or puncture",
        "STAIN": "discolouration",
        "tear": "frayed edge",
        "cut": None,
    }
    assert parse_class_definitions("", ["cat"]) == {"cat": None}


@pytest.mark.parametrize(
    "size",
    [(100, 100), (3000, 100), (100, 3000), (4000, 3000), (64, 7000), (1024, 768)],
)
def test_prepare_image_respects_jev_limits(size):
    img = Image.new("RGB", size, color=(30, 60, 90))
    prepared = prepare_image_for_decisions(img)
    w, h = prepared.size
    assert MIN_SIDE <= w <= MAX_SIDE
    assert MIN_SIDE <= h <= MAX_SIDE
    assert MIN_PIXELS <= w * h <= MAX_PIXELS
    ox, oy, cw, ch = prepared.content_rect
    assert ox >= 0 and oy >= 0 and cw > 0 and ch > 0
    assert ox + cw <= w and oy + ch <= h
    uri = prepared.data_uri()
    assert uri.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert decoded.size == (w, h)


def test_prepared_box_maps_padded_content_to_original_1000_coords():
    img = Image.new("RGB", (3000, 100), color=(50, 50, 50))
    prepared = prepare_image_for_decisions(img)
    pw, ph = prepared.size
    ox, oy, cw, ch = prepared.content_rect
    assert oy > 0  # extreme aspect ratio was letterboxed
    box = {
        "left": 0.0,
        "right": 1.0,
        "top": oy / ph,
        "bottom": (oy + ch) / ph,
    }
    assert prepared.box_to_bbox_1000(box) == [0, 0, 1000, 1000]
    # A box extending into the grey padding is clamped to the image content.
    assert prepared.box_to_bbox_1000(
        {"left": 0.0, "right": 1.0, "top": 0.0, "bottom": 1.0}
    ) == [0, 0, 1000, 1000]
    # Horizontal fractions map linearly.
    mid = prepared.box_to_bbox_1000(
        {"left": 0.25, "right": 0.75, "top": oy / ph, "bottom": (oy + ch) / ph}
    )
    assert mid == [250, 0, 750, 1000]
    assert prepared.box_to_bbox_1000({"top": "bad"}) is None
    assert (
        prepared.box_to_bbox_1000(
            {"top": 0.5, "bottom": 0.5, "left": 0.5, "right": 0.5}
        )
        is None
    )


def test_classifier_single_choice_and_model_inheritance():
    def responder(state, questions, model):
        return {
            "answers": {
                "label": {
                    "type": "choice",
                    "choice": "Cat",
                    "probabilities": {"Cat": 0.8, "dog": 0.15, "none": 0.05},
                }
            }
        }

    client = FakeDecisionClient(model="bridge/custom-model", responder=responder)
    clf = DecisionClassifier(client=client)
    assert clf.model == "bridge/custom-model"
    assert clf.base_url == client.base_url

    img = Image.new("RGB", (300, 200), color=(10, 20, 30))
    preds = clf.classify(img, ["Cat", "dog"], class_mode="strict")
    assert len(preds) == 1
    assert preds[0]["class"] == "cat"
    assert preds[0]["confidence"] == 80.0
    assert preds[0]["is_new_class"] is False

    req = client.requests[-1]
    assert req["model"] == "bridge/custom-model"
    assert req["questions"]["label"]["type"] == "choice"
    criteria = req["questions"]["label"]["criteria"]
    assert set(criteria) == {"Cat", "dog", "none"}
    assert req["state"][1]["type"] == "image_url"
    assert req["state"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # Explicit model overrides the client default for the request.
    clf_explicit = DecisionClassifier(client=client, model="typesafe/jev-1.14")
    clf_explicit.classify(img, ["Cat"], class_mode="strict")
    assert client.requests[-1]["model"] == "typesafe/jev-1.14"


def test_classifier_none_mapping_and_closed_set_rejection():
    def none_responder(state, questions, model):
        return {
            "answers": {
                "label": {
                    "type": "choice",
                    "choice": "none",
                    "probabilities": {"none": 0.95},
                }
            }
        }

    client = FakeDecisionClient(responder=none_responder)
    clf = DecisionClassifier(client=client)
    img = Image.new("RGB", (300, 300), color=(0, 0, 0))
    preds = clf.classify(img, ["cat", "dog"], class_mode="hybrid")
    assert preds[0]["class"] == "none"

    with pytest.raises(ValueError, match="closed-set"):
        clf.classify(img, ["cat"], class_mode="free")
    with pytest.raises(ValueError, match="closed-set"):
        clf.classify_crop(img, ["cat"], class_mode="free")
    with pytest.raises(ValueError, match="non-empty known class"):
        clf.classify(img, [], class_mode="strict")


def test_classifier_crop_shape_and_missing_answer_error():
    client = FakeDecisionClient(
        responder=lambda state, questions, model: {
            "answers": {
                "label": {
                    "type": "choice",
                    "choice": "hole",
                    "probabilities": {"hole": 0.66},
                }
            }
        }
    )
    clf = DecisionClassifier(client=client)
    pred = clf.classify_crop(
        Image.new("RGB", (300, 300)),
        ["hole", "stain"],
        class_definitions="- hole: missing fabric",
        class_mode="strict",
    )
    assert pred == {
        "class": "hole",
        "confidence": 66.0,
        "reasoning": "Decision probability 0.66",
        "is_new_class": False,
    }
    assert client.requests[-1]["questions"]["label"]["criteria"]["hole"] == (
        "missing fabric"
    )

    bad_clf = DecisionClassifier(
        client=FakeDecisionClient(responder=lambda s, q, m: {"answers": {}})
    )
    with pytest.raises(DecisionsError, match="no Choice answer"):
        bad_clf.classify(Image.new("RGB", (300, 300)), ["cat"])


def test_classifier_multilabel_modes_and_thresholds():
    def responder(state, questions, model):
        return {
            "answers": {
                "c_0": {"type": "noul", "noul": 0.9},
                "c_1": {"type": "noul", "noul": 0.55},
                "c_2": {"type": "noul", "noul": 0.2},
            }
        }

    client = FakeDecisionClient(responder=responder)
    clf = DecisionClassifier(client=client)
    img = Image.new("RGB", (300, 300))
    classes = ["cat", "dog", "bird"]

    multi = clf.classify(
        img,
        classes,
        class_mode="strict",
        classification_mode="multi",
        multi_threshold=50.0,
    )
    assert [p["class"] for p in multi] == ["cat", "dog"]
    assert multi[0]["confidence"] == 90.0
    assert client.requests[-1]["questions"]["c_0"]["type"] == "noul"

    # decision_min_confidence raises the effective multi threshold.
    clf_floor = DecisionClassifier(client=client, min_confidence=70.0)
    only_cat = clf_floor.classify(
        img,
        classes,
        class_mode="strict",
        classification_mode="multi",
        multi_threshold=50.0,
    )
    assert [p["class"] for p in only_cat] == ["cat"]

    top2 = clf.classify(
        img,
        classes,
        class_mode="strict",
        classification_mode="top_k",
        top_k=2,
    )
    assert [p["class"] for p in top2] == ["cat", "dog"]

    # Multi never returns an empty list: falls back to the top prediction.
    clf_high = DecisionClassifier(client=client, min_confidence=95.0)
    fallback = clf_high.classify(
        img, classes, class_mode="strict", classification_mode="multi"
    )
    assert [p["class"] for p in fallback] == ["cat"]


def test_classifier_close_delegates_to_client():
    client = FakeDecisionClient()
    clf = DecisionClassifier(client=client)
    clf.close()
    assert client.closed is True


def test_resolve_decision_config_variants():
    flat = resolve_decision_config(
        {
            "decision_base_url": "https://openrouter.ai/api/v1",
            "decision_api_key": "k",
            "decision_model": "typesafe/jev-1.14",
            "decision_min_confidence": 12,
            "decision_box_min_confidence": 0.6,
            "decision_existence_threshold": 0.7,
            "decision_timeout": 30,
            "decision_retries": 2,
        }
    )
    assert flat == {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "k",
        "model": "typesafe/jev-1.14",
        "min_confidence": 12,
        "box_min_confidence": 0.6,
        "existence_threshold": 0.7,
        "timeout": 30,
        "retries": 2,
        "max_instances": 5,
        "coord_mode": "box",
        "grid_cells": 10,
    }
    nested = resolve_decision_config(
        {"decision_config": {"base_url": "https://x", "model": "m"}}
    )
    assert nested == {"base_url": "https://x", "model": "m"}
    ns = SimpleNamespace(
        decision_base_url="https://ns",
        decision_api_key=None,
        decision_model="typesafe/jev-latest",
        decision_min_confidence=5,
        decision_box_min_confidence=0.4,
        decision_existence_threshold=0.3,
        decision_timeout=10,
        decision_retries=4,
    )
    parsed = resolve_decision_config(ns)
    assert parsed["base_url"] == "https://ns"
    assert parsed["api_key"] is None
    assert parsed["model"] == "typesafe/jev-latest"
    assert cli_helper_compatible(parsed)

    # A PipelineConfig's chat-completions api_key default ("not-needed") must
    # not shadow an unset decision_api_key (which should fall back to env).
    ns_with_chat_key = SimpleNamespace(
        decision_api_key=None,
        api_key="not-needed",
    )
    assert resolve_decision_config(ns_with_chat_key)["api_key"] is None
    assert (
        resolve_decision_config({"decision_api_key": None, "api_key": "not-needed"})[
            "api_key"
        ]
        is None
    )


def cli_helper_compatible(cfg):
    return set(cfg) == {
        "base_url",
        "api_key",
        "model",
        "min_confidence",
        "box_min_confidence",
        "existence_threshold",
        "timeout",
        "retries",
        "max_instances",
        "coord_mode",
        "grid_cells",
    }


def test_normalize_base_url_and_box_support():
    assert normalize_base_url("https://openrouter.ai/api/v1/") == (
        "https://openrouter.ai/api/v1"
    )
    assert normalize_base_url("https://x/api/decisions/") == "https://x/api"
    assert normalize_base_url(None) == "https://openrouter.ai/api/v1"
    assert model_supports_box("typesafe/jev-1.14") is True
    assert model_supports_box("~typesafe/jev-latest") is True
    assert model_supports_box("typesafe/jev-1.20") is True
    assert model_supports_box("typesafe/jev-1.13") is False
    assert model_supports_box("cloudflare/clef-flash") is False
    assert model_supports_box(None) is False


def test_decisions_client_request_and_auth_env(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"answers": {"label": {"noul": 0.5}}})

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    transport = httpx.MockTransport(handler)
    client = DecisionsClient(
        base_url="https://openrouter.ai/api/v1/",
        api_key="sk-test",
        model="typesafe/jev-1.14",
        retries=1,
        transport=transport,
    )
    out = client.request(
        state=["hi"], questions={"label": noul_question("q")}, model="typesafe/jev-1.14"
    )
    assert out == {"answers": {"label": {"noul": 0.5}}}
    req = seen[-1]
    assert req.method == "POST"
    assert str(req.url) == "https://openrouter.ai/api/v1/decisions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content.decode())
    assert body == {
        "model": "typesafe/jev-1.14",
        "state": ["hi"],
        "questions": {"label": {"type": "noul", "instructions": "q"}},
    }

    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    env_client = DecisionsClient(
        base_url="https://openrouter.ai/api/v1",
        api_key="",
        retries=1,
        transport=httpx.MockTransport(handler),
    )
    env_client.request(state=["hi"], questions={})
    assert seen[-1].headers["authorization"] == "Bearer env-key"
    client.close()
    env_client.close()


def test_decisions_client_retries_429_and_5xx(monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "rate limited"}},
                headers={"retry-after": "2.5"},
            )
        if len(calls) == 2:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json={"answers": {}})

    sleeps = []
    monkeypatch.setattr(decisions.client.time, "sleep", lambda s: sleeps.append(s))
    client = DecisionsClient(
        base_url="https://example.test/api/v1",
        api_key="k",
        retries=3,
        transport=httpx.MockTransport(handler),
    )
    assert client.request(state="x", questions={}) == {"answers": {}}
    assert len(calls) == 3
    assert sleeps[0] == 2.5
    assert sleeps[1] == pytest.approx(3.0)


def test_decisions_client_error_mapping():
    def box_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"error": {"message": "Box questions are not supported"}}
        )

    client = DecisionsClient(
        base_url="https://example.test/api/v1",
        api_key="k",
        retries=1,
        transport=httpx.MockTransport(box_error),
    )
    with pytest.raises(DecisionsError, match="Jev 1.14") as exc:
        client.request(state="x", questions={})
    assert exc.value.status_code == 400

    calls = []

    def unauthorized(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, json={"error": "bad key"})

    client = DecisionsClient(
        base_url="https://example.test/api/v1",
        api_key="k",
        retries=3,
        transport=httpx.MockTransport(unauthorized),
    )
    with pytest.raises(DecisionsError, match="HTTP 401") as exc:
        client.request(state="x", questions={})
    assert exc.value.status_code == 401
    assert len(calls) == 1  # 4xx except 429 is not retried

    bad_json = DecisionsClient(
        base_url="https://example.test/api/v1",
        retries=1,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=b"not-json")
        ),
    )
    with pytest.raises(DecisionsError, match="invalid JSON"):
        bad_json.request(state="x", questions={})


def test_decisions_client_list_models_filters():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json={"data": [{"id": "typesafe/jev-1.14"}, {"id": "bridge/x"}]}
        )

    client = DecisionsClient(
        base_url="https://example.test/api/v1",
        api_key="k",
        transport=httpx.MockTransport(handler),
    )
    models = client.list_models(output_modalities="decisions", input_modalities="image")
    assert [m["id"] for m in models] == ["typesafe/jev-1.14", "bridge/x"]
    req = seen[-1]
    assert req.method == "GET"
    assert req.url.path == "/api/v1/models"
    assert req.url.params["output_modalities"] == "decisions"
    assert req.url.params["input_modalities"] == "image"


def _full_box():
    return {"top": 0.0, "bottom": 1.0, "left": 0.0, "right": 1.0}


def _count_response(counts, exists_probability=0.9):
    answers = {}
    for i, count in enumerate(counts):
        if count <= 0:
            answers[f"count_{i}"] = {
                "type": "choice",
                "choice": "0",
                "probabilities": {"0": 1.0},
                "confidence": 1.0,
            }
        else:
            answers[f"count_{i}"] = {
                "type": "choice",
                "choice": str(count),
                "probabilities": {
                    str(count): exists_probability,
                    "0": 1.0 - exists_probability,
                },
                "confidence": exists_probability,
            }
    return {"answers": answers}


def _detection_responder(
    counts, boxes=None, exists_probability=0.9, box_confidence=0.9
):
    """Respond to the count request and the follow-up Box request."""

    def responder(state, questions, model):
        if any(key.startswith("count_") for key in questions):
            return _count_response(counts, exists_probability)
        answers = {}
        for i, count in enumerate(counts):
            for j in range(count):
                key = f"box_{i}_{j}"
                if key not in questions:
                    continue
                box = _full_box()
                conf = box_confidence
                if boxes is not None and i < len(boxes) and j < len(boxes[i]):
                    item = boxes[i][j]
                    if isinstance(item, dict) and "box" in item:
                        box = item["box"]
                        conf = item.get("confidence", box_confidence)
                    else:
                        box = item
                answers[key] = {"type": "box", "box": box, "confidence": conf}
        return {"answers": answers}

    return responder


def test_detect_image_questions_and_thresholds():
    client = FakeDecisionClient(
        responder=_detection_responder([1, 1], exists_probability=0.9)
    )
    clf = DecisionClassifier(
        client=client, existence_threshold=0.5, box_min_confidence=0.5
    )
    dets = detect_image_with_decisions(
        clf,
        Image.new("RGB", (640, 480), color=(20, 30, 40)),
        ["cat", "dog"],
        "cat: a feline",
    )
    assert dets == [
        {"label": "cat", "bbox_2d": [0, 0, 1000, 1000], "confidence": 0.9},
        {"label": "dog", "bbox_2d": [0, 0, 1000, 1000], "confidence": 0.9},
    ]
    assert len(client.requests) == 2
    count_req, box_req = client.requests
    assert count_req["questions"]["count_0"]["type"] == "choice"
    assert count_req["questions"]["count_1"]["type"] == "choice"
    assert "cat: a feline" in count_req["state"][0]
    assert box_req["questions"]["box_0_0"]["type"] == "box"
    assert box_req["questions"]["box_1_0"]["type"] == "box"
    assert "cat: a feline" in box_req["state"][0]

    # Existence threshold filters the detection before any Box request.
    skip_client = FakeDecisionClient(
        responder=_detection_responder([1], exists_probability=0.4)
    )
    high_exist = DecisionClassifier(
        client=skip_client, existence_threshold=0.5, box_min_confidence=0.5
    )
    assert (
        detect_image_with_decisions(high_exist, Image.new("RGB", (300, 300)), ["cat"])
        == []
    )
    assert len(skip_client.requests) == 1

    # Box confidence threshold filters the detection.
    low_clf = DecisionClassifier(
        client=FakeDecisionClient(
            responder=_detection_responder([1], box_confidence=0.2)
        ),
        box_min_confidence=0.5,
    )
    assert (
        detect_image_with_decisions(low_clf, Image.new("RGB", (300, 300)), ["cat"])
        == []
    )


def test_detect_multiple_instances_and_dedupes():
    boxes = [
        [
            {"top": 0.0, "bottom": 0.4, "left": 0.0, "right": 0.4},
            {"top": 0.0, "bottom": 0.4, "left": 0.5, "right": 1.0},
            {"top": 0.0, "bottom": 0.4, "left": 0.0, "right": 0.4},
        ]
    ]
    client = FakeDecisionClient(responder=_detection_responder([3], boxes=boxes))
    clf = DecisionClassifier(client=client)
    dets = detect_image_with_decisions(
        clf, Image.new("RGB", (300, 300)), ["cat"], max_instances=3
    )
    # First and third boxes are duplicates; only two unique boxes survive.
    assert len(dets) == 2
    assert dets[0]["bbox_2d"] == [0, 0, 400, 400]
    assert dets[1]["bbox_2d"] == [500, 0, 1000, 400]
    box_req = client.requests[-1]["questions"]
    assert set(box_req) == {"box_0_0", "box_0_1", "box_0_2"}
    assert "1st cat" in box_req["box_0_0"]["instructions"]
    assert "3rd cat" in box_req["box_0_2"]["instructions"]

    # Count 0 for every category skips the Box request entirely.
    zero_client = FakeDecisionClient(responder=_detection_responder([0]))
    zero_clf = DecisionClassifier(client=zero_client)
    assert (
        detect_image_with_decisions(zero_clf, Image.new("RGB", (300, 300)), ["cat"])
        == []
    )
    assert len(zero_client.requests) == 1

    # Per-classifier max_instances caps count options and box questions.
    capped_client = FakeDecisionClient(responder=_detection_responder([5]))
    capped_clf = DecisionClassifier(client=capped_client, max_instances=2)
    detect_image_with_decisions(capped_clf, Image.new("RGB", (300, 300)), ["cat"])
    count_q = capped_client.requests[0]["questions"]["count_0"]
    assert "2+" in count_q["criteria"]
    box_q = capped_client.requests[1]["questions"]
    assert set(box_q) == {"box_0_0", "box_0_1"}


def _grid_answer(value, confidence=0.9):
    return {
        "type": "choice",
        "choice": str(value),
        "probabilities": {str(value): confidence},
        "confidence": confidence,
    }


def _grid_detection_responder(
    counts, cell_sets=None, exists_probability=0.9, confidence=0.9
):
    def responder(state, questions, model):
        if any(key.startswith("count_") for key in questions):
            return _count_response(counts, exists_probability)
        answers = {}
        for i, count in enumerate(counts):
            for j in range(count):
                spec = {"tl_col": 1, "tl_row": 1, "br_col": 10, "br_row": 10}
                if cell_sets and i < len(cell_sets) and j < len(cell_sets[i]):
                    spec = {**spec, **cell_sets[i][j]}
                per_conf = spec.pop("_confidence", confidence)
                for prefix in ("tl_row", "tl_col", "br_row", "br_col"):
                    key = f"{prefix}_{i}_{j}"
                    if key not in questions:
                        continue
                    c = per_conf
                    if isinstance(per_conf, dict):
                        c = per_conf.get(prefix, confidence)
                    answers[key] = _grid_answer(spec[prefix], c)
        return {"answers": answers}

    return responder


def test_detect_grid_mode_uses_classification_choice_questions():
    cells = [[{"tl_col": 3, "tl_row": 2, "br_col": 9, "br_row": 8}]]
    client = FakeDecisionClient(
        model="cloudflare/clef-flash",
        responder=_grid_detection_responder([1], cells, confidence=0.85),
    )
    clf = DecisionClassifier(
        client=client, coord_mode="grid", grid_cells=10, box_min_confidence=0.5
    )
    dets = detect_image_with_decisions(
        clf, Image.new("RGB", (300, 300)), ["cat"], "cat: a feline"
    )
    assert dets == [
        {"label": "cat", "bbox_2d": [200, 100, 900, 800], "confidence": 0.9}
    ]
    assert len(client.requests) == 2
    grid_req = client.requests[-1]
    assert set(grid_req["questions"]) == {
        "tl_row_0_0",
        "tl_col_0_0",
        "br_row_0_0",
        "br_col_0_0",
    }
    assert all(q["type"] == "choice" for q in grid_req["questions"].values())
    row_q = grid_req["questions"]["tl_row_0_0"]
    assert list(row_q["criteria"]) == [str(i) for i in range(1, 11)]
    assert "topmost" in row_q["criteria"]["1"]
    assert "bottommost" in row_q["criteria"]["10"]
    col_q = grid_req["questions"]["tl_col_0_0"]
    assert "leftmost" in col_q["criteria"]["1"]
    assert "rightmost" in col_q["criteria"]["10"]
    assert "10 x 10 grid" in grid_req["state"][0]
    assert "conceptual" in grid_req["state"][0]
    assert "no grid lines are drawn" in grid_req["state"][0]
    assert "letterbox" in grid_req["state"][0]
    assert "cat: a feline" in grid_req["state"][0]


def test_detect_grid_mode_thresholds_dedupe_and_tiling():
    # Two requested instances resolving to the same cells are deduped.
    cells = [
        [
            {"tl_col": 1, "tl_row": 1, "br_col": 4, "br_row": 4},
            {"tl_col": 1, "tl_row": 1, "br_col": 4, "br_row": 4},
        ]
    ]
    client = FakeDecisionClient(responder=_grid_detection_responder([2], cells))
    clf = DecisionClassifier(
        client=client, coord_mode="grid", grid_cells=10, box_min_confidence=0.5
    )
    dets = detect_image_with_decisions(
        clf, Image.new("RGB", (300, 300)), ["cat"], max_instances=2
    )
    assert len(dets) == 1
    assert dets[0]["bbox_2d"] == [0, 0, 400, 400]
    grid_q = client.requests[1]["questions"]
    assert "2nd cat" in grid_q["tl_row_0_1"]["instructions"]

    # Any corner question below box_min_confidence drops the instance.
    low_cells = [
        [
            {
                "tl_col": 1,
                "tl_row": 1,
                "br_col": 4,
                "br_row": 4,
                "_confidence": {
                    "tl_row": 0.9,
                    "tl_col": 0.9,
                    "br_row": 0.2,
                    "br_col": 0.9,
                },
            }
        ]
    ]
    low_client = FakeDecisionClient(responder=_grid_detection_responder([1], low_cells))
    low_clf = DecisionClassifier(
        client=low_client, coord_mode="grid", box_min_confidence=0.5
    )
    assert (
        detect_image_with_decisions(low_clf, Image.new("RGB", (300, 300)), ["cat"])
        == []
    )

    # Existence threshold skips the grid request entirely.
    skip_client = FakeDecisionClient(
        responder=_grid_detection_responder([1], exists_probability=0.4)
    )
    skip_clf = DecisionClassifier(
        client=skip_client, coord_mode="grid", existence_threshold=0.5
    )
    assert (
        detect_image_with_decisions(skip_clf, Image.new("RGB", (300, 300)), ["cat"])
        == []
    )
    assert len(skip_client.requests) == 1

    # Grid tiling maps cell boxes back into original coordinates.
    tile_client = FakeDecisionClient(
        responder=_grid_detection_responder([1], confidence=0.9)
    )
    tile_clf = DecisionClassifier(client=tile_client, coord_mode="grid")
    tiled = detect_image_with_decisions(
        tile_clf,
        Image.new("RGB", (600, 400), color=(10, 10, 10)),
        ["cat"],
        use_tiling=True,
        tile_size=512,
        tile_overlap=0.2,
    )
    assert len(tile_client.requests) == 4
    assert len(tiled) == 1
    assert tiled[0]["label"] == "cat"


def test_detect_rejects_open_world_empty_and_non_box_models():
    clf = DecisionClassifier(client=FakeDecisionClient())
    img = Image.new("RGB", (300, 300))
    with pytest.raises(ValueError, match="at least one category"):
        detect_image_with_decisions(clf, img, [])
    with pytest.raises(ValueError, match="open-world"):
        detect_image_with_decisions(clf, img, ["*"])
    old = DecisionClassifier(client=FakeDecisionClient(model="typesafe/jev-1.13"))
    with pytest.raises(ValueError, match="Jev 1.14"):
        detect_image_with_decisions(old, img, ["cat"])


def test_detect_tiling_maps_to_original_coordinates():
    calls = []
    base_responder = _detection_responder([1])

    def responder(state, questions, model):
        calls.append(state)
        return base_responder(state, questions, model)

    client = FakeDecisionClient(responder=responder)
    clf = DecisionClassifier(client=client)
    img = Image.new("RGB", (600, 400), color=(10, 10, 10))
    dets = detect_image_with_decisions(
        clf, img, ["cat"], use_tiling=True, tile_size=512, tile_overlap=0.2
    )
    # 600x400 with 512 tiles produces 2 tiles -> 2 requests (count + box) each.
    assert len(calls) == 4
    assert len(dets) == 1  # NMS collapses near-duplicate tile detections
    assert dets[0]["label"] == "cat"
    assert dets[0]["bbox_2d"] in ([0, 0, 853, 1000], [147, 0, 1000, 1000])
    assert detections_to_raw_text(dets) == json.dumps(
        [{"label": "cat", "bbox_2d": dets[0]["bbox_2d"]}]
    )


def test_decision_pipeline_single_pass_skips_judge(tmp_path):
    from free_detection import ObjectDetectionPipeline

    client = FakeDecisionClient(responder=_detection_responder([1]))
    clf = DecisionClassifier(client=client)
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (320, 240), color=(90, 120, 150)).save(image_path)

    pipeline = ObjectDetectionPipeline(
        detector_model=clf.model,
        judge_model=clf.model,
        max_rounds=3,
        decision_classifier=clf,
    )
    assert pipeline.max_rounds == 1
    best, history = pipeline.run(
        image_path=str(image_path),
        categories=["cat"],
        category_definitions="",
        show_plot=False,
        output_dir=str(tmp_path / "out"),
    )
    assert len(history) == 1
    assert history[0].score == 0
    assert "Judge skipped" in history[0].feedback
    assert best["detections"][0]["label"] == "cat"
    assert best["detections"][0]["bbox_2d"] == [0, 0, 1000, 1000]
    assert (tmp_path / "out" / "best_annotated.jpg").is_file()
    assert (
        json.loads((tmp_path / "out" / "best_detections.json").read_text())[0]["label"]
        == "cat"
    )


def test_auto_annotation_detect_defect_uses_decision_classifier():
    from auto_annotation.image_io import detect_defect

    class FakeClassifier:
        def __init__(self):
            self.calls = []

        def classify_crop(self, crop, classes, **kwargs):
            self.calls.append((classes, kwargs))
            return {"class": "hole", "confidence": 80.0, "reasoning": "x"}

    clf = FakeClassifier()
    crop = Image.new("RGB", (300, 300), color=(0, 0, 0))
    out = detect_defect(
        crop,
        None,
        "model",
        ["hole", "stain"],
        class_mode="hybrid",
        class_definitions="- hole: missing fabric",
        decision_classifier=clf,
    )
    assert out["class"] == "hole"
    assert out["confidence"] == 4  # decision 0-100 scaled to auto_label 1-5
    assert clf.calls[0][0] == ["hole", "stain"]
    assert clf.calls[0][1]["class_mode"] == "hybrid"
    assert clf.calls[0][1]["class_definitions"] == "- hole: missing fabric"


def test_pipeline_config_and_decision_config_validation():
    from schemes.argument import PipelineConfig

    cfg = PipelineConfig(task="free_detection", images=["img.jpg"])
    assert cfg.use_decision_model is False
    assert cfg.decision_model == "typesafe/jev-1.14"
    assert cfg.decision_base_url == "https://openrouter.ai/api/v1"
    assert cfg.decision_existence_threshold == 0.5
    assert cfg.decision_max_instances == 5
    assert cfg.decision_coord_mode == "box"
    assert cfg.decision_grid_cells == 10
    assert cfg.prep_grid_coords == "numeric"
    assert cfg.prep_grid_cells == 10

    with pytest.raises(ValueError, match="between 0 and 100"):
        PipelineConfig(decision_min_confidence=101)
    with pytest.raises(ValueError, match="between 0 and 1"):
        PipelineConfig(decision_box_min_confidence=1.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        PipelineConfig(decision_existence_threshold=-0.1)
    with pytest.raises(ValueError, match="> 0"):
        PipelineConfig(decision_timeout=0)
    with pytest.raises(ValueError, match=">= 1"):
        PipelineConfig(decision_retries=0)
    with pytest.raises(ValueError, match=">= 1"):
        PipelineConfig(decision_max_instances=0)
    with pytest.raises(ValueError, match=">= 2"):
        PipelineConfig(decision_grid_cells=1)
    with pytest.raises(ValueError, match=">= 2"):
        PipelineConfig(prep_grid_cells=1)
    with pytest.raises(ValueError, match="no Batch API"):
        PipelineConfig(use_decision_model=True, use_batch_api=True)


def test_unified_cli_parses_decision_flags():
    import main as cli_main
    from schemes.argument import PipelineConfig

    cfg = cli_main.parse_args(
        [
            "--task",
            "classify",
            "-i",
            "img.jpg",
            "--use_decision_model",
            "--decision_model",
            "~typesafe/jev-latest",
            "--decision_api_key",
            "sk-test",
            "--decision_base_url",
            "https://openrouter.ai/api/v1",
            "--decision_min_confidence",
            "25",
            "--decision_box_min_confidence",
            "0.7",
            "--decision_existence_threshold",
            "0.6",
            "--decision_timeout",
            "45",
            "--decision_retries",
            "2",
            "--decision_max_instances",
            "7",
            "--decision_coord_mode",
            "grid",
            "--decision_grid_cells",
            "12",
        ]
    )
    assert isinstance(cfg, PipelineConfig)
    assert cfg.use_decision_model is True
    assert cfg.decision_model == "~typesafe/jev-latest"
    assert cfg.decision_api_key == "sk-test"
    assert cfg.decision_min_confidence == 25
    assert cfg.decision_box_min_confidence == 0.7
    assert cfg.decision_existence_threshold == 0.6
    assert cfg.decision_timeout == 45
    assert cfg.decision_retries == 2
    assert cfg.decision_max_instances == 7
    assert cfg.decision_coord_mode == "grid"
    assert cfg.decision_grid_cells == 12


def test_web_endpoint_config_and_settings_masking(monkeypatch):
    from api import settings_store

    base = copy.deepcopy(settings_store.DEFAULTS)
    base["endpoint_mode"] = "decisions"
    base["decisions"]["api_key"] = "sk-secret"
    base["decisions"]["model"] = "typesafe/jev-1.14"
    base["decisions"]["min_confidence"] = 15
    base["decisions"]["box_min_confidence"] = 0.65
    base["decisions"]["existence_threshold"] = 0.55
    base["decisions"]["max_instances"] = 4
    base["decisions"]["coord_mode"] = "grid"
    base["decisions"]["grid_cells"] = 8
    monkeypatch.setattr(settings_store, "_settings", base)

    masked = settings_store.get_settings(mask=True)
    assert masked["decisions"]["api_key"] == settings_store._MASK
    raw = settings_store.get_raw_settings()
    assert raw["decisions"]["api_key"] == "sk-secret"

    ep = settings_store.endpoint_config()
    assert ep["use_decision_model"] is True
    assert ep["use_external_api"] is False
    assert ep["decision_api_key"] == "sk-secret"
    assert ep["decision_model"] == "typesafe/jev-1.14"
    assert ep["decision_min_confidence"] == 15
    assert ep["decision_box_min_confidence"] == 0.65
    assert ep["decision_existence_threshold"] == 0.55
    assert ep["decision_max_instances"] == 4
    assert ep["decision_coord_mode"] == "grid"
    assert ep["decision_grid_cells"] == 8

    base["endpoint_mode"] = "external"
    ep_ext = settings_store.endpoint_config()
    assert ep_ext["use_external_api"] is True
    assert ep_ext["use_decision_model"] is False
    assert ep_ext["decision_model"] == "typesafe/jev-1.14"


def test_web_settings_test_endpoint_decisions(monkeypatch):
    from api.routers import settings as settings_router
    from api.schemas import EndpointTestRequest

    monkeypatch.setattr(
        DecisionsClient,
        "list_models",
        lambda self, **kwargs: [
            {"id": "typesafe/jev-1.14"},
            {"id": "cloudflare/clef-flash"},
        ],
    )
    res = settings_router.test_endpoint(
        EndpointTestRequest(
            url="https://openrouter.ai/api/v1",
            api_key="sk-test",
            model="typesafe/jev-1.14",
            mode="decisions",
        )
    )
    assert res["ok"] is True
    assert res["model_available"] is True
    assert res["box_support"] is True
    assert "Box detection" in res["message"]
    assert res["models"] == ["typesafe/jev-1.14", "cloudflare/clef-flash"]

    classification_only = settings_router.test_endpoint(
        EndpointTestRequest(
            url="https://openrouter.ai/api/v1",
            api_key="sk-test",
            model="cloudflare/clef-flash",
            mode="decisions",
        )
    )
    assert classification_only["box_support"] is False
    assert "Classification only" in classification_only["message"]


def test_realtime_decision_request_validation():
    from interface.realtime.handlers import validate_decision_realtime_request

    decision_cfg = {"use_decision_model": True}
    assert (
        validate_decision_realtime_request("strict", "cat, dog", decision_cfg) is None
    )
    assert validate_decision_realtime_request("hybrid", "cat", decision_cfg) is None
    assert "Strict or Hybrid" in validate_decision_realtime_request(
        "free", "", decision_cfg
    )
    assert "Strict or Hybrid" in validate_decision_realtime_request(
        "strict", "*", decision_cfg
    )
    assert "explicit category" in validate_decision_realtime_request(
        "strict", "  ", decision_cfg
    )
    assert validate_decision_realtime_request("free", "", None) is None


def test_web_classify_rejects_free_mode_for_decisions(monkeypatch):
    import asyncio

    from api import settings_store
    from api.services.classify_service import classify_regions

    monkeypatch.setattr(
        settings_store,
        "endpoint_config",
        lambda: {"use_decision_model": True},
    )
    with pytest.raises(ValueError, match="closed-set only"):
        asyncio.run(
            classify_regions(
                Image.new("RGB", (300, 300)),
                [{"x1": 10, "y1": 10, "x2": 100, "y2": 100}],
                "cat, dog",
                mode="free",
            )
        )
