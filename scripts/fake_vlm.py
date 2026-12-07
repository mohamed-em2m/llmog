#!/usr/bin/env python3
"""Tiny OpenAI-compatible fake VLM used for local end-to-end verification.

It understands the three response shapes the console consumes:

* detector  -> ``<answer>[{"label": ..., "bbox_2d": [...]}]</answer>``
* judge     -> ``<score>9</score><feedback>...</feedback><actions></actions>``
* region    -> ``{"class": ..., "confidence": 88, "reasoning": "..."}``

Run::

    python scripts/fake_vlm.py --port 9099
"""

from __future__ import annotations

import argparse
import json
import re
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="fake-vlm")

_KNOWN_CLASSES = [
    "hole",
    "stain",
    "tear",
    "cut",
    "knot",
    "weaving_defect",
    "person",
    "car",
    "bicycle",
    "dog",
    "cat",
    "chair",
    "bottle",
    "laptop",
    "cell_phone",
    "book",
    "object",
]


def _texts(messages) -> str:
    parts = []
    for message in messages or []:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text") or "")
                elif isinstance(item, str):
                    parts.append(item)
    return "\n".join(parts)


def _first_class(prompt: str) -> str:
    # Priority/Available target classes: ['person', 'car'] or "person, car"
    for marker in (
        "Available target classes:",
        "Priority target classes:",
        "Priority target classes:",
    ):
        idx = prompt.find(marker)
        if idx == -1:
            continue
        rest = prompt[idx + len(marker) :].split("\n", 1)[0]
        for name in _KNOWN_CLASSES:
            if re.search(rf"\b{re.escape(name)}\b", rest, re.IGNORECASE):
                return name
    for name in _KNOWN_CLASSES:
        if re.search(rf"\b{re.escape(name)}\b", prompt, re.IGNORECASE):
            return name
    return "object"


def _respond(prompt: str) -> str:
    lower = prompt.lower()
    is_batch = "json array" in lower and "region" in lower
    is_region = "respond with only valid json" in lower and '"class"' in lower
    is_judge = "<score>" in lower or "judge" in lower or "critique" in lower
    if is_batch:
        match = re.search(r"array of (\d+) objects", prompt)
        count = int(match.group(1)) if match else 1
        items = []
        for index in range(count):
            items.append(
                {
                    "region": index + 1,
                    "class": _first_class(prompt),
                    "confidence": 88,
                    "reasoning": "fake-vlm batched match",
                }
            )
        return json.dumps(items, separators=(",", ":"))
    if is_region:
        cls = _first_class(prompt)
        return json.dumps(
            {"class": cls, "confidence": 88, "reasoning": "fake-vlm region match"},
            separators=(",", ":"),
        )
    if is_judge:
        return "<score>9</score><feedback>Detections look reasonable.</feedback><actions></actions>"
    cls = _first_class(prompt)
    return (
        "<analysis>fake grid scan</analysis>\n"
        "<answer>["
        + json.dumps(
            {
                "label": cls,
                "bbox_2d": [120, 120, 480, 480],
            },
            separators=(",", ":"),
        )
        + ","
        + json.dumps(
            {"label": cls, "bbox_2d": [520, 520, 860, 860]},
            separators=(",", ":"),
        )
        + "]</answer>"
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
@app.get("/models")
def models():
    return {
        "object": "list",
        "data": [{"id": "fake-vlm", "object": "model", "created": 0}],
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    prompt = _texts(body.get("messages"))
    content = _respond(prompt)
    return JSONResponse(
        {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "fake-vlm"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 32,
                "completion_tokens": 32,
                "total_tokens": 64,
            },
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9099)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
