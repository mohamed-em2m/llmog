"""Web API regression tests for the React console backend."""

from __future__ import annotations

import copy

from fastapi.testclient import TestClient
from PIL import Image

from api import settings_store
from api.main import app
from api.routers import server as server_router
from api.services import batch_service


def test_server_events_returns_terminal_snapshot_and_closes(monkeypatch):
    monkeypatch.setattr(settings_store, "get_token", lambda: "")
    saved = copy.deepcopy(server_router._STATE)
    try:
        with server_router._LOCK:
            server_router._STATE.update(
                {
                    "phase": "stopped",
                    "starting": False,
                    "messages": [{"ts": 1.0, "text": "Server stopped."}],
                    "error": None,
                }
            )
        with TestClient(app) as client:
            res = client.get("/api/server/events")
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        assert '"phase": "stopped"' in res.text
        assert '"starting": false' in res.text
        assert "Server stopped." in res.text
    finally:
        with server_router._LOCK:
            server_router._STATE.update(saved)


def test_batch_image_detail_exposes_round_detections(monkeypatch):
    det = {"label": "dog", "bbox_2d": [10, 20, 50, 60], "confidence": 8}
    payload = {
        "image": Image.new("RGB", (100, 100), color=(40, 40, 40)),
        "rounds": [
            {
                "round": 1,
                "score": 8,
                "feedback": "ok",
                "raw_text": "<answer>[]</answer>",
                "parse_error": None,
                "detections": [det],
            }
        ],
        "detections": [det],
        "grid": {},
    }
    monkeypatch.setattr(batch_service, "_image_payload", lambda _run, _stem: payload)
    monkeypatch.setattr(batch_service, "_image_status", lambda _run, _stem: {})

    detail = batch_service.image_detail("run-1", "sample")

    assert detail is not None
    assert detail["rounds"][0]["detections"] == [det]
    assert detail["rounds"][0]["detections_count"] == 1
    assert detail["rounds"][0]["raw_text"] == "<answer>[]</answer>"
