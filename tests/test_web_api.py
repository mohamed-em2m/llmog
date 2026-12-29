"""Web API regression tests for the React console backend."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

from api import config, settings_store
from api.main import app
from api.routers import server as server_router
from api.services import batch_service
from fastapi.testclient import TestClient
from PIL import Image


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


def test_image_bytes_respects_max_edge(monkeypatch):
    import io

    payload = {"image": Image.new("RGB", (1000, 500), color=(10, 20, 30))}
    monkeypatch.setattr(batch_service, "_image_payload", lambda _run, _stem: payload)

    data = batch_service.image_bytes("run-1", "sample", max_edge=200)
    assert data is not None
    with Image.open(io.BytesIO(data)) as img:
        assert max(img.size) == 200


def test_run_boxes_normalizes_and_clamps(tmp_path, monkeypatch):
    stem_dir = tmp_path / "run_x" / "sample"
    stem_dir.mkdir(parents=True)
    (stem_dir / "best_detections.json").write_text(
        '[{"label": "dog", "score": 8, "bbox_2d": [10, 20, 500, 600]},'
        ' {"label": "bad", "bbox_2d": [500, 500, 500, 600]},'
        ' {"label": "no-box"}]',
        encoding="utf-8",
    )
    monkeypatch.setattr(batch_service, "get_job", lambda _run: None)
    monkeypatch.setattr(batch_service.paths, "run_dir", lambda _run: tmp_path / "run_x")

    boxes = batch_service.run_boxes("run_x")
    assert boxes is not None
    assert list(boxes["sample"]) == [
        {"label": "dog", "score": 0.8, "bbox": [0.01, 0.02, 0.49, 0.58]}
    ]


def test_batch_boxes_endpoint_returns_map(monkeypatch):
    monkeypatch.setattr(settings_store, "get_token", lambda: "")
    monkeypatch.setattr(batch_service, "run_summary", lambda _run: {"id": "r1"})
    monkeypatch.setattr(
        batch_service, "run_boxes", lambda _run: {"a": [{"label": "x"}]}
    )

    with TestClient(app) as client:
        res = client.get("/api/batch/runs/r1/boxes")
    assert res.status_code == 200
    assert res.json() == {"boxes": {"a": [{"label": "x"}]}}


def test_public_url_reads_tunnel_file_and_env_override(tmp_path, monkeypatch):
    url_file = tmp_path / "tunnel_url"
    url_file.write_text(" https://quick.trycloudflare.com \n", encoding="utf-8")
    monkeypatch.setattr(config, "TUNNEL_URL_FILE", url_file)
    monkeypatch.delenv("LLMOG_PUBLIC_URL", raising=False)

    assert config.public_url() == "https://quick.trycloudflare.com"

    monkeypatch.setenv("LLMOG_PUBLIC_URL", "https://tunnel.example.com")
    assert config.public_url() == "https://tunnel.example.com"

    url_file.unlink()
    monkeypatch.delenv("LLMOG_PUBLIC_URL")
    assert config.public_url() == ""


def test_interface_package_does_not_eagerly_import_app_builder():
    code = (
        "import sys; sys.path.insert(0, 'llmog'); "
        "import interface.state; "
        "assert 'interface.app_builder' not in sys.modules; "
        "from interface import build_app; "
        "assert callable(build_app)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_tunnel_endpoint_reports_public_url(monkeypatch):
    monkeypatch.setattr(settings_store, "get_token", lambda: "")
    monkeypatch.setattr(config, "public_url", lambda: "https://quick.trycloudflare.com")
    with TestClient(app) as client:
        res = client.get("/api/tunnel")

    assert res.status_code == 200
    assert res.json() == {
        "url": "https://quick.trycloudflare.com",
        "provider": "cloudflare",
    }
