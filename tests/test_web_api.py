"""Web API regression tests for the React console backend."""

from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
from pathlib import Path

from api import config, settings_store
from api.main import app
from api.routers import server as server_router
from api.services import batch_service, image_dataset
from fastapi.testclient import TestClient
from PIL import Image
import pytest


def _png_bytes(color: tuple[int, int, int] = (120, 40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_png(path: Path, color: tuple[int, int, int] = (120, 40, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(color))


def _isolate_uploads(tmp_path, monkeypatch) -> None:
    upload_dir = tmp_path / "uploads"
    web_data = tmp_path / "web_data"
    upload_dir.mkdir(parents=True, exist_ok=True)
    web_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(config, "WEB_DATA_DIR", web_data)
    monkeypatch.setattr(settings_store, "get_token", lambda: "")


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


def test_upload_returns_errors_groups_and_lists_recent_first(tmp_path, monkeypatch):
    _isolate_uploads(tmp_path, monkeypatch)
    with TestClient(app) as client:
        res = client.post(
            "/api/uploads",
            files=[
                ("files", ("sub/a.png", _png_bytes(), "image/png")),
                ("files", ("bad.png", b"not-an-image", "image/png")),
                ("files", ("sub/b.png", _png_bytes((10, 20, 30)), "image/png")),
            ],
            data={"group": "grp-1"},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["received"] == 3
        assert len(payload["items"]) == 2
        assert len(payload["errors"]) == 1
        assert "bad.png" in payload["errors"][0]
        assert all(item["source"]["group"] == "grp-1" for item in payload["items"])
        assert payload["items"][0]["name"] == "sub/a.png"

        first_id = payload["items"][0]["id"]
        second_id = payload["items"][1]["id"]
        for upload_id, ts in ((first_id, 100.0), (second_id, 200.0)):
            meta_path = config.UPLOAD_DIR / upload_id / "meta.json"
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            data["imported_at"] = ts
            meta_path.write_text(json.dumps(data), encoding="utf-8")

        listed = client.get("/api/uploads")
        assert listed.status_code == 200
        assert [item["id"] for item in listed.json()["items"]] == [
            second_id,
            first_id,
        ]


def test_create_dataset_from_uploads_dedupes_and_validates(tmp_path, monkeypatch):
    _isolate_uploads(tmp_path, monkeypatch)
    with TestClient(app) as client:
        res = client.post(
            "/api/uploads",
            files=[
                ("files", ("a.png", _png_bytes(), "image/png")),
                ("files", ("b.png", _png_bytes((1, 2, 3)), "image/png")),
            ],
        )
        items = res.json()["items"]
        first, second = items[0]["id"], items[1]["id"]

        created = client.post(
            "/api/datasets/images/from-uploads",
            json={"name": "My uploads", "upload_ids": [first, second, first]},
        )
        assert created.status_code == 200
        dataset = created.json()["dataset"]
        assert dataset["name"] == "My uploads"
        assert dataset["source_type"] == "upload"
        assert dataset["eligible_images"] == 2

        missing = client.post(
            "/api/datasets/images/from-uploads",
            json={"name": "broken", "upload_ids": ["does-not-exist"]},
        )
        assert missing.status_code == 400
        assert "was not found" in missing.json()["detail"]

        empty = client.post(
            "/api/datasets/images/from-uploads",
            json={"name": "broken", "upload_ids": []},
        )
        assert empty.status_code == 422


def test_large_folder_validation_and_batch_subset(tmp_path, monkeypatch):
    _isolate_uploads(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "ALLOW_LOCAL_IMPORT", True)
    monkeypatch.setattr(config, "IMPORT_ROOTS", [tmp_path])
    monkeypatch.setattr(config, "MAX_BATCH_IMAGES", 3)
    folder = tmp_path / "images"
    for index in range(5):
        _make_png(folder / f"img_{index}.png", (index, 10, 10))

    summary = image_dataset.inspect_image_folder(str(folder))
    assert summary["eligible_images"] == 5
    assert summary["max_batch_images"] == 3
    assert summary["truncated"] is False

    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/folder/validate",
            json={"task": "free_annotation", "path": str(folder)},
        )
    assert res.status_code == 200
    assert res.json()["source"]["eligible_images"] == 5

    candidates, total, truncated = batch_service._resolve_candidates(
        {"folder_path": str(folder)}, []
    )
    assert len(candidates) == 5
    assert total == 5
    assert truncated is False

    with pytest.raises(ValueError, match="maximum per run is 3"):
        batch_service._resolve_batch_paths({"folder_path": str(folder)}, [])

    ranged = batch_service._resolve_batch_paths(
        {"folder_path": str(folder), "start_index": 1, "end_index": 4}, []
    )
    assert [Path(p).name for p in ranged] == ["img_1.png", "img_2.png", "img_3.png"]

    sampled = batch_service._resolve_batch_paths(
        {"folder_path": str(folder), "shuffle": True, "seed": 42, "num_samples": 2},
        [],
    )
    again = batch_service._resolve_batch_paths(
        {"folder_path": str(folder), "shuffle": True, "seed": 42, "num_samples": 2},
        [],
    )
    assert len(sampled) == 2
    assert sampled == again

    with pytest.raises(ValueError, match="beyond the source size"):
        batch_service._resolve_batch_paths(
            {"folder_path": str(folder), "start_index": 5}, []
        )
    with pytest.raises(ValueError, match="greater than start index"):
        batch_service._resolve_batch_paths(
            {"folder_path": str(folder), "start_index": 2, "end_index": 2}, []
        )


def test_browse_folders_enforces_roots_and_lists_children(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_store, "get_token", lambda: "")
    monkeypatch.setattr(config, "ALLOW_LOCAL_IMPORT", True)
    monkeypatch.setattr(config, "IMPORT_ROOTS", [tmp_path])
    root = tmp_path / "datasets"
    _make_png(root / "alpha" / "one.png")
    _make_png(root / "alpha" / "two.png")
    _make_png(root / "beta" / "nested" / "three.png")
    (root / ".hidden").mkdir()
    (root / "linked").symlink_to(root / "alpha")

    with TestClient(app) as client:
        roots_res = client.get("/api/datasets/browse-folders")
        assert roots_res.status_code == 200
        roots_body = roots_res.json()
        assert roots_body["path"] == ""
        assert roots_body["roots"] == [str(tmp_path.resolve())]
        assert [f["path"] for f in roots_body["folders"]] == [str(tmp_path.resolve())]

        listing = client.get("/api/datasets/browse-folders", params={"path": str(root)})
        assert listing.status_code == 200
        body = listing.json()
        assert body["parent"] == str(tmp_path.resolve())
        by_name = {f["name"]: f for f in body["folders"]}
        assert set(by_name) == {"alpha", "beta"}
        assert by_name["alpha"]["image_count"] == 2
        assert by_name["alpha"]["has_subfolders"] is False
        assert by_name["beta"]["has_subfolders"] is True

        outside = client.get(
            "/api/datasets/browse-folders", params={"path": str(tmp_path.parent)}
        )
        assert outside.status_code == 400

        monkeypatch.setattr(config, "ALLOW_LOCAL_IMPORT", False)
        disabled = client.get("/api/datasets/browse-folders")
        assert disabled.status_code == 403


def test_settings_free_annotation_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(
        settings_store, "_settings", copy.deepcopy(settings_store.DEFAULTS)
    )
    monkeypatch.setattr(settings_store, "get_token", lambda: "")
    with TestClient(app) as client:
        before = client.get("/api/settings")
        assert before.status_code == 200
        body = before.json()
        assert "free_annotation" in body
        assert body["free_annotation"]["categories"]["strategy"] == "free"
        assert body["preprocessing"]["enabled"] is False

        res = client.put(
            "/api/settings",
            json={
                "free_annotation": {
                    "preprocessing": {"enabled": True, "tile_size": 768},
                    "preset": "fast",
                }
            },
        )
        assert res.status_code == 200
        updated = res.json()
        assert updated["free_annotation"]["preprocessing"]["enabled"] is True
        assert updated["free_annotation"]["preprocessing"]["tile_size"] == 768
        assert updated["free_annotation"]["pipeline"]["max_rounds"] == 1
        assert updated["free_annotation"]["preset"] == "fast"
        assert updated["preprocessing"]["enabled"] is False


def test_migrate_free_annotation_seeds_once_from_legacy():
    stored = {
        "categories": {"strategy": "strict"},
        "pipeline": {"max_rounds": 3},
        "preprocessing": {"enabled": True},
    }
    merged = settings_store._deep_merge(settings_store.DEFAULTS, stored)
    migrated = settings_store._migrate_free_annotation(stored, merged)
    assert migrated["free_annotation"]["categories"]["strategy"] == "strict"
    assert migrated["free_annotation"]["pipeline"]["max_rounds"] == 3
    assert migrated["free_annotation"]["preprocessing"]["enabled"] is True
    assert migrated["free_annotation"]["preset"] == "custom"

    stored["free_annotation"] = {"preset": "balanced"}
    again = settings_store._migrate_free_annotation(
        stored, settings_store._deep_merge(settings_store.DEFAULTS, stored)
    )
    assert again["free_annotation"]["preset"] == "balanced"
    assert again["free_annotation"]["categories"]["strategy"] == "free"
