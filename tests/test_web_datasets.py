"""Tests for dataset import, upload storage metadata and the batch queue."""

from __future__ import annotations

import io
import threading
import time
import zipfile
from pathlib import Path

import pytest
from api import config, security, settings_store
from api.main import app
from api.services import batch_service, dataset_import, upload_store
from fastapi.testclient import TestClient
from PIL import Image


def _png_bytes(color=(120, 180, 90)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (48, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(color=(200, 100, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), color=color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    data_dir = tmp_path / "web_data"
    import_tmp = data_dir / "import_tmp"
    roots = tmp_path / "roots"
    roots.mkdir()
    monkeypatch.setattr(config, "WEB_DATA_DIR", data_dir)
    monkeypatch.setattr(config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(config, "IMPORT_TMP_DIR", import_tmp)
    monkeypatch.setattr(config, "IMPORT_ROOTS", [roots])
    monkeypatch.setattr(config, "ALLOW_LOCAL_IMPORT", True)
    monkeypatch.setattr(config, "ALLOW_PRIVATE_IMPORT_URLS", False)
    config.ensure_dirs()
    monkeypatch.setattr(security, "token_required", lambda: False)
    monkeypatch.setattr(settings_store, "get_token", lambda: "")
    with batch_service._JOB_LOCK:
        batch_service._JOBS.clear()
        batch_service._QUEUE.clear()
        batch_service._ACTIVE_ID = None
    yield {"roots": roots, "uploads": upload_dir, "tmp": tmp_path}
    with batch_service._JOB_LOCK:
        batch_service._JOBS.clear()
        batch_service._QUEUE.clear()
        batch_service._ACTIVE_ID = None


def test_upload_preserves_original_name_and_metadata(isolated):
    with TestClient(app) as client:
        res = client.post(
            "/api/uploads",
            files=[("files", ("folder/cat.png", _png_bytes(), "image/png"))],
        )
        assert res.status_code == 200
        item = res.json()["items"][0]
        assert item["name"] == "folder/cat.png"
        listed = client.get("/api/uploads").json()["items"]
        assert listed[0]["name"] == "folder/cat.png"
        meta = (Path(isolated["uploads"]) / item["id"] / "meta.json").read_text()
        assert '"sha256"' in meta and "cat.png" in meta


def test_upload_tolerates_bad_file_beside_valid_one(isolated):
    with TestClient(app) as client:
        res = client.post(
            "/api/uploads",
            files=[
                ("files", ("bad.png", b"not an image", "image/png")),
                ("files", ("good.jpg", _jpeg_bytes(), "image/jpeg")),
            ],
        )
        assert res.status_code == 200
        assert len(res.json()["items"]) == 1
        assert res.json()["items"][0]["name"] == "good.jpg"


def test_import_local_folder_recursive_skips_bad_and_duplicates(isolated):
    root = isolated["roots"] / "dataset"
    (root / "sub").mkdir(parents=True)
    (root / "a.png").write_bytes(_png_bytes())
    (root / "sub" / "b.jpg").write_bytes(_jpeg_bytes())
    (root / "notes.txt").write_text("ignore")
    (root / "broken.png").write_bytes(b"not an image")
    (root / "sub" / ".hidden.png").write_bytes(_png_bytes((1, 2, 3)))

    with TestClient(app) as client:
        res = client.post("/api/datasets/import", json={"source": str(root)})
        assert res.status_code == 200
        data = res.json()
        assert data["imported"] == 2
        names = sorted(item["name"] for item in data["items"])
        assert names == ["a.png", "sub/b.jpg"]
        assert data["skipped_count"] == 1
        assert data["skipped"][0]["name"] == "broken.png"
        assert data["truncated"] is False

        # Importing the same folder again dedupes by content hash.
        again = client.post("/api/datasets/import", json={"source": str(root)})
        assert again.status_code == 200
        assert again.json()["imported"] == 0
        assert again.json()["skipped_count"] == 3


def test_import_local_path_rejects_outside_roots(isolated):
    outside = isolated["tmp"] / "outside.png"
    outside.write_bytes(_png_bytes())
    with TestClient(app) as client:
        res = client.post("/api/datasets/import", json={"source": str(outside)})
        assert res.status_code == 400
        assert "outside the allowed import roots" in res.json()["detail"]


def test_import_archive_prevents_traversal_and_imports_images(isolated):
    archive = isolated["roots"] / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("images/ok.png", _png_bytes())
        zf.writestr("../escape.png", _png_bytes((9, 9, 9)))
        zf.writestr("labels/ok.txt", "ignored")
        zf.writestr("images/bad.png", b"broken")

    with TestClient(app) as client:
        res = client.post("/api/datasets/import", json={"source": str(archive)})
        assert res.status_code == 200
        data = res.json()
        assert data["imported"] == 1
        assert data["items"][0]["name"] == "images/ok.png"
        reasons = {item["name"]: item["reason"] for item in data["skipped"]}
        assert "../escape.png" in reasons
        assert "images/bad.png" in reasons
        # Nothing escaped into the fixture root.
        assert not (isolated["tmp"] / "escape.png").exists()


def test_import_archive_upload_multipart(isolated):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("one.jpg", _jpeg_bytes())
    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/import-upload",
            files={"file": ("ds.zip", buf.getvalue(), "application/zip")},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["imported"] == 1
        assert data["items"][0]["name"] == "one.jpg"


def test_import_url_direct_image_manifest_and_private_guard(isolated, monkeypatch):
    sources = {
        "https://example.test/a.png": _png_bytes(),
        "https://example.test/b.jpg": _jpeg_bytes(),
        "https://example.test/manifest.json": (
            b'{"images": ["a.png", "https://example.test/b.jpg"]}'
        ),
    }

    def fake_download(url, dest, max_bytes):
        data = sources[url]
        dest.write_bytes(data)
        return url, "application/octet-stream"

    monkeypatch.setattr(dataset_import, "_validate_url", lambda url: url)
    monkeypatch.setattr(dataset_import, "_download_to_path", fake_download)

    with TestClient(app) as client:
        direct = client.post(
            "/api/datasets/import",
            json={"source": "https://example.test/a.png"},
        )
        assert direct.status_code == 200
        assert direct.json()["imported"] == 1
        assert direct.json()["items"][0]["name"] == "a.png"

        manifest = client.post(
            "/api/datasets/import",
            json={"source": "https://example.test/manifest.json"},
        )
        assert manifest.status_code == 200
        assert manifest.json()["imported"] == 1  # b.jpg; a.png is a duplicate
        assert manifest.json()["items"][0]["name"] == "b.jpg"

    # Restore the real validator to verify loopback is blocked by default.
    monkeypatch.undo()
    monkeypatch.setattr(config, "ALLOW_PRIVATE_IMPORT_URLS", False)
    with pytest.raises(ValueError, match="local/private"):
        dataset_import._validate_url("http://127.0.0.1:8000/a.png")
    monkeypatch.setattr(config, "ALLOW_PRIVATE_IMPORT_URLS", True)
    dataset_import._validate_url("http://127.0.0.1:8000/a.png")


def _wait_for(predicate, timeout=4.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def test_batch_queue_runs_jobs_sequentially_and_blocks_upload_delete(isolated, monkeypatch):
    import interface.batch.runner as runner_module

    first_entered = threading.Event()
    release_first = threading.Event()
    started_order = []

    def fake_runner(**kwargs):
        callback = kwargs["event_callback"]
        marker = kwargs["categories_str"]
        started_order.append(marker)
        if marker == "first":
            first_entered.set()
            assert release_first.wait(4.0)
        callback("started", {"batch_id": marker, "total": 1, "stems": [marker]})
        yield (None, None, None, marker, None, "log", None, None, None, None)
        callback(
            "terminal",
            {"status": "done", "message": f"{marker} done", "zip_path": None},
        )

    monkeypatch.setattr(runner_module, "run_batch_detection_gui", fake_runner)
    monkeypatch.setattr(settings_store, "endpoint_config", dict)
    item = upload_store.store_image_bytes(_png_bytes(), "q.png", {"type": "test"})

    try:
        with TestClient(app) as client:
            first = client.post(
                "/api/batch/runs",
                json={"images": [item["id"]], "categories": "first", "label": "one"},
            ).json()["run"]
            assert first["status"] == "running"
            assert first_entered.wait(2.0)

            # Upload used by a running job cannot be deleted.
            blocked = client.delete(f"/api/uploads/{item['id']}")
            assert blocked.status_code == 409

            second = client.post(
                "/api/batch/runs",
                json={"images": [item["id"]], "categories": "second", "label": "two"},
            ).json()["run"]
            assert second["status"] == "queued"
            assert second["planned"] == 1
            assert started_order == ["first"]

            release_first.set()
            _wait_for(
                lambda: batch_service.get_job(first["id"]).status == "done"
                and batch_service.get_job(second["id"]).status == "done"
            )
            assert started_order == ["first", "second"]
            listed = client.get("/api/batch/runs").json()["runs"]
            assert {first["id"], second["id"]} <= {run["id"] for run in listed}
    finally:
        release_first.set()


def test_cancel_queued_batch_never_starts(isolated, monkeypatch):
    import interface.batch.runner as runner_module

    first_entered = threading.Event()
    release_first = threading.Event()
    started_order = []

    def fake_runner(**kwargs):
        callback = kwargs["event_callback"]
        marker = kwargs["categories_str"]
        started_order.append(marker)
        if marker == "first":
            first_entered.set()
            assert release_first.wait(4.0)
        callback("started", {"batch_id": marker, "total": 1, "stems": [marker]})
        yield (None, None, None, marker, None, "", None, None, None, None)
        callback("terminal", {"status": "done", "message": "done"})

    monkeypatch.setattr(runner_module, "run_batch_detection_gui", fake_runner)
    monkeypatch.setattr(settings_store, "endpoint_config", dict)
    item = upload_store.store_image_bytes(_png_bytes(), "q.png", {"type": "test"})

    try:
        with TestClient(app) as client:
            first = client.post(
                "/api/batch/runs",
                json={"images": [item["id"]], "categories": "first"},
            ).json()["run"]
            assert first_entered.wait(2.0)
            second = client.post(
                "/api/batch/runs",
                json={"images": [item["id"]], "categories": "second"},
            ).json()["run"]
            assert second["status"] == "queued"
            cancelled = client.post(f"/api/batch/runs/{second['id']}/cancel")
            assert cancelled.status_code == 200
            assert cancelled.json()["ok"] is True
            assert "removed" in cancelled.json()["message"].lower()
            assert batch_service.get_job(second["id"]).status == "cancelled"

            release_first.set()
            _wait_for(lambda: batch_service.get_job(first["id"]).status == "done")
            time.sleep(0.15)
            assert started_order == ["first"]
    finally:
        release_first.set()
