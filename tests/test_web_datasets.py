"""Tests for dataset import, upload storage metadata and the batch queue."""

from __future__ import annotations

import base64
import copy
import io
import json
import stat
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import httpx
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


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    data_dir = tmp_path / "web_data"
    import_tmp = data_dir / "import_tmp"
    settings_file = data_dir / "web_settings.json"
    roots = tmp_path / "roots"
    roots.mkdir()
    monkeypatch.setattr(config, "WEB_DATA_DIR", data_dir)
    monkeypatch.setattr(config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(config, "IMPORT_TMP_DIR", import_tmp)
    monkeypatch.setattr(config, "SETTINGS_FILE", settings_file)
    monkeypatch.setattr(config, "IMPORT_ROOTS", [roots])
    monkeypatch.setattr(config, "ALLOW_LOCAL_IMPORT", True)
    monkeypatch.setattr(config, "ALLOW_PRIVATE_IMPORT_URLS", False)
    monkeypatch.setattr(config, "KAGGLE_USERNAME", "")
    monkeypatch.setattr(config, "KAGGLE_KEY", "")
    monkeypatch.setattr(config, "KAGGLE_API_TOKEN", "")
    monkeypatch.setattr(config, "HF_TOKEN", "")
    monkeypatch.setattr(config, "ROBOFLOW_API_KEY", "")
    monkeypatch.setattr(
        settings_store, "_settings", copy.deepcopy(settings_store.DEFAULTS)
    )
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
        assert listed[0]["source"]["type"] == "upload"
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
        assert all(item["source"]["type"] == "path" for item in data["items"])
        listed = client.get("/api/uploads").json()["items"]
        assert {item["source"]["type"] for item in listed} == {"path"}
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


def test_image_folder_validation_and_managed_dataset_lifecycle(isolated):
    root = isolated["roots"] / "images"
    (root / "nested").mkdir(parents=True)
    (root / "a.png").write_bytes(_png_bytes())
    (root / "nested" / "b.jpg").write_bytes(_jpeg_bytes())
    (root / "broken.png").write_bytes(b"not an image")

    with TestClient(app) as client:
        validated = client.post(
            "/api/datasets/folder/validate",
            json={"task": "free_annotation", "path": str(root)},
        )
        assert validated.status_code == 200
        source = validated.json()["source"]
        assert source["task"] == "free_annotation"
        assert source["eligible_images"] == 2
        assert source["skipped_invalid"] == 1
        assert source["name"] == "images"

        empty = isolated["roots"] / "empty"
        empty.mkdir()
        assert (
            client.post(
                "/api/datasets/folder/validate",
                json={"task": "free_annotation", "path": str(empty)},
            ).status_code
            == 400
        )
        outside = isolated["tmp"] / "outside-images"
        outside.mkdir()
        res = client.post(
            "/api/datasets/folder/validate",
            json={"task": "free_annotation", "path": str(outside)},
        )
        assert res.status_code == 400
        assert "outside" in res.json()["detail"].lower()

        imported = client.post(
            "/api/datasets/images/import",
            json={"source": str(root), "source_type": "path", "provider": "path"},
        )
        assert imported.status_code == 200, imported.text
        dataset = imported.json()["dataset"]
        assert dataset["kind"] == "images"
        assert dataset["eligible_images"] == 2
        assert dataset["source_type"] == "path"
        first_uploads = client.get("/api/uploads").json()["items"]
        assert len(first_uploads) == 2
        upload_id = first_uploads[0]["id"]

        # Re-importing the same folder reuses existing storage instead of
        # duplicating images, while still yielding a valid dataset.
        again = client.post(
            "/api/datasets/images/import",
            json={"source": str(root), "source_type": "path", "provider": "path"},
        )
        assert again.status_code == 200
        second = again.json()["dataset"]
        assert second["kind"] == "images"
        assert second["eligible_images"] == 2
        assert len(client.get("/api/uploads").json()["items"]) == 2

        listed = client.get("/api/datasets/images").json()["datasets"]
        assert {item["id"] for item in listed} == {dataset["id"], second["id"]}
        assert all(item["kind"] == "images" for item in listed)
        fetched = client.get(f"/api/datasets/images/{dataset['id']}")
        assert fetched.status_code == 200
        assert fetched.json()["dataset"]["kind"] == "images"
        revalidated = client.post(f"/api/datasets/images/{dataset['id']}/validate")
        assert revalidated.status_code == 200
        assert revalidated.json()["dataset"]["eligible_images"] == 2

        archive = _zip_bytes({"z.jpg": _png_bytes((12, 34, 56))})
        uploaded = client.post(
            "/api/datasets/images/upload",
            files={"file": ("pics.zip", archive, "application/zip")},
        )
        assert uploaded.status_code == 200, uploaded.text
        assert uploaded.json()["dataset"]["kind"] == "images"
        assert uploaded.json()["dataset"]["eligible_images"] == 1

        # Storage used by a saved image dataset cannot be deleted underneath it.
        blocked = client.delete(f"/api/uploads/{upload_id}")
        assert blocked.status_code == 409
        deleted = client.delete(f"/api/datasets/images/{dataset['id']}")
        assert deleted.status_code == 200
        assert deleted.json()["ok"] is True
        remaining_ids = {
            item["id"] for item in client.get("/api/datasets/images").json()["datasets"]
        }
        assert dataset["id"] not in remaining_ids
        assert second["id"] in remaining_ids


def test_folder_and_managed_dataset_start_free_annotation_runs(
    isolated, monkeypatch
):
    import interface.batch.runner as runner_module

    seen_paths = []

    def fake_runner(**kwargs):
        callback = kwargs["event_callback"]
        seen_paths.append(list(kwargs["image_files"]))
        callback(
            "started",
            {
                "batch_id": "b",
                "total": len(kwargs["image_files"]),
                "stems": [Path(p).stem for p in kwargs["image_files"]],
            },
        )
        yield (None, None, None, "b", None, "log", None, None, None, None)
        callback("terminal", {"status": "done", "message": "done"})

    monkeypatch.setattr(runner_module, "run_batch_detection_gui", fake_runner)
    monkeypatch.setattr(settings_store, "endpoint_config", dict)

    root = isolated["roots"] / "run-images"
    root.mkdir()
    (root / "a.png").write_bytes(_png_bytes())
    (root / "b.jpg").write_bytes(_jpeg_bytes())

    with TestClient(app) as client:
        started_folder = client.post(
            "/api/batch/runs",
            json={"folder_path": str(root), "categories": "crack"},
        )
        assert started_folder.status_code == 200, started_folder.text
        run = started_folder.json()["run"]
        assert run["planned"] == 2
        _wait_for(lambda: batch_service.get_job(run["id"]).status == "done")
        assert len(seen_paths[0]) == 2
        assert {Path(p).name for p in seen_paths[0]} == {"a.png", "b.jpg"}

        imported = client.post(
            "/api/datasets/images/import",
            json={"source": str(root), "source_type": "path", "provider": "path"},
        ).json()["dataset"]
        started_dataset = client.post(
            "/api/batch/runs",
            json={"dataset_id": imported["id"], "categories": "crack"},
        )
        assert started_dataset.status_code == 200, started_dataset.text
        run2 = started_dataset.json()["run"]
        assert run2["planned"] == 2
        _wait_for(lambda: batch_service.get_job(run2["id"]).status == "done")
        assert len(seen_paths[1]) == 2

        mixed = client.post(
            "/api/batch/runs",
            json={
                "images": ["anything"],
                "folder_path": str(root),
                "categories": "crack",
            },
        )
        assert mixed.status_code == 400
        invalid = client.post(
            "/api/batch/runs",
            json={"folder_path": str(root / "missing"), "categories": "crack"},
        )
        assert invalid.status_code == 400


def test_reclass_folder_validation_and_transient_folder_run(
    isolated, monkeypatch
):
    import auto_annotation.single_image as single_image
    from api.services import reclass_service

    runs_dir = isolated["tmp"] / "runs"
    runs_dir.mkdir()
    monkeypatch.setattr(config, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(
        reclass_service,
        "_build_client",
        lambda endpoint, workers: (object(), "fake-model", 1),
    )
    monkeypatch.setattr(
        single_image,
        "detect_defect",
        lambda *args, **kwargs: {"class": "crack", "confidence": 4},
    )

    dataset = isolated["roots"] / "folder-dataset"
    images, labels, yaml_path, original_yaml = _make_yolo_flat_dataset(dataset)
    original_labels = (labels / "a.txt").read_text(encoding="utf-8")

    with TestClient(app) as client:
        validated = client.post(
            "/api/datasets/folder/validate",
            json={"task": "reclassification", "path": str(dataset)},
        )
        assert validated.status_code == 200, validated.text
        source = validated.json()["source"]
        assert source["task"] == "reclassification"
        assert source["eligible_images"] == 2
        assert source["total_boxes"] == 2
        assert source["splits"][0]["name"] == "default"
        assert source["yaml_path"].endswith("data.yaml")

        invalid = isolated["roots"] / "not-yolo"
        invalid.mkdir()
        (invalid / "a.png").write_bytes(_png_bytes())
        rejected = client.post(
            "/api/datasets/folder/validate",
            json={"task": "reclassification", "path": str(invalid)},
        )
        assert rejected.status_code == 400
        assert "data.yaml" in rejected.json()["detail"]

        started = client.post(
            "/api/batch/runs/reclass",
            json={
                "folder_path": str(dataset),
                "split": "all",
                "class_mode": "hybrid",
                "definitions": "- crack: surface crack",
                "conf_threshold": 2,
                "max_workers": 1,
            },
        )
        assert started.status_code == 200, started.text
        run = started.json()["run"]
        assert run["task"] == "reclassification"
        assert run["label"] == ""
        job = _wait_for_done(run["id"])
        assert job.status == "done", f"{job.message}\n{job.logs}"
        assert job.files == ["a.txt", "b.txt"]
        assert job.zip_path and Path(job.zip_path).is_file()
        summary = client.get(f"/api/batch/runs/{run['id']}").json()
        assert summary["files"] == ["a.txt", "b.txt"]
        assert summary["files_count"] == 2
        # Source files remain untouched.
        assert (labels / "a.txt").read_text(encoding="utf-8") == original_labels
        assert yaml_path.read_text(encoding="utf-8") == original_yaml

        bad_split = client.post(
            "/api/batch/runs/reclass",
            json={"folder_path": str(dataset), "split": "missing"},
        )
        assert bad_split.status_code == 400
        both = client.post(
            "/api/batch/runs/reclass",
            json={"dataset_id": "x", "folder_path": str(dataset)},
        )
        assert both.status_code == 400
        neither = client.post("/api/batch/runs/reclass", json={})
        assert neither.status_code == 400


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


def test_batch_queue_runs_jobs_sequentially_and_blocks_upload_delete(
    isolated, monkeypatch
):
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
                lambda: (
                    batch_service.get_job(first["id"]).status == "done"
                    and batch_service.get_job(second["id"]).status == "done"
                )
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


# ── Dataset provider tests ────────────────────────────────────────────────
def test_provider_detection_and_source_parsers():
    from api.services import dataset_providers as providers

    assert providers.detect_provider("https://www.kaggle.com/datasets/a/b") == "kaggle"
    assert providers.detect_provider("kaggle:a/b") == "kaggle"
    assert (
        providers.detect_provider("https://huggingface.co/datasets/org/repo")
        == "huggingface"
    )
    assert providers.detect_provider("hf://datasets/org/repo") == "huggingface"
    assert (
        providers.detect_provider("https://universe.roboflow.com/ws/proj") == "roboflow"
    )
    assert providers.detect_provider("roboflow://ws/proj/1") == "roboflow"
    assert providers.detect_provider("https://example.test/a.zip") == "url"
    assert providers.detect_provider("/data/images") == "path"

    assert providers.parse_kaggle_source(
        "https://www.kaggle.com/datasets/acme/cats?datasetVersionNumber=3"
    ) == ("acme", "cats", "3")
    assert providers.parse_kaggle_source("acme/cats", version="4") == (
        "acme",
        "cats",
        "4",
    )
    with pytest.raises(ValueError, match="Kaggle import expects"):
        providers.parse_kaggle_source("https://evil.test/datasets/a/b")
    with pytest.raises(ValueError, match="Use a Kaggle dataset"):
        providers.parse_kaggle_source("a/b/c/d")
    with pytest.raises(ValueError, match="Invalid Kaggle"):
        providers.parse_kaggle_source("bad owner/cats")
    with pytest.raises(ValueError, match="Kaggle dataset version"):
        providers.parse_kaggle_source("a/b", version="latest")

    assert providers.parse_hf_source(
        "https://huggingface.co/datasets/org/repo/tree/main/images"
    ) == ("org/repo", "main", "images", False)
    assert providers.parse_hf_source(
        "https://huggingface.co/datasets/org/repo/blob/dev/a/b.png"
    ) == ("org/repo", "dev", "a/b.png", True)
    assert providers.parse_hf_source("hf://datasets/org/repo/sub/path") == (
        "org/repo",
        "main",
        "sub/path",
        False,
    )
    assert providers.parse_hf_source(
        "org/repo", revision="rev", subpath="sub/data.parquet"
    ) == ("org/repo", "rev", "sub/data.parquet", True)
    with pytest.raises(ValueError, match="Hugging Face import expects"):
        providers.parse_hf_source("https://www.kaggle.com/datasets/a/b")
    with pytest.raises(ValueError, match="Invalid Hugging Face subfolder"):
        providers.parse_hf_source("org/repo", subpath="../escape")

    assert providers.parse_roboflow_source(
        "https://universe.roboflow.com/ws/proj/dataset/7"
    ) == ("ws", "proj", "7", "coco")
    assert providers.parse_roboflow_source("ws/proj/5/yolov8") == (
        "ws",
        "proj",
        "5",
        "yolov8",
    )
    assert providers.parse_roboflow_source("roboflow://ws/proj/5/voc") == (
        "ws",
        "proj",
        "5",
        "voc",
    )
    assert providers.parse_roboflow_source(
        "https://universe.roboflow.com/ws/proj?version=2&format=voc"
    ) == ("ws", "proj", "2", "voc")
    with pytest.raises(ValueError, match="Roboflow dataset version"):
        providers.parse_roboflow_source("ws/proj/not-a-number")
    with pytest.raises(ValueError, match="Invalid Roboflow export format"):
        providers.parse_roboflow_source("ws/proj/1/bad format")


def test_kaggle_import_auth_version_save_and_token_redaction(isolated, monkeypatch):
    archive = _zip_bytes({"images/cat.png": _png_bytes(), "docs/readme.txt": b"ignore"})
    calls: list[dict] = []

    def fake_download(url, dest, max_bytes, *, headers=None, header_hosts=None):
        calls.append(
            {
                "url": url,
                "max_bytes": max_bytes,
                "headers": headers,
                "header_hosts": header_hosts,
            }
        )
        dest.write_bytes(archive)
        return url, "application/zip"

    monkeypatch.setattr(dataset_import, "_download_to_path", fake_download)

    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/import",
            json={
                "source": "https://www.kaggle.com/datasets/acme/cats",
                "provider": "kaggle",
                "version": "4",
                "username": "alice",
                "token": "sekret-key",
                "save_credentials": True,
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["provider"] == "kaggle"
        assert data["imported"] == 1
        assert "sekret-key" not in res.text
        assert calls[0]["url"] == (
            "https://www.kaggle.com/api/v1/datasets/download/acme/cats"
            "?datasetVersionNumber=4"
        )
        assert calls[0]["max_bytes"] == config.MAX_IMPORT_BYTES
        expected_auth = "Basic " + base64.b64encode(b"alice:sekret-key").decode()
        assert calls[0]["headers"] == {"Authorization": expected_auth}
        assert "www.kaggle.com" in calls[0]["header_hosts"]

        meta_path = Path(isolated["uploads"]) / data["items"][0]["id"] / "meta.json"
        upload_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert upload_meta["source"]["type"] == "kaggle"
        assert upload_meta["source"]["version"] == "4"

        settings_res = client.get("/api/settings")
        assert settings_res.status_code == 200
        assert "sekret-key" not in settings_res.text
        assert settings_res.json()["datasets"]["kaggle_key"] != "sekret-key"
        assert (
            settings_store.get_raw_settings()["datasets"]["kaggle_key"] == "sekret-key"
        )

        meta_res = client.get("/api/meta")
        assert meta_res.status_code == 200
        assert "sekret-key" not in meta_res.text
        assert meta_res.json()["dataset_providers"]["kaggle"]["configured"] is True

        # KGAT bearer tokens work without a username and override saved creds.
        second_archive = _zip_bytes({"other.png": _png_bytes((10, 20, 30))})
        second_calls: list[dict] = []

        def fake_download2(url, dest, max_bytes, *, headers=None, header_hosts=None):
            second_calls.append(
                {"url": url, "headers": headers, "header_hosts": header_hosts}
            )
            dest.write_bytes(second_archive)
            return url, "application/zip"

        monkeypatch.setattr(dataset_import, "_download_to_path", fake_download2)
        res2 = client.post(
            "/api/datasets/import",
            json={
                "source": "acme/cats",
                "provider": "kaggle",
                "token": "KGAT_newtoken",
            },
        )
        assert res2.status_code == 200, res2.text
        assert res2.json()["imported"] == 1
        assert second_calls[0]["url"] == (
            "https://www.kaggle.com/api/v1/datasets/download/acme/cats"
        )
        assert second_calls[0]["headers"] == {"Authorization": "Bearer KGAT_newtoken"}


def test_kaggle_env_fallback_and_auto_detection(isolated, monkeypatch):
    monkeypatch.setattr(config, "KAGGLE_USERNAME", "envuser")
    monkeypatch.setattr(config, "KAGGLE_KEY", "envkey")
    archive = _zip_bytes({"cat.jpg": _jpeg_bytes()})
    calls: list[dict] = []

    def fake_download(url, dest, max_bytes, *, headers=None, header_hosts=None):
        calls.append({"url": url, "headers": headers, "header_hosts": header_hosts})
        dest.write_bytes(archive)
        return url, "application/zip"

    monkeypatch.setattr(dataset_import, "_download_to_path", fake_download)
    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/import",
            json={"source": "https://www.kaggle.com/datasets/env/ds"},
        )
        assert res.status_code == 200, res.text
        assert res.json()["provider"] == "kaggle"
        assert calls[0]["url"] == (
            "https://www.kaggle.com/api/v1/datasets/download/env/ds"
        )
        expected = "Basic " + base64.b64encode(b"envuser:envkey").decode()
        assert calls[0]["headers"] == {"Authorization": expected}
        assert "www.kaggle.com" in calls[0]["header_hosts"]


def test_huggingface_import_paginates_resolve_auth_and_parquet(isolated, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from api.services import dataset_providers as providers

    img_a = _png_bytes((4, 5, 6))
    img_b = _png_bytes((7, 8, 9))
    img_c = _png_bytes((10, 11, 12))
    img_zip = _png_bytes((30, 40, 50))

    table = pa.table(
        {
            "image": [
                {"bytes": img_b, "path": "train/a.png"},
                {"bytes": img_c, "path": "train/b.png"},
            ],
            "label": ["a", "b"],
        }
    )
    parquet_buf = io.BytesIO()
    pq.write_table(table, parquet_buf)
    parquet_bytes = parquet_buf.getvalue()
    archive_bytes = _zip_bytes({"nested/c.png": img_zip})

    legacy_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        legacy_requests.append(request)
        assert request.headers.get("authorization") == "Bearer hf_secret"
        if request.url.path == "/api/datasets/org/repo/tree/main/images":
            if request.url.params.get("cursor") == "next":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "type": "file",
                            "path": "images/data.parquet",
                            "size": len(parquet_bytes),
                        },
                        {
                            "type": "file",
                            "path": "archives/crops.zip",
                            "size": len(archive_bytes),
                        },
                    ],
                    request=request,
                )
            return httpx.Response(
                200,
                json=[
                    {"type": "file", "path": "images/a.png", "size": len(img_a)},
                    {"type": "file", "path": "images/readme.txt", "size": 10},
                    {"type": "file", "path": ".cache/x.png", "size": 100},
                    {"type": "directory", "path": "images/sub"},
                ],
                headers={
                    "Link": (
                        "<https://huggingface.co/api/datasets/org/repo/tree/"
                        'main/images?cursor=next>; rel="next"'
                    )
                },
                request=request,
            )
        return httpx.Response(404, request=request)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        providers,
        "_http_client",
        lambda **kwargs: httpx.Client(transport=transport, follow_redirects=False),
    )

    resolve_base = "https://huggingface.co/datasets/org/repo/resolve/main/"
    blobs = {
        resolve_base + "images/a.png": img_a,
        resolve_base + "images/data.parquet": parquet_bytes,
        resolve_base + "archives/crops.zip": archive_bytes,
    }
    download_urls: list[str] = []

    def fake_download(url, dest, max_bytes, *, headers=None, header_hosts=None):
        download_urls.append(url)
        assert headers == {"Authorization": "Bearer hf_secret"}
        assert "huggingface.co" in header_hosts
        dest.write_bytes(blobs[url])
        return url, "application/octet-stream"

    monkeypatch.setattr(dataset_import, "_download_to_path", fake_download)

    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/import",
            json={
                "source": "https://huggingface.co/datasets/org/repo/tree/main/images",
                "provider": "huggingface",
                "token": "hf_secret",
                "save_credentials": True,
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["provider"] == "huggingface"
        assert data["imported"] == 4
        assert sorted(item["name"] for item in data["items"]) == [
            "images/a.png",
            "nested/c.png",
            "train/a.png",
            "train/b.png",
        ]
        assert "hf_secret" not in res.text
        assert settings_store.get_raw_settings()["datasets"]["hf_token"] == "hf_secret"
        settings_res = client.get("/api/settings")
        assert "hf_secret" not in settings_res.text

    tree_requests = [
        req
        for req in legacy_requests
        if req.url.path == "/api/datasets/org/repo/tree/main/images"
    ]
    assert len(tree_requests) == 2
    assert tree_requests[0].url.params.get("recursive") == "true"
    assert tree_requests[1].url.params.get("cursor") == "next"
    assert set(download_urls) == set(blobs)


def test_roboflow_export_resolves_version_polls_and_redacts_errors(
    isolated, monkeypatch
):
    from api.services import dataset_providers as providers

    monkeypatch.setattr(providers, "_sleep", lambda _: None)
    archive = _zip_bytes({"train/robo.jpg": _jpeg_bytes()})
    log: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(
            {
                "method": request.method,
                "url": str(request.url),
                "path": request.url.path,
                "auth": request.headers.get("authorization"),
                "accept": request.headers.get("accept"),
            }
        )
        assert request.headers.get("authorization") == "Bearer rf_secret"
        if request.url.path == "/universe/search":
            assert request.url.params.get("q") == "ws/proj"
            return httpx.Response(
                200,
                json={"results": [{"latestVersion": 6}]},
                request=request,
            )
        if request.url.path == "/ws/proj/6/coco":
            export_calls = [item for item in log if item["path"] == "/ws/proj/6/coco"]
            if len(export_calls) == 1:
                return httpx.Response(202, json={}, request=request)
            return httpx.Response(
                200,
                json={"export": {"link": "https://downloads.example.test/export.zip"}},
                request=request,
            )
        return httpx.Response(404, request=request)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        providers,
        "_http_client",
        lambda **kwargs: httpx.Client(transport=transport, follow_redirects=False),
    )
    downloads: list[str] = []

    def fake_download(url, dest, max_bytes, **kwargs):
        downloads.append(url)
        dest.write_bytes(archive)
        return url, "application/zip"

    monkeypatch.setattr(dataset_import, "_download_to_path", fake_download)

    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/import",
            json={
                "source": "https://universe.roboflow.com/ws/proj",
                "provider": "roboflow",
                "token": "rf_secret",
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["provider"] == "roboflow"
        assert data["imported"] == 1
        assert data["items"][0]["name"] == "train/robo.jpg"
        assert "rf_secret" not in res.text
        export_calls = [item for item in log if item["path"] == "/ws/proj/6/coco"]
        assert len(export_calls) == 2
        assert all(item["accept"] == "application/json" for item in export_calls)
        assert downloads == ["https://downloads.example.test/export.zip"]

        # A provider error that echoes the key must be redacted before returning.
        def error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={"error": "invalid key rf_secret"},
                request=request,
            )

        monkeypatch.setattr(
            providers,
            "_http_client",
            lambda **kwargs: httpx.Client(
                transport=httpx.MockTransport(error_handler), follow_redirects=False
            ),
        )
        bad = client.post(
            "/api/datasets/import",
            json={
                "source": "ws/proj/6/coco",
                "provider": "roboflow",
                "token": "rf_secret",
            },
        )
        assert bad.status_code == 400
        assert "rf_secret" not in bad.text
        assert "Roboflow authentication failed" in bad.json()["detail"]


def test_provider_requires_credentials_and_validates_provider_url(isolated):
    with TestClient(app) as client:
        kaggle = client.post(
            "/api/datasets/import",
            json={"source": "acme/cats", "provider": "kaggle"},
        )
        assert kaggle.status_code == 400
        assert "Kaggle credentials are required" in kaggle.json()["detail"]

        roboflow = client.post(
            "/api/datasets/import",
            json={"source": "ws/proj/1", "provider": "roboflow"},
        )
        assert roboflow.status_code == 400
        assert "Roboflow API key is required" in roboflow.json()["detail"]

        mismatched = client.post(
            "/api/datasets/import",
            json={
                "source": "https://www.kaggle.com/datasets/a/b",
                "provider": "huggingface",
                "token": "hf_token",
            },
        )
        assert mismatched.status_code == 400
        assert "Hugging Face import expects" in mismatched.json()["detail"]


def test_download_to_path_does_not_forward_auth_across_unrelated_hosts(
    tmp_path, monkeypatch
):
    calls: list[tuple[str, dict | None]] = []

    class FakeResponse:
        def __init__(self, status, headers, body=b""):
            self.status_code = status
            self.headers = headers
            self._body = body

        def iter_bytes(self, chunk_size):
            if self._body:
                yield self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, headers=None):
            calls.append((url, headers))
            if len(calls) == 1:
                return FakeResponse(
                    302, {"location": "https://www.kaggle.com/follow-up"}
                )
            if len(calls) == 2:
                return FakeResponse(302, {"location": "https://evil.test/file.png"})
            return FakeResponse(
                200,
                {"content-type": "image/png", "content-length": "4"},
                b"data",
            )

    monkeypatch.setattr(dataset_import, "_validate_url", lambda url: url)
    monkeypatch.setattr(dataset_import.httpx, "Client", FakeClient)
    dest = tmp_path / "download.bin"
    final_url, ctype = dataset_import._download_to_path(
        "https://www.kaggle.com/download",
        dest,
        1024,
        headers={"Authorization": "Bearer secret"},
        header_hosts={"kaggle.com", "www.kaggle.com"},
    )
    assert final_url == "https://evil.test/file.png"
    assert ctype == "image/png"
    assert dest.read_bytes() == b"data"
    assert calls[0] == (
        "https://www.kaggle.com/download",
        {"Authorization": "Bearer secret"},
    )
    # Still sent to the provider's own redirect host.
    assert calls[1] == (
        "https://www.kaggle.com/follow-up",
        {"Authorization": "Bearer secret"},
    )
    # Never sent to an unrelated redirect host.
    assert calls[2] == ("https://evil.test/file.png", None)



def _make_yolo_flat_dataset(root: Path, *, yaml_names_list=None):
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(120, 180, 90)).save(images / "a.png")
    Image.new("RGB", (64, 64), color=(90, 120, 180)).save(images / "b.png")
    (labels / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (labels / "b.txt").write_text("0 0.25 0.25 0.5 0.5\n", encoding="utf-8")
    (labels / "empty.txt").write_text("", encoding="utf-8")
    names = yaml_names_list or ["old"]
    yaml_lines = ["path: .", "train: images", "val: images", "names:"]
    yaml_lines += [f"  - {name}" for name in names]
    yaml_path = root / "data.yaml"
    yaml_text = "\n".join(yaml_lines) + "\n"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return images, labels, yaml_path, yaml_text


def _make_yolo_split_dataset(root: Path):
    for split, name, color in (
        ("train", "a.png", (120, 180, 90)),
        ("valid", "b.png", (90, 120, 180)),
    ):
        images = root / split / "images"
        labels = root / split / "labels"
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color=color).save(images / name)
        (labels / f"{Path(name).stem}.txt").write_text(
            "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
        )
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        "path: .\ntrain: train/images\nval: valid/images\nnames:\n  - old\n",
        encoding="utf-8",
    )
    return yaml_path


def _wait_for_done(run_id: str):
    _wait_for(
        lambda: batch_service.get_job(run_id).status
        in ("done", "error", "cancelled")
    )
    return batch_service.get_job(run_id)


def _yaml_archive_bytes(wrapper: str = "dataset", *, include_labels: bool = True) -> bytes:
    files: dict[str, bytes] = {
        f"{wrapper}/data.yaml": b"path: .\ntrain: images\nnames:\n  - old\n",
        f"{wrapper}/images/a.png": _png_bytes(),
    }
    if include_labels:
        files[f"{wrapper}/labels/a.txt"] = b"0 0.5 0.5 0.5 0.5\n"
    return _zip_bytes(files)


def test_reclass_import_run_produces_zip_without_mutating_source(
    isolated, monkeypatch
):
    import auto_annotation.single_image as single_image
    import yaml
    from api.services import reclass_service

    runs_dir = isolated["tmp"] / "runs"
    runs_dir.mkdir()
    monkeypatch.setattr(config, "RUNS_DIR", runs_dir)

    dataset = isolated["roots"] / "dataset"
    images, labels, yaml_path, original_yaml = _make_yolo_flat_dataset(dataset)
    original_labels = {
        name: (labels / name).read_text(encoding="utf-8")
        for name in ("a.txt", "b.txt")
    }
    original_images = {
        "a.png": (images / "a.png").read_bytes(),
        "b.png": (images / "b.png").read_bytes(),
    }

    monkeypatch.setattr(
        reclass_service,
        "_build_client",
        lambda endpoint, workers: (object(), "fake-model", 1),
    )
    monkeypatch.setattr(
        single_image,
        "detect_defect",
        lambda *args, **kwargs: {"class": "crack", "confidence": 4},
    )

    with TestClient(app) as client:
        imported = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(dataset), "provider": "path"},
        )
        assert imported.status_code == 200, imported.text
        ds = imported.json()["dataset"]
        assert ds["eligible_images"] == 2
        assert ds["total_boxes"] == 2
        assert ds["classes"] == ["old"]
        assert ds["splits"][0]["name"] == "default"
        dataset_id = ds["id"]

        listed = client.get("/api/datasets/yolo").json()["datasets"]
        assert any(item["id"] == dataset_id for item in listed)

        # Outside configured roots are rejected.
        outside = isolated["tmp"] / "outside"
        outside.mkdir()
        rejected = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(outside), "provider": "path"},
        )
        assert rejected.status_code == 400
        assert "outside" in rejected.json()["detail"].lower()

        started = client.post(
            "/api/batch/runs/reclass",
            json={
                "dataset_id": dataset_id,
                "split": "all",
                "class_mode": "hybrid",
                "definitions": "- crack: surface crack",
                "conf_threshold": 2,
                "max_workers": 1,
            },
        )
        assert started.status_code == 200
        run = started.json()["run"]
        assert run["task"] == "reclassification"
        run_id = run["id"]

        job = _wait_for_done(run_id)
        assert job.status == "done", f"{job.message}\n{job.logs}"

        summary = client.get(f"/api/batch/runs/{run_id}").json()
        assert summary["task"] == "reclassification"
        assert summary["files"] == ["a.txt", "b.txt"]
        assert summary["files_count"] == 2
        assert summary["class_map"] == {"old": 0, "crack": 1}
        assert summary["stats"]["boxes_classified"] == 2
        assert summary["stats"]["classes_discovered"] == ["crack"]
        assert summary["zip_available"] is True
        assert summary["zip_filename"] == f"labels_{run_id}.zip"

        download = client.get(f"/api/batch/runs/{run_id}/download")
        assert download.status_code == 200
        assert f"labels_{run_id}.zip" in download.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(download.content)) as zf:
            names = set(zf.namelist())
            assert "labels/a.txt" in names
            assert "labels/b.txt" in names
            assert "data.yaml" in names
            assert ".checkpoint.json" not in names
            assert zf.read("labels/a.txt").decode().startswith("1 ")
            updated_yaml = yaml.safe_load(zf.read("data.yaml"))
            assert updated_yaml["names"] == ["old", "crack"]

        # Source files are never modified in place.
        for name, expected in original_labels.items():
            assert (labels / name).read_text(encoding="utf-8") == expected
        assert yaml_path.read_text(encoding="utf-8") == original_yaml
        for name, expected in original_images.items():
            assert (images / name).read_bytes() == expected

        # Disk hydration keeps task metadata and does not treat output/ as an image stem.
        _wait_for(lambda: batch_service._ACTIVE_ID is None)
        with batch_service._JOB_LOCK:
            batch_service._JOBS.clear()
        listed = client.get("/api/batch/runs").json()["runs"]
        disk = next(item for item in listed if item["id"] == run_id)
        assert disk["task"] == "reclassification"
        assert disk["files_count"] == 2
        assert disk["zip_available"] is True
        full = client.get(f"/api/batch/runs/{run_id}").json()
        assert full["task"] == "reclassification"
        assert full["stems"] == []
        assert full["files"] == ["a.txt", "b.txt"]
        assert client.get(f"/api/batch/runs/{run_id}/download").status_code == 200


def test_reclass_split_dataset_preserves_split_folders(isolated, monkeypatch):
    import auto_annotation.single_image as single_image
    from api.services import reclass_service

    runs_dir = isolated["tmp"] / "runs"
    runs_dir.mkdir()
    monkeypatch.setattr(config, "RUNS_DIR", runs_dir)
    dataset = isolated["roots"] / "split_dataset"
    dataset.mkdir()
    _make_yolo_split_dataset(dataset)
    monkeypatch.setattr(
        reclass_service,
        "_build_client",
        lambda endpoint, workers: (object(), "fake-model", 1),
    )
    monkeypatch.setattr(
        single_image,
        "detect_defect",
        lambda *args, **kwargs: {"class": "old", "confidence": 4},
    )

    with TestClient(app) as client:
        ds = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(dataset), "provider": "path"},
        ).json()["dataset"]
        assert {s["name"] for s in ds["splits"]} == {"train", "valid"}
        assert ds["eligible_images"] == 2

        started = client.post(
            "/api/batch/runs/reclass",
            json={"dataset_id": ds["id"], "split": "all", "class_mode": "hybrid"},
        )
        assert started.status_code == 200
        run_id = started.json()["run"]["id"]
        assert _wait_for_done(run_id).status == "done"
        full = client.get(f"/api/batch/runs/{run_id}").json()
        assert full["files"] == ["train/a.txt", "valid/b.txt"]
        download = client.get(f"/api/batch/runs/{run_id}/download")
        with zipfile.ZipFile(io.BytesIO(download.content)) as zf:
            names = set(zf.namelist())
            assert "labels/train/a.txt" in names
            assert "labels/valid/b.txt" in names

        # Split selection restricts the run to one split and rejects unknown ones.
        bad = client.post(
            "/api/batch/runs/reclass",
            json={"dataset_id": ds["id"], "split": "nope"},
        )
        assert bad.status_code == 400
        train_only = client.post(
            "/api/batch/runs/reclass",
            json={"dataset_id": ds["id"], "split": "train"},
        )
        assert train_only.status_code == 200
        train_id = train_only.json()["run"]["id"]
        assert _wait_for_done(train_id).status == "done"
        assert client.get(f"/api/batch/runs/{train_id}").json()["files"] == [
            "train/a.txt"
        ]


def test_yolo_dataset_archive_upload_url_and_invalid_rejection(isolated, monkeypatch):
    from api.services import yolo_dataset

    with TestClient(app) as client:
        # Valid uploaded archive with a wrapping folder.
        upload = client.post(
            "/api/datasets/yolo/upload",
            files={"file": ("yolo.zip", _yaml_archive_bytes(), "application/zip")},
        )
        assert upload.status_code == 200, upload.text
        ds = upload.json()["dataset"]
        assert ds["source_type"] == "archive"
        assert ds["name"] == "yolo"
        assert ds["eligible_images"] == 1
        staged = isolated["tmp"] / "web_data" / "yolo_datasets" / ds["id"] / "files"
        assert (staged / "data.yaml").is_file()

        # Archive missing labels is rejected and not registered.
        bad_upload = client.post(
            "/api/datasets/yolo/upload",
            files={
                "file": (
                    "bad.zip",
                    _yaml_archive_bytes(include_labels=False),
                    "application/zip",
                )
            },
        )
        assert bad_upload.status_code == 400
        assert "label" in bad_upload.json()["detail"].lower()
        assert len(client.get("/api/datasets/yolo").json()["datasets"]) == 1

        # Zip-slip path is rejected and leaves no extra dataset.
        slip_buf = io.BytesIO()
        with zipfile.ZipFile(slip_buf, "w") as zf:
            zf.writestr("../evil.txt", b"x")
        slip = client.post(
            "/api/datasets/yolo/upload",
            files={"file": ("slip.zip", slip_buf.getvalue(), "application/zip")},
        )
        assert slip.status_code == 400
        assert "unsafe path" in slip.json()["detail"].lower()
        assert len(client.get("/api/datasets/yolo").json()["datasets"]) == 1

        # URL archive import uses the shared download path and stages the dataset.
        archive = _yaml_archive_bytes()

        def fake_download(url, dest, max_bytes, **kwargs):
            assert max_bytes == config.MAX_YOLO_DATASET_BYTES
            dest.write_bytes(archive)
            return url, "application/zip"

        monkeypatch.setattr(
            yolo_dataset.dataset_import, "_validate_url", lambda url: url
        )
        monkeypatch.setattr(
            yolo_dataset.dataset_import, "_download_to_path", fake_download
        )
        url_res = client.post(
            "/api/datasets/yolo/import",
            json={
                "source": "https://example.test/files/defects.zip",
                "provider": "url",
            },
        )
        assert url_res.status_code == 200, url_res.text
        url_ds = url_res.json()["dataset"]
        assert url_ds["source_type"] == "url"
        assert url_ds["source"] == "https://example.test/files/defects.zip"
        assert url_ds["eligible_images"] == 1

        # Staged datasets can be removed.
        deleted = client.delete(f"/api/datasets/yolo/{ds['id']}")
        assert deleted.status_code == 200
        assert all(
            item["id"] != ds["id"]
            for item in client.get("/api/datasets/yolo").json()["datasets"]
        )


def test_yolo_dataset_rejects_invalid_structures(isolated):
    with TestClient(app) as client:
        missing_yaml = isolated["roots"] / "no_yaml"
        (missing_yaml / "images").mkdir(parents=True)
        (missing_yaml / "labels").mkdir(parents=True)
        res = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(missing_yaml), "provider": "path"},
        )
        assert res.status_code == 400
        assert "data.yaml" in res.json()["detail"]

        missing_labels = isolated["roots"] / "no_labels"
        (missing_labels / "images").mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(missing_labels / "images" / "a.png")
        (missing_labels / "data.yaml").write_text(
            "names:\n  - old\n", encoding="utf-8"
        )
        res = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(missing_labels), "provider": "path"},
        )
        assert res.status_code == 400
        assert "structure" in res.json()["detail"].lower()

        empty_labels = isolated["roots"] / "empty_labels"
        (empty_labels / "images").mkdir(parents=True)
        (empty_labels / "labels").mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(empty_labels / "images" / "a.png")
        (empty_labels / "labels" / "a.txt").write_text("", encoding="utf-8")
        (empty_labels / "data.yaml").write_text(
            "names:\n  - old\n", encoding="utf-8"
        )
        res = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(empty_labels), "provider": "path"},
        )
        assert res.status_code == 400
        assert "label" in res.json()["detail"].lower()



def test_yolo_dataset_images_split_layout_is_discovered(isolated):
    root = isolated["roots"] / "images_split"
    images = root / "images" / "train"
    labels = root / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    Image.new("RGB", (32, 32)).save(images / "sample.JPG")
    (labels / "sample.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nnames:\n  - defect\n", encoding="utf-8"
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(root), "provider": "path"},
        )
        assert res.status_code == 200, res.text
        ds = res.json()["dataset"]
        assert ds["eligible_images"] == 1
        assert [s["name"] for s in ds["splits"]] == ["train"]


def test_yolo_dataset_archive_security_rejections_and_cleanup(isolated, monkeypatch):
    with TestClient(app) as client:
        # Symlink member inside a ZIP archive.
        symlink_buf = io.BytesIO()
        with zipfile.ZipFile(symlink_buf, "w") as zf:
            info = zipfile.ZipInfo("dataset/link")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "data.yaml")
        res = client.post(
            "/api/datasets/yolo/upload",
            files={
                "file": (
                    "symlink.zip",
                    symlink_buf.getvalue(),
                    "application/zip",
                )
            },
        )
        assert res.status_code == 400
        assert "symlink" in res.json()["detail"].lower()

        # Symlink member inside a TAR archive.
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w") as tf:
            info = tarfile.TarInfo("dataset/link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tf.addfile(info)
        res = client.post(
            "/api/datasets/yolo/upload",
            files={
                "file": ("symlink.tar", tar_buf.getvalue(), "application/x-tar")
            },
        )
        assert res.status_code == 400
        assert "link" in res.json()["detail"].lower()

        # Extracted size limit.
        original_extract_bytes = config.MAX_YOLO_EXTRACTED_BYTES
        monkeypatch.setattr(config, "MAX_YOLO_EXTRACTED_BYTES", 64)
        res = client.post(
            "/api/datasets/yolo/upload",
            files={"file": ("big.zip", _yaml_archive_bytes(), "application/zip")},
        )
        assert res.status_code == 400
        assert "exceed" in res.json()["detail"].lower()
        monkeypatch.setattr(
            config, "MAX_YOLO_EXTRACTED_BYTES", original_extract_bytes
        )

        # Entry count limit.
        original_entries = config.MAX_YOLO_ARCHIVE_ENTRIES
        monkeypatch.setattr(config, "MAX_YOLO_ARCHIVE_ENTRIES", 1)
        res = client.post(
            "/api/datasets/yolo/upload",
            files={"file": ("entries.zip", _yaml_archive_bytes(), "application/zip")},
        )
        assert res.status_code == 400
        assert "too many entries" in res.json()["detail"].lower()
        monkeypatch.setattr(
            config, "MAX_YOLO_ARCHIVE_ENTRIES", original_entries
        )

        # SSRF guard rejects private/loopback URLs.
        res = client.post(
            "/api/datasets/yolo/import",
            json={
                "source": "http://127.0.0.1:9/dataset.zip",
                "provider": "url",
            },
        )
        assert res.status_code == 400
        assert "local/private" in res.json()["detail"].lower()

        # Nothing was registered and temp extraction was cleaned up.
        assert client.get("/api/datasets/yolo").json()["datasets"] == []
        dataset_dir = isolated["tmp"] / "web_data" / "yolo_datasets"
        assert not dataset_dir.exists() or not any(dataset_dir.iterdir())
        tmp_dir = isolated["tmp"] / "web_data" / "import_tmp"
        assert not tmp_dir.exists() or not any(tmp_dir.iterdir())


def test_yolo_dataset_rejects_invalid_names_and_ambiguous_roots(isolated):
    bad_names = isolated["roots"] / "bad_names"
    (bad_names / "images").mkdir(parents=True)
    (bad_names / "labels").mkdir(parents=True)
    Image.new("RGB", (32, 32)).save(bad_names / "images" / "a.png")
    (bad_names / "labels" / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (bad_names / "data.yaml").write_text("path: .\nnames: []\n")

    ambiguous = isolated["roots"] / "ambiguous"
    for name in ("one", "two"):
        folder = ambiguous / name
        _make_yolo_flat_dataset(folder)

    with TestClient(app) as client:
        res = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(bad_names), "provider": "path"},
        )
        assert res.status_code == 400
        assert "names" in res.json()["detail"].lower()

        res = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(ambiguous), "provider": "path"},
        )
        assert res.status_code == 400
        assert "multiple" in res.json()["detail"].lower()


def test_yolo_dataset_revalidates_before_run_and_detects_source_changes(isolated):
    from api.services import yolo_dataset

    dataset = isolated["roots"] / "revalidate"
    images, labels, _yaml_path, _original = _make_yolo_flat_dataset(dataset)

    with TestClient(app) as client:
        imported = client.post(
            "/api/datasets/yolo/import",
            json={"source": str(dataset), "provider": "path"},
        )
        assert imported.status_code == 200
        dataset_id = imported.json()["dataset"]["id"]
        assert (
            client.post(f"/api/datasets/yolo/{dataset_id}/validate").status_code
            == 200
        )

        # Empty every label source after registration.
        for path in labels.glob("*.txt"):
            path.write_text("", encoding="utf-8")

        validate = client.post(f"/api/datasets/yolo/{dataset_id}/validate")
        assert validate.status_code == 400
        assert "label" in validate.json()["detail"].lower()

        started = client.post(
            "/api/batch/runs/reclass",
            json={"dataset_id": dataset_id, "split": "all"},
        )
        assert started.status_code == 400
        assert "label" in started.json()["detail"].lower()
        assert batch_service._JOBS == {}

        # Re-registering the same path updates the existing managed record id.
        for path in labels.glob("*.txt"):
            if path.name == "a.txt":
                path.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        again = yolo_dataset.import_yolo_source(
            str(dataset), source_type="path", provider="path"
        )
        assert again["id"] == dataset_id
        assert again["eligible_images"] == 1
