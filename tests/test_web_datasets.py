"""Tests for dataset import, upload storage metadata and the batch queue."""

from __future__ import annotations

import base64
import copy
import io
import json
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
