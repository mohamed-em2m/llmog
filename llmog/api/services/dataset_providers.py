"""Download adapters for Kaggle, Hugging Face and Roboflow datasets."""

from __future__ import annotations

import re
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlsplit

import httpx

from .. import config
from . import dataset_credentials, dataset_import, upload_store

_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
_ROBOFLOW_FORMAT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
_MAX_LIST_ENTRIES = 20_000
_HF_PAGE_LIMIT = 200
_ROBOFLOW_POLL_ATTEMPTS = 120
_ROBOFLOW_POLL_INTERVAL = 2.0
_sleep = time.sleep

_KAGGLE_HOSTS = {"www.kaggle.com", "kaggle.com"}
_HF_HOSTS = {
    "huggingface.co",
    "www.huggingface.co",
    "hf.co",
    "www.hf.co",
}
_ROBOFLOW_HOSTS = {
    "universe.roboflow.com",
    "www.universe.roboflow.com",
    "app.roboflow.com",
    "www.app.roboflow.com",
    "roboflow.com",
    "www.roboflow.com",
}


def _http_client(
    *, timeout: float = 30.0, follow_redirects: bool = False
) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=10.0),
        follow_redirects=follow_redirects,
    )


def detect_provider(source: str, kind: str = "auto") -> str:
    """Detect the provider from a pasted URL or shorthand identifier."""
    raw = (source or "").strip()
    lower = raw.lower()
    if lower.startswith("kaggle:") or "kaggle.com/datasets/" in lower:
        return "kaggle"
    if lower.startswith("hf://") or "huggingface.co/datasets/" in lower:
        return "huggingface"
    if lower.startswith("roboflow://") or "universe.roboflow.com/" in lower:
        return "roboflow"
    if lower.startswith(("http://", "https://")):
        return "url"
    return "path" if kind == "auto" else kind


def _provider_http_error(provider: str, exc: dataset_import.DownloadError) -> str:
    status = exc.status_code
    if provider == "kaggle":
        if status in (401, 403):
            return (
                "Kaggle authentication failed. Check your Kaggle username/API key "
                "or bearer token."
            )
        if status == 404:
            return "Kaggle dataset or version was not found (it may be private)."
        if status == 429:
            return "Kaggle rate limit reached. Try again later."
    elif provider == "huggingface":
        if status == 401:
            return "Hugging Face authentication failed. Check your HF token."
        if status == 403:
            return (
                "Hugging Face denied access. For a gated/private dataset, accept "
                "the license on Hugging Face and use an HF token with access."
            )
        if status == 404:
            return (
                "Hugging Face dataset, revision or file was not found "
                "(it may be private or gated)."
            )
        if status == 429:
            return (
                "Hugging Face rate limit reached. Try again later or add an HF token."
            )
    elif provider == "roboflow":
        if status in (401, 403):
            return "Roboflow authentication failed. Check your ROBOFLOW_API_KEY."
        if status == 404:
            return "Roboflow export link expired or is no longer available."
        if status == 429:
            return "Roboflow rate limit or export quota reached. Try again later."
    return str(exc)


# ── Kaggle ────────────────────────────────────────────────────────────────
def parse_kaggle_source(source: str, *, version: str = "") -> tuple[str, str, str]:
    raw = (source or "").strip()
    resolved_version = (version or "").strip()
    if raw.lower().startswith("kaggle://"):
        raw = raw[len("kaggle://") :]
    elif raw.lower().startswith("kaggle:"):
        raw = raw[len("kaggle:") :]

    if raw.startswith(("http://", "https://")):
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        if host not in _KAGGLE_HOSTS:
            raise ValueError("Kaggle import expects a kaggle.com/datasets/... URL.")
        segments = [unquote(seg) for seg in parts.path.split("/") if seg]
        try:
            index = segments.index("datasets")
            owner = segments[index + 1]
            dataset = segments[index + 2]
        except (ValueError, IndexError):
            raise ValueError(
                "Kaggle URL must look like "
                "https://www.kaggle.com/datasets/{owner}/{dataset}."
            )
        if not resolved_version:
            query = parse_qs(parts.query)
            resolved_version = (
                query.get("datasetVersionNumber") or query.get("version") or [""]
            )[0].strip()
    else:
        segments = [segment for segment in raw.split("/") if segment]
        if len(segments) == 2:
            owner, dataset = segments
        elif len(segments) == 3:
            owner, dataset, extra_version = segments
            if not resolved_version:
                resolved_version = extra_version
        else:
            raise ValueError(
                "Use a Kaggle dataset URL or owner/dataset[/version] identifier."
            )

    if not _SLUG_RE.match(owner) or not _SLUG_RE.match(dataset):
        raise ValueError("Invalid Kaggle owner or dataset name.")
    if resolved_version and not resolved_version.isdigit():
        raise ValueError("Kaggle dataset version must be a number.")
    return owner, dataset, resolved_version


def _import_kaggle(
    outcome: dataset_import.ImportOutcome,
    source: str,
    cred: dataset_credentials.ProviderCredential,
    *,
    version: str = "",
) -> None:
    if not cred.token:
        raise ValueError(
            "Kaggle credentials are required. Enter a Kaggle username and API "
            "key/token, or set KAGGLE_USERNAME and KAGGLE_KEY "
            "(or KAGGLE_API_TOKEN)."
        )
    owner, dataset, resolved_version = parse_kaggle_source(source, version=version)
    url = (
        "https://www.kaggle.com/api/v1/datasets/download/"
        f"{quote(owner, safe='')}/{quote(dataset, safe='')}"
    )
    if resolved_version:
        url = f"{url}?{urlencode({'datasetVersionNumber': resolved_version})}"

    with tempfile.TemporaryDirectory(dir=dataset_import._tmp_root()) as tmp:
        dest = Path(tmp) / f"{dataset}.zip"
        try:
            dataset_import._download_to_path(
                url,
                dest,
                config.MAX_IMPORT_BYTES,
                headers=cred.headers(),
                header_hosts=_KAGGLE_HOSTS,
            )
        except dataset_import.DownloadError as exc:
            raise ValueError(_provider_http_error("kaggle", exc)) from exc
        source_info = {
            "type": "kaggle",
            "owner": owner,
            "dataset": dataset,
            "version": resolved_version or "latest",
            "url": source,
        }
        dataset_import._import_image_or_container(
            dest, f"{dataset}.zip", source_info, outcome
        )
    if not outcome.items and not outcome.skipped:
        raise ValueError("No supported images were found in this Kaggle dataset.")


# ── Hugging Face ──────────────────────────────────────────────────────────
def _clean_subpath(value: str) -> str:
    cleaned = dataset_import._clean_member_name((value or "").strip())
    if cleaned is None and (value or "").strip():
        raise ValueError("Invalid Hugging Face subfolder or file path.")
    return cleaned or ""


def parse_hf_source(
    source: str, *, revision: str = "", subpath: str = ""
) -> tuple[str, str, str, bool]:
    raw = (source or "").strip()
    rev = (revision or "").strip().strip("/")
    sub = _clean_subpath(subpath)
    explicit_file = False

    if raw.lower().startswith("hf://"):
        body = raw[len("hf://") :]
        if body.lower().startswith("datasets/"):
            body = body[len("datasets/") :]
        segments = [unquote(seg) for seg in body.split("/") if seg]
        if len(segments) < 2:
            raise ValueError("Use hf://datasets/org/repo or a Hugging Face URL.")
        repo_id = f"{segments[0]}/{segments[1]}"
        if len(segments) > 2 and not sub:
            sub = _clean_subpath("/".join(segments[2:]))
    elif raw.startswith(("http://", "https://")):
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        if host not in _HF_HOSTS:
            raise ValueError(
                "Hugging Face import expects a huggingface.co/datasets/... URL."
            )
        segments = [unquote(seg) for seg in parts.path.split("/") if seg]
        if (
            len(segments) < 3
            or segments[0] != "datasets"
            or not segments[1]
            or not segments[2]
        ):
            raise ValueError(
                "Hugging Face URL must look like "
                "https://huggingface.co/datasets/{org}/{repo}."
            )
        repo_id = f"{segments[1]}/{segments[2]}"
        rest = segments[3:]
        if rest:
            kind = rest[0]
            if kind in ("tree", "blob", "resolve", "raw"):
                if len(rest) < 2:
                    raise ValueError("Hugging Face URL is missing a revision.")
                if not rev:
                    rev = rest[1]
                if kind in ("blob", "resolve", "raw"):
                    explicit_file = True
                if len(rest) > 2:
                    url_sub = _clean_subpath("/".join(rest[2:]))
                    sub = f"{url_sub}/{sub}".strip("/") if sub else url_sub
            elif kind not in ("dataviewer", "settings"):
                # Leniently accept repository subpaths in pasted links.
                url_sub = _clean_subpath("/".join(rest))
                sub = f"{url_sub}/{sub}".strip("/") if sub else url_sub
    else:
        body = raw
        if body.lower().startswith("datasets/"):
            body = body[len("datasets/") :]
        segments = [segment for segment in body.split("/") if segment]
        if len(segments) < 2:
            raise ValueError(
                "Use a Hugging Face dataset URL or org/repo[/path] identifier."
            )
        repo_id = f"{segments[0]}/{segments[1]}"
        if len(segments) > 2 and not sub:
            sub = _clean_subpath("/".join(segments[2:]))

    namespace, name = repo_id.split("/", 1)
    if not _SLUG_RE.match(namespace) or not _SLUG_RE.match(name):
        raise ValueError("Invalid Hugging Face dataset repository id.")
    if not rev:
        rev = "main"
    if sub:
        suffix = Path(sub).suffix.lower()
        if (
            suffix in upload_store.IMAGE_EXTS
            or dataset_import._is_archive_name(sub)
            or suffix == ".parquet"
        ):
            explicit_file = True
    return repo_id, rev, sub, explicit_file


def _next_link(header: str | None) -> str:
    if not header:
        return ""
    match = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', header)
    if match:
        return match.group(1).strip()
    for part in header.split(","):
        if "next" in part:
            inner = re.search(r"<([^>]+)>", part)
            if inner:
                return inner.group(1).strip()
    return ""


def _raise_hf_http(resp: httpx.Response, action: str) -> None:
    if resp.status_code < 400:
        return
    status = resp.status_code
    if status == 401:
        raise ValueError("Hugging Face authentication failed. Check your HF token.")
    if status == 403:
        raise ValueError(
            "Hugging Face denied access. For a gated/private dataset, accept "
            "its license on Hugging Face and use an HF token with access."
        )
    if status == 404:
        raise ValueError(
            "Hugging Face dataset, revision or path was not found "
            "(it may be private or gated)."
        )
    if status == 429:
        raise ValueError(
            "Hugging Face rate limit reached. Try again later or add an HF token."
        )
    raise ValueError(f"Hugging Face could not {action} (HTTP {status}).")


def _hf_list_files(
    repo_id: str, revision: str, subpath: str, token: str
) -> tuple[list[tuple[str, int | None]], bool]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = (
        "https://huggingface.co/api/datasets/"
        f"{quote(repo_id, safe='/')}/tree/{quote(revision or 'main', safe='')}"
    )
    clean_sub = subpath.strip("/")
    if clean_sub:
        url = f"{url}/{quote(clean_sub, safe='/')}"
    params: dict[str, str] | None = {"recursive": "true", "expand": "false"}
    entries: list[tuple[str, int | None]] = []
    truncated = False
    seen: set[str] = set()
    with _http_client(timeout=30.0) as client:
        for _ in range(_HF_PAGE_LIMIT):
            if not url or url in seen:
                break
            seen.add(url)
            try:
                resp = client.get(url, headers=headers, params=params)
            except httpx.HTTPError as exc:
                raise ValueError("Hugging Face request failed: network error.") from exc
            _raise_hf_http(resp, "list dataset files")
            try:
                payload = resp.json()
            except ValueError:
                raise ValueError(
                    "Hugging Face returned invalid JSON while listing files."
                )
            if not isinstance(payload, list):
                raise ValueError(
                    "Hugging Face returned an unexpected file listing response."
                )
            for item in payload:
                if not isinstance(item, dict) or item.get("type") != "file":
                    continue
                path = str(item.get("path") or "")
                if not path:
                    continue
                size_value = item.get("size")
                size: int | None = None
                if isinstance(size_value, (int, float)) and not isinstance(
                    size_value, bool
                ):
                    size = int(size_value)
                entries.append((path, size))
                if len(entries) >= _MAX_LIST_ENTRIES:
                    truncated = True
                    break
            if truncated:
                break
            next_url = _next_link(resp.headers.get("link"))
            if not next_url:
                break
            next_absolute = urljoin(url, next_url)
            if (urlsplit(next_absolute).hostname or "").lower() not in _HF_HOSTS:
                raise ValueError("Hugging Face returned an unexpected pagination host.")
            url = next_absolute
            params = (
                None if "?" in next_url else {"recursive": "true", "expand": "false"}
            )
    return entries, truncated


def _hf_supported_kind(path_str: str) -> str:
    suffix = Path(path_str).suffix.lower()
    if suffix in upload_store.IMAGE_EXTS:
        return "image"
    if dataset_import._is_archive_name(path_str):
        return "archive"
    if suffix == ".parquet":
        return "parquet"
    return ""


def _is_hidden_path(path_str: str) -> bool:
    return any(part.startswith(".") for part in path_str.split("/") if part)


def _hf_file_url(repo_id: str, revision: str, file_path: str) -> str:
    return (
        "https://huggingface.co/datasets/"
        f"{quote(repo_id, safe='/')}/resolve/"
        f"{quote(revision or 'main', safe='')}/{quote(file_path, safe='/')}"
    )


def _is_binary_type(pa: Any, dtype: Any) -> bool:
    return bool(
        pa.types.is_binary(dtype)
        or pa.types.is_large_binary(dtype)
        or pa.types.is_fixed_size_binary(dtype)
    )


def _looks_like_image_field(pa: Any, field: Any) -> bool:
    dtype = field.type
    if pa.types.is_struct(dtype):
        try:
            child = dtype.field("bytes")
        except KeyError:
            child = None
        if child is not None and _is_binary_type(pa, child.type):
            return True
    return field.name.lower() in {
        "image",
        "img",
        "photo",
        "picture",
    } and _is_binary_type(pa, dtype)


def _extract_parquet_image(value: Any) -> tuple[bytes | None, str]:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value), ""
    if isinstance(value, dict):
        raw = value.get("bytes")
        if isinstance(raw, (bytes, bytearray, memoryview)):
            hint = value.get("path") or value.get("name") or value.get("filename") or ""
            return bytes(raw), str(hint)
    return None, ""


def _import_parquet_images(
    path: Path,
    display_path: str,
    source_info: dict[str, Any],
    outcome: dataset_import.ImportOutcome,
) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        outcome.skipped.append(
            {
                "name": display_path,
                "reason": "Parquet file skipped: pyarrow is not installed.",
            }
        )
        return
    try:
        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow
    except Exception as exc:
        outcome.skipped.append(
            {"name": display_path, "reason": f"Could not read Parquet file: {exc}"}
        )
        return
    image_columns = [
        field.name for field in schema if _looks_like_image_field(pa, field)
    ]
    if not image_columns:
        return

    stem = Path(display_path).stem
    row_offset = 0
    try:
        for batch in parquet.iter_batches(batch_size=32, columns=image_columns):
            columns = {
                name: batch.column(index) for index, name in enumerate(image_columns)
            }
            for row_index in range(batch.num_rows):
                for column_name, array in columns.items():
                    value = array[row_index].as_py()
                    items = value if isinstance(value, list) else [value]
                    for sub_index, item in enumerate(items):
                        if len(outcome.items) >= outcome.limit:
                            outcome.truncated = True
                            return
                        data, hint = _extract_parquet_image(item)
                        if data is None:
                            if isinstance(item, dict) and item.get("path"):
                                outcome.skipped.append(
                                    {
                                        "name": str(item.get("path")),
                                        "reason": "Image reference has no embedded bytes.",
                                    }
                                )
                            continue
                        name = (
                            hint
                            or f"{stem}_{column_name}_{row_offset + row_index:06d}"
                            f"_{sub_index}.img"
                        )
                        outcome.total_scanned += 1
                        outcome.add_bytes(
                            data,
                            name,
                            {
                                **source_info,
                                "column": column_name,
                                "row": row_offset + row_index,
                            },
                        )
            row_offset += batch.num_rows
    except Exception as exc:
        outcome.skipped.append(
            {"name": display_path, "reason": f"Could not read Parquet file: {exc}"}
        )


def _import_huggingface(
    outcome: dataset_import.ImportOutcome,
    source: str,
    cred: dataset_credentials.ProviderCredential,
    *,
    revision: str = "",
    subpath: str = "",
) -> None:
    repo_id, rev, clean_sub, explicit_file = parse_hf_source(
        source, revision=revision, subpath=subpath
    )
    token = cred.token
    auth_headers = cred.headers()
    if explicit_file:
        files: list[tuple[str, int | None]] = [(clean_sub, None)]
        listing_truncated = False
    else:
        files, listing_truncated = _hf_list_files(repo_id, rev, clean_sub, token)
    if listing_truncated:
        outcome.truncated = True

    supported = [
        (path, size)
        for path, size in files
        if _hf_supported_kind(path) and not _is_hidden_path(path)
    ]
    if not supported:
        location = f"'{clean_sub}' in " if clean_sub else ""
        raise ValueError(
            f"No supported image, archive or Parquet files found in {location}"
            f"Hugging Face dataset '{repo_id}'."
        )

    with tempfile.TemporaryDirectory(dir=dataset_import._tmp_root()) as tmp:
        downloaded_total = 0
        for file_path, declared_size in supported:
            if len(outcome.items) >= outcome.limit:
                outcome.truncated = True
                break
            kind = _hf_supported_kind(file_path)
            remaining = config.MAX_IMPORT_BYTES - downloaded_total
            if remaining <= 0:
                outcome.truncated = True
                break

            # Per-image files get a tighter cap; archives/Parquet may be large.
            if kind == "image" and declared_size is not None:
                if declared_size > config.MAX_UPLOAD_BYTES:
                    outcome.skipped.append(
                        {
                            "name": file_path,
                            "reason": (
                                f"Exceeds {config.MAX_UPLOAD_MB} MB per-image limit."
                            ),
                        }
                    )
                    continue
                if declared_size > remaining:
                    outcome.truncated = True
                    break
            elif declared_size is not None and declared_size > remaining:
                outcome.truncated = True
                break

            if kind == "image":
                file_limit = min(config.MAX_UPLOAD_BYTES, remaining)
            else:
                file_limit = remaining

            url = _hf_file_url(repo_id, rev, file_path)
            dest = Path(tmp) / "download.bin"
            try:
                dataset_import._download_to_path(
                    url,
                    dest,
                    file_limit,
                    headers=auth_headers,
                    header_hosts=_HF_HOSTS,
                )
            except dataset_import.DownloadError as exc:
                if exc.status_code in (401, 403, 429):
                    raise ValueError(_provider_http_error("huggingface", exc)) from exc
                if exc.status_code is None and "exceeds" in str(exc).lower():
                    per_image_limit = (
                        kind == "image"
                        and file_limit == config.MAX_UPLOAD_BYTES
                        and config.MAX_UPLOAD_BYTES <= remaining
                    )
                    if per_image_limit:
                        outcome.skipped.append(
                            {
                                "name": file_path,
                                "reason": (
                                    f"Exceeds {config.MAX_UPLOAD_MB} MB per-image limit."
                                ),
                            }
                        )
                        continue
                    outcome.truncated = True
                    break
                outcome.skipped.append(
                    {
                        "name": file_path,
                        "reason": _provider_http_error("huggingface", exc),
                    }
                )
                continue

            downloaded_total += dest.stat().st_size
            source_info = {
                "type": "huggingface",
                "repo": repo_id,
                "revision": rev,
                "file": file_path,
                "url": source,
            }
            if kind == "image":
                try:
                    data = dest.read_bytes()
                except OSError as exc:
                    outcome.skipped.append(
                        {"name": file_path, "reason": f"Read failed: {exc}"}
                    )
                    continue
                outcome.total_scanned += 1
                outcome.add_bytes(data, file_path, source_info)
            elif kind == "archive":
                try:
                    dataset_import._import_image_or_container(
                        dest,
                        Path(file_path).name,
                        source_info,
                        outcome,
                    )
                except ValueError as exc:
                    if "limit" in str(exc).lower():
                        raise
                    outcome.skipped.append({"name": file_path, "reason": str(exc)})
            else:
                _import_parquet_images(dest, file_path, source_info, outcome)

    if not outcome.items and not outcome.skipped:
        raise ValueError(
            f"No supported images were found in Hugging Face dataset '{repo_id}'."
        )


# ── Roboflow ──────────────────────────────────────────────────────────────
def parse_roboflow_source(
    source: str, *, version: str = "", format: str = ""
) -> tuple[str, str, str, str]:
    raw = (source or "").strip()
    resolved_version = (version or "").strip()
    resolved_format = (format or "").strip().lower()

    if raw.lower().startswith("roboflow://"):
        body = raw[len("roboflow://") :]
        segments = [unquote(seg) for seg in body.split("/") if seg]
        if len(segments) < 2:
            raise ValueError("Use roboflow://workspace/project/version/format.")
        workspace, project = segments[0], segments[1]
        if len(segments) >= 3 and not resolved_version:
            resolved_version = segments[2]
        if len(segments) >= 4 and not resolved_format:
            resolved_format = segments[3]
    elif raw.startswith(("http://", "https://")):
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        if host not in _ROBOFLOW_HOSTS:
            raise ValueError("Roboflow import expects a universe.roboflow.com/... URL.")
        segments = [unquote(seg) for seg in parts.path.split("/") if seg]
        if len(segments) < 2:
            raise ValueError(
                "Roboflow URL must include a workspace and project, e.g. "
                "https://universe.roboflow.com/workspace/project/dataset/1."
            )
        workspace, project = segments[0], segments[1]
        rest = segments[2:]
        query = parse_qs(parts.query)
        if not resolved_version:
            if rest:
                if rest[0] in ("dataset", "model") and len(rest) >= 2:
                    resolved_version = rest[1]
                elif rest[0].isdigit():
                    resolved_version = rest[0]
            if not resolved_version and query.get("version"):
                resolved_version = query["version"][0].strip()
        if not resolved_format and query.get("format"):
            resolved_format = query["format"][0].strip().lower()
    else:
        segments = [unquote(seg) for seg in raw.split("/") if seg]
        if len(segments) < 2:
            raise ValueError(
                "Use workspace/project/version[/format] or a Roboflow Universe URL."
            )
        workspace, project = segments[0], segments[1]
        if len(segments) >= 3 and not resolved_version:
            resolved_version = segments[2]
        if len(segments) >= 4 and not resolved_format:
            resolved_format = segments[3]

    if not _SLUG_RE.match(workspace) or not _SLUG_RE.match(project):
        raise ValueError("Invalid Roboflow workspace or project name.")
    if resolved_version and not resolved_version.isdigit():
        raise ValueError("Roboflow dataset version must be a number.")
    resolved_format = resolved_format or "coco"
    if not _ROBOFLOW_FORMAT_RE.match(resolved_format):
        raise ValueError("Invalid Roboflow export format.")
    return workspace, project, resolved_version, resolved_format


def _redact_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "***")


def _roboflow_error_detail(resp: httpx.Response, secret: str = "") -> str:
    try:
        data = resp.json()
    except ValueError:
        return ""
    if isinstance(data, dict):
        for key in ("error", "message", "detail"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return _redact_secret(value.strip(), secret)[:240]
    return ""


def _resolve_roboflow_version(
    client: httpx.Client, workspace: str, project: str, headers: dict[str, str]
) -> str:
    try:
        resp = client.get(
            "https://api.roboflow.com/universe/search",
            params={"q": f"{workspace}/{project}"},
            headers=headers,
        )
    except httpx.HTTPError as exc:
        raise ValueError(
            "Could not resolve the latest Roboflow version: network error."
        ) from exc
    if resp.status_code >= 400:
        raise ValueError(
            "Could not determine the latest Roboflow version. Include it in the "
            "URL (e.g. .../dataset/1) or in the version field."
        )
    try:
        data = resp.json()
    except ValueError:
        data = None
    results = data.get("results") if isinstance(data, dict) else None
    if isinstance(results, list):
        for result in results:
            if not isinstance(result, dict):
                continue
            latest = result.get("latestVersion")
            if latest is not None and str(latest).strip().isdigit():
                return str(latest).strip()
    raise ValueError(
        "Could not determine the latest Roboflow version. Include it in the "
        "URL (e.g. .../dataset/1) or in the version field."
    )


def _roboflow_wait_export(
    client: httpx.Client,
    export_url: str,
    headers: dict[str, str],
    *,
    token: str = "",
) -> str:
    for _ in range(_ROBOFLOW_POLL_ATTEMPTS):
        try:
            resp = client.get(export_url, headers=headers)
        except httpx.HTTPError as exc:
            raise ValueError("Roboflow export request failed: network error.") from exc
        if resp.status_code == 202:
            _sleep(_ROBOFLOW_POLL_INTERVAL)
            continue
        if resp.status_code == 200:
            try:
                data = resp.json()
            except ValueError:
                raise ValueError("Roboflow returned an invalid export response.")
            export = data.get("export") if isinstance(data, dict) else None
            link = export.get("link") if isinstance(export, dict) else None
            if isinstance(link, str) and link.strip():
                return link.strip()
            _sleep(_ROBOFLOW_POLL_INTERVAL)
            continue
        if resp.status_code in (400, 401, 403, 404, 429):
            detail = _roboflow_error_detail(resp, token)
            if resp.status_code == 401:
                message = "Roboflow authentication failed. Check your ROBOFLOW_API_KEY."
            elif resp.status_code == 403:
                message = (
                    "Roboflow denied access to this dataset or your API key "
                    "lacks access."
                )
            elif resp.status_code == 404:
                message = (
                    "Roboflow project, version or format was not found or is "
                    "not accessible."
                )
            elif resp.status_code == 429:
                message = (
                    "Roboflow rate limit or daily Universe export quota "
                    "reached. Try again later."
                )
            else:
                message = (
                    "Roboflow rejected the export request (check version and "
                    "export format)."
                )
            if detail:
                message = f"{message} ({detail})"
            raise ValueError(message)
        raise ValueError(f"Roboflow export failed (HTTP {resp.status_code}).")
    raise ValueError(
        "Roboflow export is still preparing. Try again or choose a smaller "
        "dataset/format."
    )


def _import_roboflow(
    outcome: dataset_import.ImportOutcome,
    source: str,
    cred: dataset_credentials.ProviderCredential,
    *,
    version: str = "",
    format: str = "",
) -> None:
    if not cred.token:
        raise ValueError(
            "Roboflow API key is required. Enter it in the import form or set "
            "ROBOFLOW_API_KEY."
        )
    workspace, project, resolved_version, resolved_format = parse_roboflow_source(
        source, version=version, format=format
    )
    headers = {**cred.headers(), "Accept": "application/json"}
    with _http_client(timeout=30.0) as client:
        if not resolved_version:
            resolved_version = _resolve_roboflow_version(
                client, workspace, project, headers
            )
        export_url = (
            "https://api.roboflow.com/"
            f"{quote(workspace, safe='')}/{quote(project, safe='')}/"
            f"{quote(resolved_version, safe='')}/{quote(resolved_format, safe='')}"
        )
        link = _roboflow_wait_export(client, export_url, headers, token=cred.token)
    with tempfile.TemporaryDirectory(dir=dataset_import._tmp_root()) as tmp:
        dest = Path(tmp) / f"{project}.zip"
        try:
            dataset_import._download_to_path(link, dest, config.MAX_IMPORT_BYTES)
        except dataset_import.DownloadError as exc:
            raise ValueError(_provider_http_error("roboflow", exc)) from exc
        source_info = {
            "type": "roboflow",
            "workspace": workspace,
            "project": project,
            "version": resolved_version,
            "format": resolved_format,
            "url": source,
        }
        dataset_import._import_image_or_container(
            dest, f"{project}.zip", source_info, outcome
        )
    if not outcome.items and not outcome.skipped:
        raise ValueError(
            "No supported images were found in this Roboflow dataset export."
        )


def import_provider(
    provider: str,
    source: str,
    *,
    recursive: bool = True,
    max_items: int | None = None,
    version: str = "",
    format: str = "",
    revision: str = "",
    subpath: str = "",
    token: str = "",
    username: str = "",
    save_credentials: bool = False,
) -> dict[str, Any]:
    provider = (provider or "").strip().lower()
    if provider not in {"kaggle", "huggingface", "roboflow"}:
        raise ValueError("Unsupported dataset provider.")
    cred = dataset_credentials.resolve_credentials(
        provider,
        token=token,
        username=username,
        save=save_credentials,
    )
    outcome = dataset_import.ImportOutcome(
        source=source,
        source_type=provider,
        limit=dataset_import._limit(max_items),
        provider=provider,
    )
    if provider == "kaggle":
        _import_kaggle(outcome, source, cred, version=version)
    elif provider == "huggingface":
        _import_huggingface(outcome, source, cred, revision=revision, subpath=subpath)
    else:
        _import_roboflow(
            outcome,
            source,
            cred,
            version=version,
            format=format,
        )
    return outcome.as_dict()
