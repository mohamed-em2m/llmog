"""Dataset import from server-local paths, URLs, manifests and archives."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from .. import config
from . import upload_store

_MAX_ARCHIVE_ENTRIES = 20_000
_MAX_MANIFEST_BYTES = 10 * 1024 * 1024
_MAX_REDIRECTS = 5
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DownloadError(ValueError):
    """A network/download failure with an optional HTTP status code."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ImportOutcome:
    source: str
    source_type: str
    limit: int
    provider: str = ""
    items: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    total_scanned: int = 0
    truncated: bool = False
    seen_hashes: set[str] = field(default_factory=set)
    existing_by_hash: dict[str, dict[str, Any]] = field(default_factory=dict)
    resolved_items: list[dict[str, Any]] = field(default_factory=list)
    _resolved_ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.existing_by_hash:
            self.existing_by_hash = upload_store.items_by_hash()
        if not self.seen_hashes:
            self.seen_hashes = set(self.existing_by_hash)

    def _remember(self, item: dict[str, Any]) -> None:
        item_id = str(item.get("id") or "")
        if not item_id or item_id in self._resolved_ids:
            return
        self._resolved_ids.add(item_id)
        self.resolved_items.append(item)

    def add_bytes(self, data: bytes, name: str, source_info: dict[str, Any]) -> bool:
        display = upload_store.normalize_display_name(name)
        if len(self.items) >= self.limit:
            self.truncated = True
            return False
        digest = hashlib.sha256(data).hexdigest()
        if digest in self.seen_hashes:
            existing = self.existing_by_hash.get(digest)
            if existing is not None:
                self._remember(existing)
            self.skipped.append(
                {"name": display, "reason": "Duplicate of an existing/imported image."}
            )
            return False
        try:
            item = upload_store.store_image_bytes(data, display, source_info)
        except ValueError as exc:
            self.skipped.append({"name": display, "reason": str(exc)})
            return False
        self.seen_hashes.add(digest)
        self.existing_by_hash[digest] = item
        self.items.append(item)
        self._remember(item)
        return True

    def as_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "all_items": self.resolved_items,
            "imported": len(self.items),
            "skipped": self.skipped[:100],
            "skipped_count": len(self.skipped),
            "total_scanned": self.total_scanned,
            "truncated": self.truncated,
            "source": self.source,
            "source_type": self.source_type,
            "provider": self.provider or self.source_type,
            "limit": self.limit,
        }


def _limit(max_items: int | None) -> int:
    cap = max(1, int(config.MAX_IMPORT_FILES))
    if max_items is None:
        return cap
    try:
        requested = int(max_items)
    except (TypeError, ValueError):
        return cap
    return max(1, min(requested, cap))


def _clean_member_name(name: str) -> str | None:
    raw = (name or "").replace("\\", "/")
    if not raw or raw.startswith("/") or _DRIVE_RE.match(raw):
        return None
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None
    return "/".join(parts)


def _display_name_from_url(url: str) -> str:
    path = unquote(urlsplit(url).path)
    base = Path(path).name
    return base or "image"


def _tmp_root() -> Path:
    config.IMPORT_TMP_DIR.mkdir(parents=True, exist_ok=True)
    return config.IMPORT_TMP_DIR


def _is_archive_name(name: str) -> bool:
    lowered = (name or "").lower()
    return lowered.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2"))


def _resolve_local_path(raw: str) -> Path:
    if not config.ALLOW_LOCAL_IMPORT:
        raise ValueError(
            "Local path import is disabled. Set LLMOG_ALLOW_LOCAL_IMPORT=1 to enable it."
        )
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = config.PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise ValueError(f"Path not found: {raw}")
    except OSError as exc:
        raise ValueError(f"Could not access path '{raw}': {exc}")
    roots = [Path(root).expanduser().resolve() for root in config.IMPORT_ROOTS]
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(root) for root in roots) or "(none)"
        raise ValueError(
            f"Path '{raw}' is outside the allowed import roots ({allowed}). "
            "Set LLMOG_IMPORT_ROOTS to allow additional folders."
        )
    return resolved


def _import_local_file(
    path: Path, display: str, outcome: ImportOutcome, roots: list[Path]
) -> None:
    outcome.total_scanned += 1
    if path.is_symlink():
        outcome.skipped.append({"name": display, "reason": "Symlink skipped."})
        return
    try:
        resolved = path.resolve()
    except OSError:
        outcome.skipped.append({"name": display, "reason": "Could not resolve file."})
        return
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        outcome.skipped.append(
            {"name": display, "reason": "Resolves outside allowed import roots."}
        )
        return
    try:
        size = resolved.stat().st_size
    except OSError:
        outcome.skipped.append({"name": display, "reason": "Could not stat file."})
        return
    if size > config.MAX_UPLOAD_BYTES:
        outcome.skipped.append(
            {
                "name": display,
                "reason": f"Exceeds {config.MAX_UPLOAD_MB} MB per-image limit.",
            }
        )
        return
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        outcome.skipped.append({"name": display, "reason": f"Read failed: {exc}"})
        return
    outcome.add_bytes(data, display, {"type": "path", "path": str(resolved)})


def import_local_path(
    raw: str,
    *,
    recursive: bool = True,
    max_items: int | None = None,
) -> dict[str, Any]:
    resolved = _resolve_local_path(raw)
    outcome = ImportOutcome(source=raw, source_type="path", limit=_limit(max_items))
    roots = [Path(root).expanduser().resolve() for root in config.IMPORT_ROOTS]
    if resolved.is_file():
        if _is_archive_name(resolved.name):
            return import_archive_path(resolved, raw, max_items=max_items)
        if resolved.suffix.lower() not in upload_store.IMAGE_EXTS:
            raise ValueError(
                "File must be a supported image or a .zip/.tar/.tar.gz archive."
            )
        _import_local_file(resolved, resolved.name, outcome, roots)
        return outcome.as_dict()
    if not resolved.is_dir():
        raise ValueError("Path must be a folder or image file.")

    stopped = False
    if recursive:
        walker = os.walk(resolved, followlinks=False)
    else:
        walker = [
            (
                str(resolved),
                [],
                [child.name for child in sorted(resolved.iterdir()) if child.is_file()],
            )
        ]
    for root, dirs, files in walker:
        if stopped:
            break
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for file_name in sorted(files):
            if file_name.startswith("."):
                continue
            if Path(file_name).suffix.lower() not in upload_store.IMAGE_EXTS:
                continue
            file_path = Path(root) / file_name
            if len(outcome.items) >= outcome.limit:
                outcome.truncated = True
                stopped = True
                break
            display = file_path.relative_to(resolved).as_posix()
            _import_local_file(file_path, display, outcome, roots)
    if not outcome.items and not outcome.skipped:
        raise ValueError(f"No supported images found in '{raw}'.")
    return outcome.as_dict()


def _is_private_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    targets = [ip]
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        targets.append(mapped)
    return any(
        target.is_private
        or target.is_loopback
        or target.is_link_local
        or target.is_multicast
        or target.is_reserved
        or target.is_unspecified
        for target in targets
    )


def _validate_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are supported.")
    host = parts.hostname
    if not host:
        raise ValueError("URL is missing a hostname.")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        raise ValueError("URL has an invalid port.")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise ValueError(f"Could not resolve host '{host}'.")
    if not config.ALLOW_PRIVATE_IMPORT_URLS:
        for info in infos:
            try:
                ip = ipaddress.ip_address(info[4][0])
            except ValueError:
                continue
            if _is_private_ip(ip):
                raise ValueError(
                    f"URL points to a local/private address ({ip}). "
                    "Set LLMOG_IMPORT_ALLOW_PRIVATE_URLS=1 to allow it."
                )
    return url


def _safe_error_url(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


def _download_to_path(
    url: str,
    dest: Path,
    max_bytes: int,
    *,
    headers: dict[str, str] | None = None,
    header_hosts: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[str, str]:
    current = _validate_url(url)
    timeout = httpx.Timeout(60.0, connect=10.0)
    if header_hosts:
        allowed_hosts = {str(host).lower() for host in header_hosts}
    elif headers:
        allowed_hosts = {(urlsplit(current).hostname or "").lower()}
    else:
        allowed_hosts = set()
    limit_mb = max(1, int(max_bytes // (1024 * 1024)))
    try:
        with httpx.Client(follow_redirects=False, timeout=timeout) as client:
            for _ in range(_MAX_REDIRECTS + 1):
                parsed_current = urlsplit(current)
                host = (parsed_current.hostname or "").lower()
                request_headers = (
                    headers
                    if headers
                    and host in allowed_hosts
                    and parsed_current.scheme == "https"
                    else None
                )
                with client.stream("GET", current, headers=request_headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise ValueError(
                                "Redirect response is missing a Location header."
                            )
                        current = _validate_url(urljoin(current, location))
                        continue
                    if resp.status_code >= 400:
                        raise DownloadError(
                            f"Download failed with HTTP {resp.status_code} for "
                            f"{_safe_error_url(current)}",
                            status_code=resp.status_code,
                        )
                    raw_length = resp.headers.get("content-length")
                    if raw_length:
                        try:
                            declared = int(raw_length)
                        except ValueError:
                            declared = 0
                        if declared > max_bytes:
                            raise DownloadError(
                                f"Download exceeds {limit_mb} MB limit."
                            )
                    total = 0
                    with dest.open("wb") as fh:
                        for chunk in resp.iter_bytes(64 * 1024):
                            total += len(chunk)
                            if total > max_bytes:
                                raise DownloadError(
                                    f"Download exceeds {limit_mb} MB limit."
                                )
                            fh.write(chunk)
                    return current, resp.headers.get("content-type", "")
    except httpx.HTTPError as exc:
        raise ValueError(f"Download failed: {exc}") from exc
    raise ValueError("Too many redirects while downloading URL.")


def _import_image_or_container(
    path: Path,
    display_hint: str,
    source_info: dict[str, Any],
    outcome: ImportOutcome,
    *,
    base_url: str | None = None,
    depth: int = 0,
) -> None:
    size = path.stat().st_size
    if size <= 0:
        outcome.skipped.append({"name": display_hint, "reason": "Empty file."})
        return
    if size <= config.MAX_UPLOAD_BYTES:
        data = path.read_bytes()
        try:
            upload_store.validate_image_bytes(data, display_hint)
        except ValueError:
            data = b""
        if data:
            outcome.total_scanned += 1
            outcome.add_bytes(data, display_hint, source_info)
            return

    if zipfile.is_zipfile(path):
        _import_zip(path, outcome, source_info)
        return
    if tarfile.is_tarfile(path):
        _import_tar(path, outcome, source_info)
        return

    if depth == 0 and size <= _MAX_MANIFEST_BYTES:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            obj = None
        if obj is not None:
            if isinstance(obj, dict):
                entries = obj.get("images") or obj.get("urls") or obj.get("items")
            else:
                entries = obj
            if isinstance(entries, list):
                _import_manifest_entries(entries, outcome, base_url, depth)
                return
            raise ValueError(
                "JSON manifest must be a list of URLs or contain an 'images' list."
            )
    if size > config.MAX_UPLOAD_BYTES:
        raise ValueError(
            f"'{display_hint}' exceeds the {config.MAX_UPLOAD_MB} MB per-image limit."
        )
    raise ValueError(
        f"'{display_hint}' is not a readable image, dataset archive, or manifest."
    )


def _import_zip(
    path: Path, outcome: ImportOutcome, source_info: dict[str, Any]
) -> None:
    with zipfile.ZipFile(path) as zf:
        infos = sorted(zf.infolist(), key=lambda item: item.filename)
        total_bytes = 0
        for idx, info in enumerate(infos):
            if idx >= _MAX_ARCHIVE_ENTRIES:
                outcome.truncated = True
                break
            if info.is_dir():
                continue
            cleaned = _clean_member_name(info.filename)
            if cleaned is None:
                outcome.skipped.append(
                    {"name": info.filename, "reason": "Unsafe archive path."}
                )
                continue
            if Path(cleaned).suffix.lower() not in upload_store.IMAGE_EXTS:
                continue
            if len(outcome.items) >= outcome.limit:
                outcome.truncated = True
                break
            if info.file_size > config.MAX_UPLOAD_BYTES:
                outcome.skipped.append(
                    {
                        "name": cleaned,
                        "reason": f"Exceeds {config.MAX_UPLOAD_MB} MB per-image limit.",
                    }
                )
                continue
            try:
                with zf.open(info) as fh:
                    data = fh.read(config.MAX_UPLOAD_BYTES + 1)
            except Exception as exc:
                outcome.skipped.append(
                    {"name": cleaned, "reason": f"Could not read archive entry: {exc}"}
                )
                continue
            if len(data) > config.MAX_UPLOAD_BYTES:
                outcome.skipped.append(
                    {
                        "name": cleaned,
                        "reason": f"Exceeds {config.MAX_UPLOAD_MB} MB per-image limit.",
                    }
                )
                continue
            total_bytes += len(data)
            if total_bytes > config.MAX_IMPORT_BYTES:
                raise ValueError(
                    f"Archive expands beyond {config.MAX_IMPORT_MB} MB limit."
                )
            outcome.total_scanned += 1
            outcome.add_bytes(data, cleaned, source_info)


def _import_tar(
    path: Path, outcome: ImportOutcome, source_info: dict[str, Any]
) -> None:
    with tarfile.open(path, "r:*") as tf:
        members = sorted(
            (member for member in tf.getmembers() if member.isfile()),
            key=lambda member: member.name,
        )
        if len(members) > _MAX_ARCHIVE_ENTRIES:
            outcome.truncated = True
            members = members[:_MAX_ARCHIVE_ENTRIES]
        total_bytes = 0
        for member in members:
            cleaned = _clean_member_name(member.name)
            if cleaned is None:
                outcome.skipped.append(
                    {"name": member.name, "reason": "Unsafe archive path."}
                )
                continue
            if Path(cleaned).suffix.lower() not in upload_store.IMAGE_EXTS:
                continue
            if len(outcome.items) >= outcome.limit:
                outcome.truncated = True
                break
            if member.size > config.MAX_UPLOAD_BYTES:
                outcome.skipped.append(
                    {
                        "name": cleaned,
                        "reason": f"Exceeds {config.MAX_UPLOAD_MB} MB per-image limit.",
                    }
                )
                continue
            try:
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                data = extracted.read(config.MAX_UPLOAD_BYTES + 1)
            except Exception as exc:
                outcome.skipped.append(
                    {"name": cleaned, "reason": f"Could not read archive entry: {exc}"}
                )
                continue
            if len(data) > config.MAX_UPLOAD_BYTES:
                outcome.skipped.append(
                    {
                        "name": cleaned,
                        "reason": f"Exceeds {config.MAX_UPLOAD_MB} MB per-image limit.",
                    }
                )
                continue
            total_bytes += len(data)
            if total_bytes > config.MAX_IMPORT_BYTES:
                raise ValueError(
                    f"Archive expands beyond {config.MAX_IMPORT_MB} MB limit."
                )
            outcome.total_scanned += 1
            outcome.add_bytes(data, cleaned, source_info)


def _import_manifest_entries(
    entries: list[Any],
    outcome: ImportOutcome,
    base_url: str | None,
    depth: int,
) -> None:
    if base_url is None:
        raise ValueError("A URL manifest requires a base URL.")
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as tmp:
        tmp_path = Path(tmp) / "item.bin"
        for index, entry in enumerate(entries):
            if len(outcome.items) >= outcome.limit:
                outcome.truncated = True
                break
            if isinstance(entry, str):
                raw_url = entry
            elif isinstance(entry, dict) and entry.get("url"):
                raw_url = str(entry["url"])
            else:
                outcome.skipped.append(
                    {"name": f"manifest[{index}]", "reason": "Missing URL string."}
                )
                continue
            item_url = urljoin(base_url, raw_url)
            try:
                final_url, _ctype = _download_to_path(
                    item_url, tmp_path, config.MAX_UPLOAD_BYTES
                )
            except ValueError as exc:
                outcome.skipped.append({"name": item_url, "reason": str(exc)})
                continue
            try:
                _import_image_or_container(
                    tmp_path,
                    _display_name_from_url(final_url),
                    {"type": "url", "url": final_url},
                    outcome,
                    base_url=final_url,
                    depth=depth + 1,
                )
            except ValueError as exc:
                outcome.skipped.append({"name": item_url, "reason": str(exc)})


def import_url(url: str, *, max_items: int | None = None) -> dict[str, Any]:
    url = (url or "").strip()
    if not url:
        raise ValueError("Provide a URL.")
    _validate_url(url)
    outcome = ImportOutcome(source=url, source_type="url", limit=_limit(max_items))
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as tmp:
        tmp_path = Path(tmp) / "download.bin"
        final_url, _ctype = _download_to_path(url, tmp_path, config.MAX_IMPORT_BYTES)
        _import_image_or_container(
            tmp_path,
            _display_name_from_url(final_url),
            {"type": "url", "url": final_url},
            outcome,
            base_url=final_url,
        )
    if not outcome.items and not outcome.skipped:
        raise ValueError("URL did not provide any supported images.")
    return outcome.as_dict()


def import_archive_path(
    path: Path,
    source_name: str,
    *,
    max_items: int | None = None,
) -> dict[str, Any]:
    outcome = ImportOutcome(
        source=source_name, source_type="archive", limit=_limit(max_items)
    )
    _import_image_or_container(
        path,
        Path(source_name).name or "archive",
        {"type": "archive", "name": source_name},
        outcome,
    )
    if not outcome.items and not outcome.skipped:
        raise ValueError("Archive did not contain any supported images.")
    return outcome.as_dict()


async def import_archive_upload(
    upload, *, max_items: int | None = None
) -> dict[str, Any]:
    source_name = upload.filename or "archive"
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as tmp:
        tmp_path = Path(tmp) / "archive.upload"
        total = 0
        with tmp_path.open("wb") as fh:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > config.MAX_IMPORT_BYTES:
                    raise ValueError(
                        f"Archive exceeds {config.MAX_IMPORT_MB} MB limit."
                    )
                fh.write(chunk)
        return import_archive_path(tmp_path, source_name, max_items=max_items)


def import_source(
    source: str,
    *,
    source_type: str = "auto",
    provider: str = "auto",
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
    raw = (source or "").strip()
    if not raw:
        raise ValueError("Provide a folder path, URL or dataset identifier.")
    kind = (source_type or "auto").lower()
    selected = (provider or "auto").lower()
    if kind not in {"auto", "path", "url"}:
        raise ValueError("source_type must be 'auto', 'path', or 'url'.")

    if selected != "auto":
        effective = selected
    else:
        from . import dataset_providers

        effective = dataset_providers.detect_provider(raw, kind)
        if kind == "path" and effective in {"kaggle", "huggingface", "roboflow"}:
            effective = "path"
        if kind == "url" and effective == "path":
            effective = "url"

    if effective in {"kaggle", "huggingface", "roboflow"}:
        from . import dataset_providers

        return dataset_providers.import_provider(
            effective,
            raw,
            recursive=recursive,
            max_items=max_items,
            version=version,
            format=format,
            revision=revision,
            subpath=subpath,
            token=token,
            username=username,
            save_credentials=save_credentials,
        )
    if effective == "url":
        return import_url(raw, max_items=max_items)
    if effective == "path":
        return import_local_path(raw, recursive=recursive, max_items=max_items)
    raise ValueError("provider must be 'auto', 'path', 'url', or a dataset provider.")
