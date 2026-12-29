"""Managed YOLO dataset discovery, validation and staging for reclassification.

Supported sources:
  * server-local YOLO dataset folders (referenced in place),
  * server-local ZIP/TAR archives (extracted into managed storage),
  * direct http(s) archive URLs,
  * uploaded ZIP/TAR archives.

A source is accepted only when a valid ``data.yaml`` (mapping with non-empty
``names``) and matching YOLO image/label folder pair(s) with at least one
matching non-empty label are found. Imported datasets are registered with a
stable ``dataset_id`` and stored under ``WEB_DATA_DIR/yolo_datasets``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import tarfile
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import config
from . import dataset_import, paths

DEFAULT_IMAGE_EXTENSIONS = ".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff,.gif"
_YAML_SUFFIXES = {".yaml", ".yml"}
_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2")
_MAX_MEMBER_DEPTH = 24
_MAX_SEARCH_DEPTH = 2


# ── helpers ───────────────────────────────────────────────────────────────


def _normalize_extensions(raw: Any) -> Tuple[str, ...]:
    text = str(raw or DEFAULT_IMAGE_EXTENSIONS)
    exts = tuple(
        ext.strip().lower()
        if ext.strip().startswith(".")
        else f".{ext.strip().lower()}"
        for ext in text.split(",")
        if ext.strip()
    )
    return exts or (".jpg", ".jpeg", ".png")


def _extensions_text(raw: Any) -> str:
    return ",".join(_normalize_extensions(raw))


def load_yaml_mapping(yaml_path: str | Path) -> Dict[str, Any]:
    import yaml

    try:
        with open(yaml_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except Exception as exc:
        raise ValueError(f"Could not read {Path(yaml_path).name}: {exc}")
    if not isinstance(data, dict):
        raise ValueError(f"{Path(yaml_path).name} must contain a mapping.")
    return data


def yaml_names(data: Dict[str, Any]) -> List[str]:
    names = data.get("names", []) or []
    if isinstance(names, dict):
        try:
            names = [names[k] for k in sorted(names, key=lambda k: int(k))]
        except Exception:
            names = [names[k] for k in sorted(names, key=str)]
    if isinstance(names, (str, bytes)):
        names = [names]
    if not isinstance(names, list):
        return []
    return [str(name).strip() for name in names if str(name).strip()]


def _datasets_dir() -> Path:
    return Path(config.WEB_DATA_DIR) / "yolo_datasets"


def _tmp_root() -> Path:
    root = Path(config.IMPORT_TMP_DIR)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_id(value: str) -> bool:
    return bool(value) and all(ch.isalnum() or ch in "_-" for ch in value)


def _meta_path(dataset_id: str) -> Path:
    return _datasets_dir() / dataset_id / "meta.json"


def _write_meta(record: Dict[str, Any]) -> None:
    path = _meta_path(record["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_meta(dataset_id: str) -> Optional[Dict[str, Any]]:
    if not _safe_id(dataset_id):
        return None
    path = _meta_path(dataset_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or data.get("id") != dataset_id:
        return None
    return data


def _public(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": record["id"],
        "kind": "yolo",
        "name": record.get("name") or record["id"],
        "source_type": record.get("source_type") or "path",
        "source": record.get("source") or "",
        "root_path": record.get("root_path") or "",
        "yaml_path": record.get("yaml_path") or "",
        "image_extensions": record.get("image_extensions") or DEFAULT_IMAGE_EXTENSIONS,
        "created_at": record.get("created_at") or 0,
        "validated_at": record.get("validated_at") or 0,
        "eligible_images": int(record.get("eligible_images") or 0),
        "total_boxes": int(record.get("total_boxes") or 0),
        "total_label_files": int(record.get("total_label_files") or 0),
        "classes": list(record.get("classes") or []),
        "splits": [
            {
                "name": split.get("name", "default"),
                "eligible_images": int(split.get("eligible_images") or 0),
                "total_label_files": int(split.get("total_label_files") or 0),
                "total_boxes": int(split.get("total_boxes") or 0),
            }
            for split in (record.get("splits") or [])
        ],
    }


# ── inspection / discovery ────────────────────────────────────────────────


def _is_dataset_yaml(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in _YAML_SUFFIXES
        and path.stem.lower() in {"data", "dataset"}
    )


def _find_yaml_mapping(root: Path) -> Tuple[Path, Dict[str, Any]]:
    files = sorted(
        (child for child in root.iterdir() if _is_dataset_yaml(child)),
        key=lambda p: (
            0 if p.name.lower().startswith("data") else 1,
            p.name,
        ),
    )
    if not files:
        raise ValueError(
            f"No data.yaml found in '{root}'. Expected a YOLO dataset with data.yaml and images/labels folders."
        )
    parse_error = ""
    for file in files:
        try:
            data = load_yaml_mapping(file)
        except ValueError as exc:
            parse_error = str(exc)
            continue
        names = yaml_names(data)
        if not names:
            parse_error = (
                f"{file.name} must define a non-empty 'names' list or mapping."
            )
            continue
        return file, data
    raise ValueError(
        parse_error or f"{files[0].name} must define class names under 'names'."
    )


def _count_split(
    name: str, images_dir: Path, labels_dir: Path, exts: Tuple[str, ...]
) -> Dict[str, Any]:
    image_map: Dict[str, str] = {}
    try:
        for entry in os.scandir(images_dir):
            if entry.is_symlink():
                raise ValueError(
                    f"Dataset contains a symlink ({entry.name}), which is not allowed."
                )
            if entry.is_file() and Path(entry.name).suffix.lower() in exts:
                image_map[Path(entry.name).stem.lower()] = entry.name
    except OSError:
        image_map = {}
    total_label_files = 0
    eligible = 0
    boxes = 0
    try:
        entries = sorted(os.scandir(labels_dir), key=lambda e: e.name)
    except OSError:
        entries = []
    for entry in entries:
        if entry.is_symlink():
            raise ValueError(
                f"Dataset contains a symlink ({entry.name}), which is not allowed."
            )
        if not entry.is_file() or Path(entry.name).suffix.lower() != ".txt":
            continue
        total_label_files += 1
        try:
            lines = [
                line
                for line in Path(entry.path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except Exception:
            continue
        stem = Path(entry.name).stem.lower()
        if lines and stem in image_map:
            eligible += 1
            boxes += len(lines)
    return {
        "name": name,
        "images_folder": str(images_dir.resolve()),
        "labels_folder": str(labels_dir.resolve()),
        "eligible_images": eligible,
        "total_label_files": total_label_files,
        "total_boxes": boxes,
    }


def _split_name_for_dir(name: str) -> str:
    cleaned = str(name or "").strip().strip("/\\")
    return cleaned.replace("\\", "/").replace("/", "_") or "default"


def _discover_split_paths(
    root: Path, yaml_path: Path, yaml_data: Dict[str, Any]
) -> List[Tuple[str, Path, Path]]:
    pairs: List[Tuple[str, Path, Path]] = []
    seen: set[Tuple[str, str]] = set()

    def add(name: str, images_dir: Path, labels_dir: Path) -> None:
        if images_dir.is_symlink() or labels_dir.is_symlink():
            raise ValueError(
                "Dataset contains a symlinked images or labels folder, which is not allowed."
            )
        if not images_dir.is_dir() or not labels_dir.is_dir():
            return
        key = (str(images_dir.resolve()), str(labels_dir.resolve()))
        if key in seen:
            return
        seen.add(key)
        pairs.append((_split_name_for_dir(name), images_dir, labels_dir))

    # 1) <split>/images + <split>/labels (most common layout)
    try:
        children = sorted(
            (c for c in root.iterdir() if c.is_dir()), key=lambda p: p.name
        )
    except OSError:
        children = []
    for child in children:
        if child.is_symlink():
            continue
        add(child.name, child / "images", child / "labels")

    # 2) images/<split> + labels/<split>
    images_root = root / "images"
    labels_root = root / "labels"
    if images_root.is_dir() and labels_root.is_dir():
        try:
            for child in sorted(images_root.iterdir(), key=lambda p: p.name):
                if child.is_dir() and not child.is_symlink():
                    add(child.name, child, labels_root / child.name)
        except OSError:
            pass

    # 3) Explicit root-level images/ + labels/
    add("default", images_root, labels_root)

    # 4) Optional yaml train/val/test paths
    for key in ("train", "val", "valid", "test", "dev"):
        raw = yaml_data.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = (root / candidate).resolve()
        else:
            candidate = candidate.resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            continue
        if not candidate.is_dir():
            continue
        if (candidate / "images").is_dir() and (candidate / "labels").is_dir():
            add(key, candidate / "images", candidate / "labels")
        elif candidate.name == "images":
            sibling = candidate.parent / "labels"
            add(key, candidate, sibling)

    return pairs


def _inspect_candidate(
    root: Path, exts: Tuple[str, ...], exts_text: str
) -> Dict[str, Any]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Expected a folder: {root}")
    yaml_path, yaml_data = _find_yaml_mapping(root)
    classes = yaml_names(yaml_data)
    raw_pairs = _discover_split_paths(root, yaml_path, yaml_data)
    if not raw_pairs:
        raise ValueError(
            "YOLO dataset structure not found. Expected images/ + labels/ folders "
            "or split folders such as train/images + train/labels."
        )
    splits: List[Dict[str, Any]] = []
    for name, images_dir, labels_dir in raw_pairs:
        counted = _count_split(name, images_dir, labels_dir, exts)
        if counted["eligible_images"] > 0:
            splits.append(counted)
    if not splits:
        total_labels = sum(
            _count_split(name, images_dir, labels_dir, exts)["total_label_files"]
            for name, images_dir, labels_dir in raw_pairs
        )
        if total_labels == 0:
            raise ValueError(
                "No .txt label files found next to the dataset images. "
                "Expected YOLO labels under a labels/ folder."
            )
        raise ValueError(
            "No matching image + non-empty YOLO label pairs were found. "
            "Check the images/labels folder layout and image extensions."
        )
    # Prefer train first, then the rest in stable order.
    splits.sort(key=lambda item: (0 if item["name"] == "train" else 1, item["name"]))
    return {
        "_root": str(root),
        "yaml_path": str(yaml_path.resolve()),
        "splits": splits,
        "eligible_images": sum(s["eligible_images"] for s in splits),
        "total_boxes": sum(s["total_boxes"] for s in splits),
        "total_label_files": sum(s["total_label_files"] for s in splits),
        "classes": classes,
        "image_extensions": exts_text,
    }


def _has_direct_markers(directory: Path) -> bool:
    try:
        children = list(directory.iterdir())
    except OSError:
        return False
    for child in children:
        if _is_dataset_yaml(child):
            return True
    return (directory / "images").is_dir() or (directory / "labels").is_dir()


def inspect_yolo_dataset_root(
    root: Path | str, image_extensions: Any = DEFAULT_IMAGE_EXTENSIONS
) -> Dict[str, Any]:
    """Find and validate a YOLO dataset rooted at (or under) ``root``."""
    base = Path(root)
    exts = _normalize_extensions(image_extensions)
    exts_text = ",".join(exts)
    if not base.is_dir():
        raise ValueError(f"Expected a folder: {base}")

    if _has_direct_markers(base):
        return _inspect_candidate(base, exts, exts_text)

    # Archives may contain a single wrapping folder (or shallow nesting).
    found: List[Dict[str, Any]] = []
    errors: List[str] = []
    queue: List[Tuple[Path, int]] = [(base, 0)]
    while queue:
        current, depth = queue.pop(0)
        if depth >= _MAX_SEARCH_DEPTH:
            continue
        try:
            children = sorted(
                (
                    c
                    for c in current.iterdir()
                    if c.is_dir() and not c.is_symlink() and not c.name.startswith(".")
                ),
                key=lambda p: p.name,
            )
        except OSError:
            continue
        for child in children:
            if _has_direct_markers(child):
                try:
                    found.append(_inspect_candidate(child, exts, exts_text))
                except ValueError as exc:
                    errors.append(str(exc))
            else:
                queue.append((child, depth + 1))
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        roots = ", ".join(item["_root"] for item in found[:5])
        raise ValueError(
            f"Multiple possible YOLO dataset roots found: {roots}. "
            "Point to the specific dataset root."
        )
    if errors:
        raise ValueError(errors[0])
    raise ValueError(
        "No YOLO dataset structure found. Expected a folder containing data.yaml "
        "and images/labels folders."
    )


# ── safe archive extraction ───────────────────────────────────────────────


def _safe_member_parts(name: str) -> Optional[List[str]]:
    raw = (name or "").replace("\\", "/")
    if not raw or raw.startswith("/"):
        return None
    if len(raw) >= 2 and raw[1] == ":":
        return None
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None
    if len(parts) > _MAX_MEMBER_DEPTH:
        return None
    return parts


def _extract_zip(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > config.MAX_YOLO_ARCHIVE_ENTRIES:
            raise ValueError(
                f"Archive contains too many entries (max {config.MAX_YOLO_ARCHIVE_ENTRIES})."
            )
        total_declared = sum(max(0, info.file_size) for info in infos)
        if total_declared > config.MAX_YOLO_EXTRACTED_BYTES:
            raise ValueError(
                f"Extracted archive exceeds {config.MAX_YOLO_EXTRACTED_MB} MB limit."
            )
        total_written = 0
        for info in infos:
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError("Archive contains a symlink, which is not allowed.")
            if info.flag_bits & 0x1:
                raise ValueError("Password-protected archives are not supported.")
            parts = _safe_member_parts(info.filename)
            if not parts:
                raise ValueError(f"Unsafe path in archive: {info.filename!r}")
            target = dest.joinpath(*parts)
            if info.is_dir() or info.filename.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > config.MAX_YOLO_EXTRACTED_BYTES:
                        raise ValueError(
                            f"Extracted archive exceeds {config.MAX_YOLO_EXTRACTED_MB} MB limit."
                        )
                    dst.write(chunk)


def _extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        if len(members) > config.MAX_YOLO_ARCHIVE_ENTRIES:
            raise ValueError(
                f"Archive contains too many entries (max {config.MAX_YOLO_ARCHIVE_ENTRIES})."
            )
        total_declared = sum(max(0, m.size) for m in members if m.isreg())
        if total_declared > config.MAX_YOLO_EXTRACTED_BYTES:
            raise ValueError(
                f"Extracted archive exceeds {config.MAX_YOLO_EXTRACTED_MB} MB limit."
            )
        total_written = 0
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError("Archive contains a link, which is not allowed.")
            if not (member.isfile() or member.isdir()):
                raise ValueError("Archive contains unsupported special files.")
            parts = _safe_member_parts(member.name)
            if not parts:
                raise ValueError(f"Unsafe path in archive: {member.name!r}")
            target = dest.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > config.MAX_YOLO_EXTRACTED_BYTES:
                        raise ValueError(
                            f"Extracted archive exceeds {config.MAX_YOLO_EXTRACTED_MB} MB limit."
                        )
                    dst.write(chunk)


def _extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        if zipfile.is_zipfile(archive):
            _extract_zip(archive, dest)
            return
        if tarfile.is_tarfile(archive):
            _extract_tar(archive, dest)
            return
    except ValueError:
        raise
    except (zipfile.BadZipFile, tarfile.TarError, OSError, EOFError) as exc:
        raise ValueError(f"Corrupt archive: {exc}") from exc
    raise ValueError(
        "Unsupported or corrupt archive. Upload or link a .zip, .tar, .tar.gz, "
        ".tgz, .tar.bz2 or .tbz2 file."
    )


# ── registry ──────────────────────────────────────────────────────────────


def _build_record(
    dataset_id: str,
    *,
    name: str,
    source_type: str,
    source: str,
    staged: bool,
    root_path: str,
    descriptor: Dict[str, Any],
    created_at: Optional[float] = None,
) -> Dict[str, Any]:
    return {
        "id": dataset_id,
        "name": name,
        "source_type": source_type,
        "source": source,
        "staged": staged,
        "root_path": root_path,
        "yaml_path": descriptor["yaml_path"],
        "image_extensions": descriptor["image_extensions"],
        "created_at": created_at or time.time(),
        "validated_at": time.time(),
        "eligible_images": descriptor["eligible_images"],
        "total_boxes": descriptor["total_boxes"],
        "total_label_files": descriptor["total_label_files"],
        "classes": descriptor["classes"],
        "splits": descriptor["splits"],
    }


def _register_path_dataset(
    root: Path,
    descriptor: Dict[str, Any],
    *,
    source_type: str,
    source: str,
    extensions_text: str,
    name: str,
) -> Dict[str, Any]:
    datasets_dir = _datasets_dir()
    if datasets_dir.is_dir():
        for folder in sorted(datasets_dir.iterdir()):
            if not folder.is_dir():
                continue
            existing = _read_meta(folder.name)
            if not existing or existing.get("staged"):
                continue
            if (
                Path(str(existing.get("root_path") or "")).resolve()
                == Path(descriptor["_root"]).resolve()
                and existing.get("image_extensions") == extensions_text
            ):
                refreshed = _build_record(
                    existing["id"],
                    name=existing.get("name") or name,
                    source_type=source_type,
                    source=source,
                    staged=False,
                    root_path=descriptor["_root"],
                    descriptor=descriptor,
                    created_at=existing.get("created_at"),
                )
                _write_meta(refreshed)
                return refreshed
    dataset_id = uuid.uuid4().hex[:12]
    record = _build_record(
        dataset_id,
        name=name,
        source_type=source_type,
        source=source,
        staged=False,
        root_path=descriptor["_root"],
        descriptor=descriptor,
    )
    _write_meta(record)
    return record


def _stage_extracted_dataset(
    temp_extract: Path,
    descriptor: Dict[str, Any],
    *,
    source_type: str,
    source: str,
    name: str,
) -> Dict[str, Any]:
    dataset_id = uuid.uuid4().hex[:12]
    dataset_dir = _datasets_dir() / dataset_id
    files_dir = dataset_dir / "files"
    dataset_dir.mkdir(parents=True, exist_ok=False)
    try:
        source_root = Path(descriptor["_root"])
        if source_root.resolve() == temp_extract.resolve():
            # Move extracted entries into files_dir while leaving the temp
            # directory itself available for TemporaryDirectory cleanup.
            files_dir.mkdir(parents=True, exist_ok=True)
            for child in sorted(temp_extract.iterdir()):
                shutil.move(str(child), str(files_dir / child.name))
        else:
            shutil.move(str(source_root), str(files_dir))
        # Re-inspect staged location so stored paths point to managed storage.
        staged_descriptor = _inspect_candidate(
            files_dir,
            _normalize_extensions(descriptor["image_extensions"]),
            descriptor["image_extensions"],
        )
        record = _build_record(
            dataset_id,
            name=name,
            source_type=source_type,
            source=source,
            staged=True,
            root_path=staged_descriptor["_root"],
            descriptor=staged_descriptor,
        )
        _write_meta(record)
        return record
    except Exception:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise


def _import_archive_file(
    archive_path: Path,
    *,
    source_type: str,
    source: str,
    name: str,
    image_extensions: Any,
) -> Dict[str, Any]:
    exts_text = _extensions_text(image_extensions)
    with tempfile.TemporaryDirectory(dir=str(_tmp_root())) as tmp:
        temp_extract = Path(tmp) / "extract"
        _extract_archive(archive_path, temp_extract)
        descriptor = inspect_yolo_dataset_root(temp_extract, exts_text)
        return _stage_extracted_dataset(
            temp_extract,
            descriptor,
            source_type=source_type,
            source=source,
            name=name,
        )


def import_yolo_source(
    source: str,
    *,
    source_type: str = "auto",
    provider: str = "auto",
    image_extensions: Any = DEFAULT_IMAGE_EXTENSIONS,
) -> Dict[str, Any]:
    raw = (source or "").strip()
    if not raw:
        raise ValueError("Provide a server dataset path or archive URL.")
    selected = (provider or "auto").lower()
    kind = (source_type or "auto").lower()
    if selected in {"path", "url"}:
        effective = selected
    elif kind in {"path", "url"}:
        effective = kind
    else:
        effective = "url" if raw.lower().startswith(("http://", "https://")) else "path"
    exts_text = _extensions_text(image_extensions)

    if effective == "path":
        resolved = paths.resolve_allowed_path(raw, expect="any")
        if resolved.is_dir():
            descriptor = inspect_yolo_dataset_root(resolved, exts_text)
            record = _register_path_dataset(
                resolved,
                descriptor,
                source_type="path",
                source=str(resolved),
                extensions_text=exts_text,
                name=resolved.name or "dataset",
            )
            return _public(record)
        if not resolved.is_file():
            raise ValueError("Server dataset path must be a folder or an archive file.")
        archive_name = resolved.name
        record = _import_archive_file(
            resolved,
            source_type="archive",
            source=str(resolved),
            name=Path(archive_name).stem or "dataset",
            image_extensions=exts_text,
        )
        return _public(record)

    if effective == "url":
        dataset_import._validate_url(raw)
        with tempfile.TemporaryDirectory(dir=str(_tmp_root())) as tmp:
            archive_path = Path(tmp) / "dataset.archive"
            final_url, _ctype = dataset_import._download_to_path(
                raw, archive_path, config.MAX_YOLO_DATASET_BYTES
            )
            label = Path(str(raw.split("?", 1)[0]).rstrip("/").split("/")[-1]).name
            label = Path(label).stem or "dataset"
            record = _import_archive_file(
                archive_path,
                source_type="url",
                source=final_url,
                name=label,
                image_extensions=exts_text,
            )
            return _public(record)

    raise ValueError("provider must be 'auto', 'path', or 'url'.")


async def import_yolo_archive_upload(
    upload: Any, image_extensions: Any = DEFAULT_IMAGE_EXTENSIONS
) -> Dict[str, Any]:
    filename = getattr(upload, "filename", "") or "dataset.zip"
    exts_text = _extensions_text(image_extensions)
    with tempfile.TemporaryDirectory(dir=str(_tmp_root())) as tmp:
        archive_path = Path(tmp) / "upload.archive"
        total = 0
        with archive_path.open("wb") as fh:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > config.MAX_YOLO_DATASET_BYTES:
                    raise ValueError(
                        f"Archive exceeds {config.MAX_YOLO_DATASET_MB} MB limit."
                    )
                fh.write(chunk)
        if total == 0:
            raise ValueError("Uploaded archive is empty.")
        record = await asyncio.to_thread(
            _import_archive_file,
            archive_path,
            source_type="archive",
            source=filename,
            name=Path(filename).stem or "dataset",
            image_extensions=exts_text,
        )
        return _public(record)


def _record_root(record: Dict[str, Any]) -> Path:
    if not _safe_id(str(record.get("id") or "")):
        raise ValueError("Invalid dataset id.")
    if record.get("staged"):
        dataset_dir = (_datasets_dir() / record["id"]).resolve()
        root = Path(str(record.get("root_path") or "")).resolve()
        try:
            root.relative_to(dataset_dir)
        except ValueError:
            raise ValueError("Staged dataset path is invalid.")
        if not root.is_dir():
            raise ValueError("Staged dataset files are missing.")
        return root
    resolved = paths.resolve_allowed_path(
        str(record.get("root_path") or ""), expect="dir"
    )
    return resolved


def _load_and_validate(
    dataset_id: str, image_extensions: Optional[str] = None
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    record = _read_meta(dataset_id)
    if record is None:
        raise ValueError("Dataset not found. Re-import or choose another dataset.")
    root = _record_root(record)
    exts_text = _extensions_text(image_extensions or record.get("image_extensions"))
    descriptor = inspect_yolo_dataset_root(root, exts_text)
    updated = _build_record(
        record["id"],
        name=record.get("name") or record["id"],
        source_type=record.get("source_type") or "path",
        source=record.get("source") or "",
        staged=bool(record.get("staged")),
        root_path=descriptor["_root"],
        descriptor=descriptor,
        created_at=record.get("created_at"),
    )
    _write_meta(updated)
    return updated, descriptor


def get_yolo_dataset(dataset_id: str) -> Dict[str, Any]:
    record, _descriptor = _load_and_validate(dataset_id)
    return _public(record)


def list_yolo_datasets() -> List[Dict[str, Any]]:
    root = _datasets_dir()
    if not root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        record = _read_meta(folder.name)
        if record:
            items.append(_public(record))
    items.sort(key=lambda item: item.get("created_at") or 0, reverse=True)
    return items


def delete_yolo_dataset(dataset_id: str) -> None:
    if _read_meta(dataset_id) is None:
        raise ValueError("Dataset not found.")
    shutil.rmtree(_datasets_dir() / dataset_id, ignore_errors=False)


def _resolve_descriptor(
    descriptor: Dict[str, Any],
    *,
    dataset_id: str,
    dataset_name: str,
    source_type: str,
    split: str,
) -> Dict[str, Any]:
    splits = list(descriptor["splits"])
    requested = (split or "all").strip()
    if requested and requested.lower() != "all":
        selected = [item for item in splits if item["name"] == requested]
        if not selected:
            available = ", ".join(item["name"] for item in splits)
            raise ValueError(
                f"Split '{requested}' was not found in this dataset. Available: {available}."
            )
    else:
        selected = splits
    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "source_type": source_type,
        "root_path": descriptor["_root"],
        "yaml_path": descriptor["yaml_path"],
        "image_extensions": descriptor["image_extensions"],
        "classes": descriptor["classes"],
        "splits": selected,
        "all_splits": splits,
        "eligible_images": sum(item["eligible_images"] for item in selected),
        "total_boxes": sum(item["total_boxes"] for item in selected),
        "total_label_files": sum(item["total_label_files"] for item in selected),
    }


def resolve_reclass_dataset(
    dataset_id: str,
    split: str = "all",
    image_extensions: Optional[str] = None,
) -> Dict[str, Any]:
    """Revalidate a managed dataset and resolve the splits selected for a run."""
    record, descriptor = _load_and_validate(dataset_id, image_extensions)
    return _resolve_descriptor(
        descriptor,
        dataset_id=record["id"],
        dataset_name=record.get("name") or record["id"],
        source_type=record.get("source_type") or "path",
        split=split,
    )


def resolve_reclass_folder(
    folder_path: str,
    split: str = "all",
    image_extensions: Any = DEFAULT_IMAGE_EXTENSIONS,
) -> Dict[str, Any]:
    """Validate a transient server YOLO folder without registering it."""
    root = paths.resolve_allowed_path(folder_path, expect="dir")
    exts_text = _extensions_text(image_extensions)
    descriptor = inspect_yolo_dataset_root(root, exts_text)
    return _resolve_descriptor(
        descriptor,
        dataset_id="",
        dataset_name=Path(descriptor["_root"]).name or "dataset",
        source_type="path",
        split=split,
    )
