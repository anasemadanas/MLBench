"""Small, bounded server-side store for datasets selected in the browser."""
import copy
import hashlib
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from core.common.data_formats import SUPPORTED_DATASET_EXTENSIONS

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"


def _environment_limit(name, default):
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


RETENTION_SECONDS = _environment_limit("MLBENCH_UPLOAD_TTL_SECONDS", 30 * 24 * 60 * 60)
MAX_UPLOAD_BYTES = _environment_limit("MLBENCH_MAX_UPLOAD_BYTES", 100 * 1024 * 1024)
MAX_REQUEST_BYTES = max(1, _environment_limit("MLBENCH_MAX_REQUEST_BYTES", 100 * 1024 * 1024))
MAX_STORAGE_BYTES = _environment_limit("MLBENCH_MAX_UPLOAD_STORAGE_BYTES", 512 * 1024 * 1024)
MAX_DATASETS = _environment_limit("MLBENCH_MAX_STORED_DATASETS", 100)
PARSED_CACHE_MAX_BYTES = _environment_limit("MLBENCH_PARSED_CACHE_BYTES", 64 * 1024 * 1024)
PARSED_CACHE_TTL_SECONDS = _environment_limit("MLBENCH_PARSED_CACHE_TTL_SECONDS", 10 * 60)
ALLOWED_EXTENSIONS = SUPPORTED_DATASET_EXTENSIONS
_STORE_LOCK = threading.RLock()
_CACHE_LOCK = threading.RLock()
_PARSED_CACHE = OrderedDict()
_PARSED_CACHE_BYTES = 0


def store_lock():
    """Serialize job admission against dataset deletion and capacity checks."""
    return _STORE_LOCK


def _id(value):
    try:
        return uuid.UUID(hex=str(value)).hex
    except (ValueError, AttributeError, TypeError):
        return None


def _meta_path(dataset_id):
    return UPLOAD_DIR / f"{dataset_id}.meta.json"


def cleanup_expired(now=None):
    with _STORE_LOCK:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        cutoff = (time.time() if now is None else now) - RETENTION_SECONDS
        root = UPLOAD_DIR.resolve()
        for metadata_path in UPLOAD_DIR.glob("*.meta.json"):
            try:
                if metadata_path.resolve().parent != root or metadata_path.stat().st_mtime >= cutoff:
                    continue
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                dataset_id = _id(metadata.get("id"))
                if not dataset_id or metadata_path.name != f"{dataset_id}.meta.json" or _is_protected(dataset_id):
                    continue
                for extension in ALLOWED_EXTENSIONS:
                    data_path = UPLOAD_DIR / f"{dataset_id}{extension}"
                    if data_path.resolve().parent == root:
                        data_path.unlink(missing_ok=True)
                metadata_path.unlink(missing_ok=True)
                _remove_cached_dataset(dataset_id)
            except (OSError, ValueError, TypeError):
                continue


def _uploaded_size(uploaded):
    stream = getattr(uploaded, "stream", None)
    if stream is not None and callable(getattr(stream, "tell", None)) and callable(getattr(stream, "seek", None)):
        try:
            position = stream.tell()
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(position)
            return int(size)
        except (OSError, ValueError):
            pass
    content_length = getattr(uploaded, "content_length", None)
    return int(content_length or 0)


def _stored_usage():
    total_bytes = 0
    total_datasets = 0
    physical_files = set()
    for metadata_path in UPLOAD_DIR.glob("*.meta.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            dataset_id = _id(metadata.get("id"))
            extension = metadata.get("extension")
            if not dataset_id or extension not in ALLOWED_EXTENSIONS:
                continue
            data_path = UPLOAD_DIR / f"{dataset_id}{extension}"
            if data_path.is_file():
                stat = data_path.stat()
                identity = (stat.st_dev, stat.st_ino) if getattr(stat, "st_ino", 0) else str(data_path.resolve())
                if identity not in physical_files:
                    total_bytes += stat.st_size
                    physical_files.add(identity)
                total_bytes += metadata_path.stat().st_size
                total_datasets += 1
        except (OSError, ValueError, TypeError):
            continue
    return total_bytes, total_datasets


def list_datasets(owner=None, protected_ids=(), now=None):
    """Return owned dataset metadata and physical usage without exposing file paths."""
    cleanup_expired(now)
    protected = set(protected_ids)
    items = []
    with _STORE_LOCK:
        for metadata_path in UPLOAD_DIR.glob("*.meta.json"):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                dataset_id = _id(metadata.get("id"))
                extension = metadata.get("extension")
                if not dataset_id or metadata_path.name != f"{dataset_id}.meta.json" or extension not in ALLOWED_EXTENSIONS:
                    continue
                if owner is not None and metadata.get("owner") != owner:
                    continue
                path = UPLOAD_DIR / f"{dataset_id}{extension}"
                if not path.is_file():
                    continue
                items.append({"dataset_id": dataset_id, "filename": metadata.get("filename", "dataset"),
                              "paradigm": metadata.get("paradigm", "supervised"),
                              "created_at": metadata.get("created_at"), "size_bytes": path.stat().st_size,
                              "protected": dataset_id in protected})
            except (OSError, ValueError, TypeError):
                continue
    return items


def _is_protected(dataset_id):
    try:
        from core import background_jobs
        return dataset_id in background_jobs.referenced_dataset_ids()
    except (ImportError, AttributeError):
        return False


def save_upload(uploaded, extension, paradigm="supervised", owner=None, quota=None):
    with _STORE_LOCK:
        cleanup_expired()
        incoming_bytes = _uploaded_size(uploaded)
        if MAX_UPLOAD_BYTES and incoming_bytes > MAX_UPLOAD_BYTES:
            raise ValueError(f"Dataset exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.")
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        used_bytes, dataset_count = _stored_usage()
        if owner is not None and quota:
            owned_count = owned_bytes = 0
            for candidate in UPLOAD_DIR.glob("*.meta.json"):
                try:
                    item = json.loads(candidate.read_text(encoding="utf-8"))
                    if item.get("owner") == owner:
                        owned_count += 1
                        owned_bytes += (UPLOAD_DIR / f"{item['id']}{item['extension']}").stat().st_size
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            if owned_count >= quota["datasets"] or owned_bytes + incoming_bytes > quota["dataset_bytes"]:
                raise ValueError("Dataset quota reached. Open Dataset Manager to reuse an existing dataset or delete an eligible upload, then try again.")
        if MAX_DATASETS and dataset_count >= MAX_DATASETS:
            raise ValueError(f"Dataset storage is limited to {MAX_DATASETS} saved datasets. Open Dataset Manager and remove unused datasets you own; if shared storage remains full, contact the administrator.")
        dataset_id = uuid.uuid4().hex
        data_path = UPLOAD_DIR / f"{dataset_id}{extension}"
        metadata_path = _meta_path(dataset_id)
        try:
            stream = getattr(uploaded, "stream", None)
            digest = None
            if stream is not None and callable(getattr(stream, "tell", None)) and callable(getattr(stream, "seek", None)):
                try:
                    position = stream.tell()
                    stream.seek(0)
                    hasher = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        hasher.update(chunk)
                    stream.seek(position)
                    digest = hasher.hexdigest()
                except (OSError, ValueError):
                    digest = None
            linked = False
            if digest:
                for candidate_meta in UPLOAD_DIR.glob("*.meta.json"):
                    try:
                        candidate = json.loads(candidate_meta.read_text(encoding="utf-8"))
                        if candidate.get("sha256") != digest or candidate.get("extension") != extension:
                            continue
                        candidate_id = _id(candidate.get("id"))
                        if not candidate_id or candidate_meta.name != f"{candidate_id}.meta.json":
                            continue
                        candidate_path = UPLOAD_DIR / f"{candidate_id}{extension}"
                        if candidate_path.resolve().parent == UPLOAD_DIR.resolve() and candidate_path.is_file():
                            os.link(candidate_path, data_path)
                            linked = True
                            break
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
            if not linked:
                uploaded.save(data_path)
            actual_bytes = data_path.stat().st_size
            if MAX_UPLOAD_BYTES and actual_bytes > MAX_UPLOAD_BYTES:
                raise ValueError(f"Dataset exceeds the {MAX_UPLOAD_BYTES}-byte upload limit.")
            if owner is not None and quota and owned_bytes + actual_bytes > quota["dataset_bytes"]:
                raise ValueError("Dataset storage quota reached. Open Dataset Manager to reuse an existing dataset or delete an eligible upload, then try again.")
            if MAX_STORAGE_BYTES and used_bytes + (0 if linked else actual_bytes) > MAX_STORAGE_BYTES:
                raise ValueError(f"Dataset storage is limited to {MAX_STORAGE_BYTES} bytes. Open Dataset Manager and remove unused datasets you own; if shared storage remains full, contact the administrator.")
            metadata = {"id": dataset_id, "filename": Path(uploaded.filename or "dataset").name, "extension": extension, "paradigm": paradigm, "created_at": int(time.time()), "owner": owner}
            if digest:
                metadata["sha256"] = digest
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            if MAX_STORAGE_BYTES:
                stored_bytes, _ = _stored_usage()
                if stored_bytes > MAX_STORAGE_BYTES:
                    raise ValueError(f"Dataset storage is limited to {MAX_STORAGE_BYTES} bytes. Open Dataset Manager and remove unused datasets you own; if shared storage remains full, contact the administrator.")
        except Exception:
            data_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            raise
        return dataset_id


def get_dataset(dataset_id, paradigm=None, owner=None):
    normalized = _id(dataset_id)
    if not normalized:
        return None
    with _STORE_LOCK:
        metadata_path = _meta_path(normalized)
        if not metadata_path.is_file():
            return None
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            extension = metadata.get("extension")
            if metadata.get("id") != normalized or extension not in ALLOWED_EXTENSIONS:
                return None
            stored_paradigm = metadata.get("paradigm", "supervised")
            if paradigm is not None and stored_paradigm != paradigm:
                return None
            if owner is not None and metadata.get("owner") != owner:
                return None
            path = (UPLOAD_DIR / f"{normalized}{extension}").resolve()
            if path.parent != UPLOAD_DIR.resolve() or not path.is_file():
                return None
            if metadata_path.stat().st_mtime < time.time() - RETENTION_SECONDS:
                if _is_protected(normalized):
                    return path, metadata
                remove_dataset(normalized)
                return None
            return path, metadata
        except (OSError, ValueError, TypeError):
            return None


def remove_dataset(dataset_id, owner=None, protected_ids=()):
    normalized = _id(dataset_id)
    if not normalized:
        return
    with _STORE_LOCK:
        metadata_path = _meta_path(normalized)
        if not metadata_path.is_file():
            return False
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return False
        if metadata.get("id") != normalized or (owner is not None and metadata.get("owner") != owner):
            return False
        if normalized in set(protected_ids) or _is_protected(normalized):
            raise ValueError("This dataset is used by a queued or running job. Cancel and wait for that job to finish before deleting it.")
        for extension in ALLOWED_EXTENSIONS:
            (UPLOAD_DIR / f"{normalized}{extension}").unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        _remove_cached_dataset(normalized)
        return True


def _remove_cached_dataset(dataset_id):
    global _PARSED_CACHE_BYTES
    with _CACHE_LOCK:
        for key in [key for key in _PARSED_CACHE if key[0] == dataset_id]:
            _, _, size, _ = _PARSED_CACHE.pop(key)
            _PARSED_CACHE_BYTES -= size


def _purge_parsed_cache(now):
    global _PARSED_CACHE_BYTES
    expired = [
        key for key, (_, _, _, created_at) in _PARSED_CACHE.items()
        if now - created_at >= PARSED_CACHE_TTL_SECONDS
    ]
    for key in expired:
        _, _, size, _ = _PARSED_CACHE.pop(key)
        _PARSED_CACHE_BYTES -= size


def _isolated_frame_copy(frame):
    isolated = frame.copy(deep=True)
    for column in frame.columns:
        if pd.api.types.is_object_dtype(frame[column].dtype):
            isolated[column] = [copy.deepcopy(value) for value in frame[column].array]
    return isolated


def get_cached_frame(dataset_id, paradigm, path):
    global _PARSED_CACHE_BYTES
    if not PARSED_CACHE_MAX_BYTES or not PARSED_CACHE_TTL_SECONDS:
        return None
    try:
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        return None
    key = (dataset_id, paradigm)
    with _CACHE_LOCK:
        _purge_parsed_cache(time.monotonic())
        entry = _PARSED_CACHE.get(key)
        if entry is None:
            return None
        cached_signature, frame, size, _ = entry
        if cached_signature != signature:
            _PARSED_CACHE.pop(key)
            _PARSED_CACHE_BYTES -= size
            return None
        _PARSED_CACHE.move_to_end(key)
        try:
            return _isolated_frame_copy(frame)
        except Exception:
            _PARSED_CACHE.pop(key)
            _PARSED_CACHE_BYTES -= size
            return None


def cache_frame(dataset_id, paradigm, path, frame):
    global _PARSED_CACHE_BYTES
    if not PARSED_CACHE_MAX_BYTES or not PARSED_CACHE_TTL_SECONDS:
        return False
    try:
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        size = int(frame.memory_usage(index=True, deep=True).sum())
        if size <= 0 or size > PARSED_CACHE_MAX_BYTES:
            return False
        snapshot = _isolated_frame_copy(frame)
    except Exception:
        return False
    key = (dataset_id, paradigm)
    with _CACHE_LOCK:
        _purge_parsed_cache(time.monotonic())
        old = _PARSED_CACHE.pop(key, None)
        if old is not None:
            _PARSED_CACHE_BYTES -= old[2]
        while _PARSED_CACHE and _PARSED_CACHE_BYTES + size > PARSED_CACHE_MAX_BYTES:
            _, (_, _, removed_size, _) = _PARSED_CACHE.popitem(last=False)
            _PARSED_CACHE_BYTES -= removed_size
        _PARSED_CACHE[key] = (signature, snapshot, size, time.monotonic())
        _PARSED_CACHE_BYTES += size
    return True


def clear_parsed_cache():
    global _PARSED_CACHE_BYTES
    with _CACHE_LOCK:
        _PARSED_CACHE.clear()
        _PARSED_CACHE_BYTES = 0


def parsed_cache_info():
    with _CACHE_LOCK:
        _purge_parsed_cache(time.monotonic())
        return {"entries": len(_PARSED_CACHE), "bytes": _PARSED_CACHE_BYTES,
                "max_bytes": PARSED_CACHE_MAX_BYTES}
