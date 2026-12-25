"""Small server-side store for datasets selected in the browser."""
import json
import time
import uuid
from pathlib import Path
from core.common.data_formats import SUPPORTED_DATASET_EXTENSIONS

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RETENTION_SECONDS = 30 * 24 * 60 * 60
ALLOWED_EXTENSIONS = SUPPORTED_DATASET_EXTENSIONS


def _id(value):
    try:
        return uuid.UUID(hex=str(value)).hex
    except (ValueError, AttributeError, TypeError):
        return None


def _meta_path(dataset_id):
    return UPLOAD_DIR / f"{dataset_id}.meta.json"


def cleanup_expired(now=None):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = (now or time.time()) - RETENTION_SECONDS
    for metadata_path in UPLOAD_DIR.glob("*.meta.json"):
        try:
            if metadata_path.stat().st_mtime < cutoff:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                dataset_id = _id(metadata.get("id"))
                if dataset_id:
                    for extension in ALLOWED_EXTENSIONS:
                        (UPLOAD_DIR / f"{dataset_id}{extension}").unlink(missing_ok=True)
                metadata_path.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            continue


def save_upload(uploaded, extension, paradigm="supervised"):
    cleanup_expired()
    dataset_id = uuid.uuid4().hex
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    data_path = UPLOAD_DIR / f"{dataset_id}{extension}"
    metadata_path = _meta_path(dataset_id)
    uploaded.save(data_path)
    metadata = {"id": dataset_id, "filename": Path(uploaded.filename or "dataset").name, "extension": extension, "paradigm": paradigm, "created_at": int(time.time())}
    try:
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    except OSError:
        data_path.unlink(missing_ok=True)
        raise
    return dataset_id


def get_dataset(dataset_id, paradigm=None):
    normalized = _id(dataset_id)
    if not normalized:
        return None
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
        path = (UPLOAD_DIR / f"{normalized}{extension}").resolve()
        if path.parent != UPLOAD_DIR.resolve() or not path.is_file():
            return None
        if metadata_path.stat().st_mtime < time.time() - RETENTION_SECONDS:
            remove_dataset(normalized)
            return None
        return path, metadata
    except (OSError, ValueError, TypeError):
        return None


def remove_dataset(dataset_id):
    normalized = _id(dataset_id)
    if not normalized:
        return
    for extension in ALLOWED_EXTENSIONS:
        (UPLOAD_DIR / f"{normalized}{extension}").unlink(missing_ok=True)
    _meta_path(normalized).unlink(missing_ok=True)
