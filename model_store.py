"""Bounded process-local storage for MLBench-trained trusted model artifacts."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import os
import pickle
import threading
import time
import uuid


def _limit(name, default, minimum=1, maximum=None):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    value = max(minimum, value)
    return min(value, maximum) if maximum is not None else value


MODEL_TTL_SECONDS = _limit("MLBENCH_MODEL_TTL_SECONDS", 12 * 60 * 60, maximum=30 * 24 * 60 * 60)
MAX_MODELS = _limit("MLBENCH_MAX_MODELS", 20, maximum=100)
MAX_MODELS_PER_SESSION = _limit("MLBENCH_MAX_MODELS_PER_SESSION", 5, maximum=MAX_MODELS)
MAX_TOTAL_ARTIFACT_BYTES = _limit("MLBENCH_MAX_MODEL_STORAGE_BYTES", 96 * 1024 * 1024, maximum=128 * 1024 * 1024)
MAX_ARTIFACT_BYTES = _limit("MLBENCH_MAX_MODEL_ARTIFACT_BYTES", 24 * 1024 * 1024, maximum=min(32 * 1024 * 1024, MAX_TOTAL_ARTIFACT_BYTES))

_LOCK = threading.RLock()
_STORE: OrderedDict[str, dict] = OrderedDict()
_STORE_BYTES = 0


class ModelStoreError(ValueError):
    """A model could not be safely retained within configured limits."""


class _LimitedBytesIO(BytesIO):
    def write(self, value):
        end = max(self.tell() + len(value), self.getbuffer().nbytes)
        if end > MAX_ARTIFACT_BYTES:
            raise ModelStoreError(
                f"Serialized model exceeds the {MAX_ARTIFACT_BYTES:,}-byte artifact limit."
            )
        return super().write(value)


def _cleanup(now=None):
    global _STORE_BYTES
    current = time.monotonic() if now is None else now
    expired = [
        model_id for model_id, item in _STORE.items()
        if current - item["created_monotonic"] >= MODEL_TTL_SECONDS
    ]
    for model_id in expired:
        item = _STORE.pop(model_id)
        _STORE_BYTES -= item["artifact_bytes"]


def _metadata_copy(metadata):
    return json.loads(json.dumps(metadata, ensure_ascii=False, allow_nan=False))


def save(owner, estimator, metadata, quota=None):
    global _STORE_BYTES
    if not isinstance(owner, str) or not owner:
        raise ModelStoreError("A valid session scope is required to retain a model.")
    clean_metadata = _metadata_copy(metadata)
    sink = _LimitedBytesIO()
    try:
        pickle.Pickler(sink, protocol=5).dump(estimator)
    except ModelStoreError:
        raise
    except Exception as exc:
        raise ModelStoreError(f"The fitted pipeline could not be serialized safely: {exc}") from exc
    artifact = sink.getvalue()
    size = len(artifact)
    with _LOCK:
        _cleanup()
        owned = sum(1 for item in _STORE.values() if item["owner"] == owner)
        owned_bytes = sum(item["artifact_bytes"] for item in _STORE.values() if item["owner"] == owner)
        if quota and (owned >= quota["models"] or owned_bytes + size > quota["artifact_bytes"]):
            raise ModelStoreError("Account model quota reached. Delete a retained model or ask an administrator to adjust the quota.")
        if owned >= MAX_MODELS_PER_SESSION:
            raise ModelStoreError(
                f"A browser session can retain at most {MAX_MODELS_PER_SESSION} models. Delete one before training another."
            )
        if len(_STORE) >= MAX_MODELS or _STORE_BYTES + size > MAX_TOTAL_ARTIFACT_BYTES:
            raise ModelStoreError(
                "The server's bounded model storage is full. Delete an existing model or wait for an artifact to expire."
            )
        model_id = uuid.uuid4().hex
        created = datetime.now(timezone.utc)
        stored_metadata = {
            **clean_metadata,
            "model_id": model_id,
            "created_at": created.isoformat(),
            "expires_at": (created + timedelta(seconds=MODEL_TTL_SECONDS)).isoformat(),
            "artifact_format": "trusted Python pickle (protocol 5)",
            "artifact_size_bytes": size,
        }
        _STORE[model_id] = {
            "owner": owner,
            "metadata": stored_metadata,
            "artifact": artifact,
            "artifact_bytes": size,
            "created_monotonic": time.monotonic(),
        }
        _STORE_BYTES += size
    return _metadata_copy(stored_metadata)


def list_models(owner):
    with _LOCK:
        _cleanup()
        return [
            _metadata_copy(item["metadata"])
            for item in _STORE.values() if item["owner"] == owner
        ]


def get(owner, model_id):
    with _LOCK:
        _cleanup()
        item = _STORE.get(str(model_id))
        if item is None or item["owner"] != owner:
            return None
        return _metadata_copy(item["metadata"]), item["artifact"]


def update(owner, model_id, *, name=None, description=None):
    with _LOCK:
        _cleanup()
        item = _STORE.get(str(model_id))
        if item is None or item["owner"] != owner:
            return None
        if name is not None:
            item["metadata"]["name"] = name
        if description is not None:
            item["metadata"]["description"] = description
        item["metadata"]["modified_at"] = datetime.now(timezone.utc).isoformat()
        return _metadata_copy(item["metadata"])


def delete(owner, model_id):
    global _STORE_BYTES
    with _LOCK:
        _cleanup()
        item = _STORE.get(str(model_id))
        if item is None or item["owner"] != owner:
            return False
        _STORE_BYTES -= item["artifact_bytes"]
        del _STORE[str(model_id)]
        return True


def load_trusted(owner, model_id):
    item = get(owner, model_id)
    if item is None:
        return None
    metadata, artifact = item
    try:
        estimator = pickle.loads(artifact)
    except Exception:
        delete(owner, model_id)
        raise ModelStoreError("The retained model artifact is corrupt and has been removed.")
    return metadata, estimator


def clear():
    global _STORE_BYTES
    with _LOCK:
        _STORE.clear()
        _STORE_BYTES = 0


def stats():
    with _LOCK:
        _cleanup()
        return {"models": len(_STORE), "artifact_bytes": _STORE_BYTES}
