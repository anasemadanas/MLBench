"""Bounded in-memory storage for exact benchmark report snapshots."""

from __future__ import annotations

from collections import OrderedDict
import json
import threading
import time
import uuid


_TTL_SECONDS = 2 * 60 * 60
_MAX_REPORTS = 32
_MAX_REPORT_BYTES = 24 * 1024 * 1024
_MAX_STORE_BYTES = 96 * 1024 * 1024
_STORE: OrderedDict[str, tuple[float, str, int]] = OrderedDict()
_STORE_BYTES = 0
_LOCK = threading.RLock()


class ReportTooLargeError(ValueError):
    """Raised when a report snapshot exceeds the configured size limits."""


def _cleanup(now=None):
    global _STORE_BYTES
    cutoff = (time.time() if now is None else now) - _TTL_SECONDS
    expired = [key for key, item in _STORE.items() if item[0] < cutoff]
    for key in expired:
        size = _STORE.pop(key)[2]
        _STORE_BYTES -= size


def save(report, owner=None):
    global _STORE_BYTES
    if not isinstance(report, dict):
        raise ValueError("Report data must be a JSON object.")
    try:
        serialized = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        size = len(serialized.encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Report data must contain only finite JSON-compatible values.") from exc
    if size > _MAX_REPORT_BYTES:
        raise ReportTooLargeError(
            f"Report data is {size} bytes; the per-report limit is {_MAX_REPORT_BYTES} bytes."
        )
    if size > _MAX_STORE_BYTES:
        raise ReportTooLargeError("Report data exceeds the available report storage limit.")

    report_id = uuid.uuid4().hex
    with _LOCK:
        _cleanup()
        while _STORE and (
            len(_STORE) >= _MAX_REPORTS or _STORE_BYTES + size > _MAX_STORE_BYTES
        ):
            _, removed = _STORE.popitem(last=False)
            removed_size = removed[2]
            _STORE_BYTES -= removed_size
        _STORE[report_id] = (time.time(), serialized, size, owner)
        _STORE_BYTES += size
    return report_id


def get(report_id, owner=None):
    with _LOCK:
        _cleanup()
        item = _STORE.get(str(report_id))
        if item is None or (owner is not None and item[3] != owner):
            return None
        try:
            return json.loads(item[1])
        except json.JSONDecodeError:
            return None


def clear():
    global _STORE_BYTES
    with _LOCK:
        _STORE.clear()
        _STORE_BYTES = 0
