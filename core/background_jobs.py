"""Bounded, process-local background jobs with owner-scoped results."""
import hashlib
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar

from core.common.resource_limits import MAX_CONCURRENT_BENCHMARKS
from core.common.json_safety import json_safe_value

def _env_int(name, default, minimum, maximum):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(maximum, max(minimum, value))


MAX_QUEUED = _env_int("MLBENCH_MAX_QUEUED_JOBS", 8, 1, 32)
MAX_JOBS = _env_int("MLBENCH_MAX_RETAINED_JOBS", 128, 16, 256)
MAX_RESULT_BYTES = 8 * 1024 * 1024
MAX_TOTAL_RESULT_BYTES = 64 * 1024 * 1024
RETENTION_SECONDS = _env_int("MLBENCH_JOB_RETENTION_SECONDS", 7200, 300, 86400)

_lock = threading.RLock()
_jobs = {}
_active = set()
_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_BENCHMARKS, thread_name_prefix="mlbench-job")
_current_job = ContextVar("mlbench_current_job", default=None)


class JobCancelled(Exception):
    pass


def _clean_expired(now=None):
    now = time.time() if now is None else now
    for job_id, job in list(_jobs.items()):
        if job["status"] not in {"queued", "running", "cancelling"} and job["updated_at"] + RETENTION_SECONDS <= now:
            del _jobs[job_id]


def _result_bytes():
    return sum(job.get("result_bytes", 0) for job in _jobs.values())


def _public(job, include_result=False):
    result = {key: job[key] for key in (
        "job_id", "operation", "status", "created_at", "started_at", "updated_at",
        "finished_at", "stage", "completed_units", "total_units", "error", "error_details",
    )}
    if include_result and job["status"] == "completed":
        result["result"] = job.get("result")
    return result


def _encode_result(result):
    encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
    chunks = []
    size = 0
    for part in encoder.iterencode(json_safe_value(result)):
        encoded = part.encode("utf-8")
        size += len(encoded)
        if size > MAX_RESULT_BYTES:
            raise ValueError("Job completed, but its result exceeds the bounded 8 MiB retention limit.")
        chunks.append(encoded)
    return b"".join(chunks)


def submit(owner, operation, payload, quota, worker):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > 256 * 1024:
        raise ValueError("Job configuration exceeds 256 KiB.")
    fingerprint = hashlib.sha256(operation.encode() + b"\0" + encoded).hexdigest()
    now = time.time()
    with _lock:
        _clean_expired(now)
        for job in _jobs.values():
            if job["owner"] == owner and job["fingerprint"] == fingerprint and job["status"] in {"queued", "running", "cancelling"}:
                return _public(job), False
        owned_active = sum(1 for job in _jobs.values() if job["owner"] == owner and job["status"] in {"queued", "running", "cancelling"})
        total_active = sum(1 for job in _jobs.values() if job["status"] in {"queued", "running", "cancelling"})
        if owned_active >= max(1, int(quota)):
            raise RuntimeError("Your active and queued job quota is full. Wait for a job to finish before submitting another.")
        if total_active >= MAX_CONCURRENT_BENCHMARKS + MAX_QUEUED:
            raise RuntimeError("The bounded job queue is full. Wait for a queued job to finish before retrying.")
        if len(_jobs) >= MAX_JOBS:
            raise RuntimeError("The bounded job history is full. Delete terminal jobs or wait for their retention period to expire.")
        job_id = uuid.uuid4().hex
        job = {
            "job_id": job_id, "owner": owner, "operation": operation, "fingerprint": fingerprint,
            "payload": payload, "status": "queued", "created_at": now, "started_at": None,
            "updated_at": now, "finished_at": None, "stage": "Queued", "completed_units": None,
            "total_units": None, "error": None, "error_details": None, "result": None, "result_bytes": 0,
            "cancel_event": threading.Event(), "future": None,
        }
        _jobs[job_id] = job
        try:
            job["future"] = _executor.submit(_run, job_id, worker)
        except Exception:
            _jobs.pop(job_id, None)
            raise
        return _public(job), True


def _run(job_id, worker):
    with _lock:
        job = _jobs.get(job_id)
        if job is None or job["cancel_event"].is_set():
            return
        job["status"] = "running"
        job["started_at"] = job["updated_at"] = time.time()
        _active.add(job_id)
    token = _current_job.set((job_id, job["cancel_event"]))
    try:
        check_cancelled()
        result = worker()
        check_cancelled()
        encoded = _encode_result(result)
        result = json.loads(encoded)
        with _lock:
            current = _jobs.get(job_id)
            if current is not None:
                if _result_bytes() + len(encoded) > MAX_TOTAL_RESULT_BYTES:
                    raise ValueError("The bounded 64 MiB retained-result budget is full. Delete completed jobs before submitting more work.")
                current.update(status="completed", result=result, result_bytes=len(encoded), stage="Completed",
                               completed_units=current.get("total_units"), finished_at=time.time(), updated_at=time.time())
    except JobCancelled:
        with _lock:
            if job_id in _jobs:
                _jobs[job_id].update(status="cancelled", stage="Cancelled at a safe operation boundary", finished_at=time.time(), updated_at=time.time())
    except Exception as exc:
        with _lock:
            if job_id in _jobs:
                details = getattr(exc, "response", None)
                _jobs[job_id].update(status="failed", error=str(exc)[:2000],
                                     error_details=details if isinstance(details, dict) else None,
                                     stage="Failed", finished_at=time.time(), updated_at=time.time())
    finally:
        _current_job.reset(token)
        with _lock:
            _active.discard(job_id)


def check_cancelled():
    current = _current_job.get()
    if current and current[1].is_set():
        raise JobCancelled()


def progress(stage, completed=None, total=None):
    check_cancelled()
    current = _current_job.get()
    if not current:
        return
    with _lock:
        job = _jobs.get(current[0])
        if job:
            job["stage"] = str(stage)[:120]
            job["completed_units"] = completed if isinstance(completed, int) and completed >= 0 else None
            job["total_units"] = total if isinstance(total, int) and total >= 0 else None
            job["updated_at"] = time.time()


def list_jobs(owner):
    with _lock:
        _clean_expired()
        return [_public(job) for job in sorted(_jobs.values(), key=lambda item: item["created_at"], reverse=True) if job["owner"] == owner]


def active_count(owner):
    with _lock:
        _clean_expired()
        return sum(1 for job in _jobs.values() if job["owner"] == owner and job["status"] in {"queued", "running", "cancelling"})


def referenced_dataset_ids(owner=None):
    """Dataset IDs retained by queued or running jobs, optionally for one owner."""
    with _lock:
        _clean_expired()
        references = set()
        for job in _jobs.values():
            if job["status"] not in {"queued", "running", "cancelling"} or (owner is not None and job["owner"] != owner):
                continue
            payload = job.get("payload") or {}
            for key in ("dataset_id", "test_dataset_id", "pretraining_dataset_id", "evaluation_dataset_id"):
                value = payload.get(key)
                if isinstance(value, str):
                    references.add(value)
            if job.get("operation") == "explain":
                loaded = None
                try:
                    import model_store
                    loaded = model_store.load_trusted(job["owner"], payload.get("model_id"))
                except (ImportError, AttributeError):
                    pass
                if loaded:
                    dataset_id = (loaded[0].get("dataset") or {}).get("id")
                    if isinstance(dataset_id, str):
                        references.add(dataset_id)
        return references


def get_job(owner, job_id, include_result=False):
    with _lock:
        _clean_expired()
        job = _jobs.get(job_id)
        return _public(job, include_result) if job and job["owner"] == owner else None


def cancel_job(owner, job_id):
    with _lock:
        job = _jobs.get(job_id)
        if not job or job["owner"] != owner:
            return None
        if job["status"] == "queued":
            job["cancel_event"].set()
            if job["future"]:
                job["future"].cancel()
            job.update(status="cancelled", stage="Cancelled before training started", finished_at=time.time(), updated_at=time.time())
        elif job["status"] == "running":
            job["cancel_event"].set()
            job.update(status="cancelling", stage="Cancellation requested; waiting for a safe operation boundary", updated_at=time.time())
        return _public(job)


def delete_job(owner, job_id):
    with _lock:
        job = _jobs.get(job_id)
        if not job or job["owner"] != owner:
            return False
        if job["status"] in {"queued", "running", "cancelling"}:
            raise ValueError("Cancel the job and wait until it reaches a terminal status before deleting it.")
        del _jobs[job_id]
        return True


def retry_job(owner, job_id, quota, worker_factory):
    with _lock:
        job = _jobs.get(job_id)
        if not job or job["owner"] != owner:
            return None
        if job["status"] not in {"failed", "cancelled"}:
            raise ValueError("Only failed or cancelled jobs can be retried.")
        operation, payload = job["operation"], job["payload"]
    return submit(owner, operation, payload, quota, worker_factory(operation, payload))
