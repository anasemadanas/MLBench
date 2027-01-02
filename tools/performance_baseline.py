r"""Bounded local HTTP performance probe (development only).

Run from the repository root with ``.venv\Scripts\python.exe tools\performance_baseline.py``.
It starts a private Waitress listener on loopback and never targets a deployment.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import csv
import gzip
import hashlib
import http.cookiejar
import io
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import waitress


LEVELS = (1, 5, 10, 20, 50)
ROWS = 40
WORKER_THREADS = 4
MAX_JOB_WAIT_SECONDS = 90
_FIT_COUNT = 0
_FIT_LOCK = threading.Lock()
_GP_FIT_COUNT = 0
_GP_FIT_LOCK = threading.Lock()
_PARSE_COUNT = 0
_PARSE_LOCK = threading.Lock()


def process_metrics():
    """Read current-process CPU and RSS with Windows stdlib APIs."""
    if os.name != "nt":
        return {}
    import ctypes
    from ctypes import wintypes

    class FILETIME(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(FILETIME)] * 4
    kernel.GetProcessTimes.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel.GetCurrentProcess()
    creation, exit_time, kernel_time, user_time = (FILETIME() for _ in range(4))
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    if not kernel.GetProcessTimes(handle, *map(ctypes.byref, (creation, exit_time, kernel_time, user_time))):
        return {}
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return {}

    def filetime_seconds(value):
        return ((value.high << 32) | value.low) / 10_000_000

    return {
        "cpu_seconds": filetime_seconds(kernel_time) + filetime_seconds(user_time),
        "rss_bytes": counters.WorkingSetSize,
        "peak_rss_bytes": counters.PeakWorkingSetSize,
    }


def make_csv():
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("signal", "amount", "approved"))
    for index in range(ROWS):
        writer.writerow((index % 11, (index * 7) % 29, "yes" if index % 2 else "no"))
    return output.getvalue().encode("utf-8")


def remove_probe_datasets(dataset_store):
    """Remove only artifacts with this script's exact name and byte digest."""
    digest = hashlib.sha256(make_csv()).hexdigest()
    removed = 0
    for metadata_path in dataset_store.UPLOAD_DIR.glob("*.meta.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if metadata.get("filename") == "performance-probe.csv" and metadata.get("sha256") == digest:
            removed += bool(dataset_store.remove_dataset(metadata.get("id")))
    return removed


class User:
    def __init__(self, base_url, index):
        self.base_url = base_url
        self.index = index
        cookies = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookies))
        self.dataset_id = None

    def request(self, method, path, body=None, headers=None):
        headers = dict(headers or {})
        headers.setdefault("Accept-Encoding", "gzip")
        if body is not None:
            headers.setdefault("Content-Length", str(len(body)))
        request = urllib.request.Request(self.base_url + path, data=body, headers=headers, method=method)
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=30) as response:
                transferred = response.read()
                encoding = response.headers.get("Content-Encoding", "identity")
                payload = gzip.decompress(transferred) if encoding == "gzip" else transferred
                return {
                    "method": method, "path": path, "status": response.status,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "request_bytes": len(body or b""), "response_bytes": len(transferred),
                    "content_encoding": encoding,
                    "payload": payload,
                }
        except urllib.error.HTTPError as error:
            transferred = error.read()
            encoding = error.headers.get("Content-Encoding", "identity")
            payload = gzip.decompress(transferred) if encoding == "gzip" else transferred
            return {
                "method": method, "path": path, "status": error.code,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "request_bytes": len(body or b""), "response_bytes": len(transferred),
                "content_encoding": encoding,
                "payload": payload,
            }
        except urllib.error.URLError as error:
            return {"method": method, "path": path, "status": 599,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "request_bytes": len(body or b""), "response_bytes": 0,
                    "content_encoding": "identity", "payload": str(error).encode()}


def json_body(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")


def multipart_fields(fields, boundary):
    chunks = []
    for name, value in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks)


def summarize_request(record):
    return {key: value for key, value in record.items() if key != "payload"}


def run_parallel(users, function, max_workers=None):
    if not users:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers or len(users)) as pool:
        return list(pool.map(function, users))


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction + 0.999999))]


def stats(records):
    latencies = [item["latency_ms"] for item in records]
    return {
        "request_count": len(records),
        "successful": sum(200 <= item["status"] < 300 for item in records),
        "failed_or_rejected": sum(not 200 <= item["status"] < 300 for item in records),
        "expected_429": sum(item["status"] == 429 for item in records),
        "median_ms": round(statistics.median(latencies), 2) if latencies else None,
        "p95_ms": round(percentile(latencies, 0.95), 2) if latencies else None,
        "max_ms": round(max(latencies), 2) if latencies else None,
        "request_bytes": sum(item["request_bytes"] for item in records),
        "response_bytes": sum(item["response_bytes"] for item in records),
        "by_endpoint": [summarize_request(item) for item in records],
    }


def fit_count():
    with _FIT_LOCK:
        return _FIT_COUNT


def parse_count():
    with _PARSE_LOCK:
        return _PARSE_COUNT


def instrument_decision_tree_fit():
    """Count actual DecisionTreeClassifier.fit invocations in this local probe."""
    from sklearn.tree import DecisionTreeClassifier

    original = DecisionTreeClassifier.fit

    def counted(estimator, *args, **kwargs):
        global _FIT_COUNT
        with _FIT_LOCK:
            _FIT_COUNT += 1
        return original(estimator, *args, **kwargs)

    DecisionTreeClassifier.fit = counted
    return lambda: setattr(DecisionTreeClassifier, "fit", original)


def gp_fit_count():
    with _GP_FIT_LOCK:
        return _GP_FIT_COUNT


def instrument_gaussian_process_fit():
    from sklearn.gaussian_process import GaussianProcessClassifier

    original = GaussianProcessClassifier.fit

    def counted(estimator, *args, **kwargs):
        global _GP_FIT_COUNT
        with _GP_FIT_LOCK:
            _GP_FIT_COUNT += 1
        return original(estimator, *args, **kwargs)

    GaussianProcessClassifier.fit = counted
    return lambda: setattr(GaussianProcessClassifier, "fit", original)


def instrument_dataset_parsing(app_module):
    originals = []

    def wrap(owner, attribute):
        original = getattr(owner, attribute)

        def counted(*args, **kwargs):
            global _PARSE_COUNT
            with _PARSE_LOCK:
                _PARSE_COUNT += 1
            return original(*args, **kwargs)

        setattr(owner, attribute, counted)
        originals.append((owner, attribute, original))

    wrap(app_module, "load_dataset")

    def restore():
        for owner, attribute, original in originals:
            setattr(owner, attribute, original)

    return restore


def start_queue_monitor():
    import core.background_jobs as background_jobs

    stop = threading.Event()
    samples = []

    def monitor():
        while not stop.wait(0.005):
            with background_jobs._lock:
                active = len(background_jobs._active)
                queued = sum(job["status"] == "queued" for job in background_jobs._jobs.values())
            samples.append((active, queued))

    thread = threading.Thread(target=monitor, name="performance-probe-queue-monitor", daemon=True)
    thread.start()

    def finish():
        stop.set()
        thread.join(timeout=1)
        return {
            "sample_interval_ms": 5,
            "maximum_active": max((item[0] for item in samples), default=0),
            "maximum_queued": max((item[1] for item in samples), default=0),
            "samples": len(samples),
        }

    return finish


def upload(user, content):
    boundary = f"mlbench-performance-probe-{user.index:04d}"
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"paradigm\"\r\n\r\nsupervised\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"dataset\"; filename=\"performance-probe.csv\"\r\n"
        "Content-Type: text/csv\r\n\r\n"
    ).encode()
    body = head + content + f"\r\n--{boundary}--\r\n".encode()
    result = user.request("POST", "/api/preview", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    if result["status"] == 200:
        user.dataset_id = json.loads(result["payload"])["dataset_id"]
    return result


def benchmark_config(cross_validation=False):
    return {
        "task": "classification",
        "roles": {"signal": "num", "amount": "num", "approved": "target_clf"},
        "algorithms": ["decision_tree_clf"],
        "evaluation_method": "kfold" if cross_validation else "holdout",
        "n_splits": 5 if cross_validation else None,
        "test_size": None if cross_validation else 0.25,
        "shuffle": True,
        "random_state": 42,
    }


def run_level(base_url, level):
    users = [User(base_url, index) for index in range(level)]
    output = {"users": level}
    started_metrics = process_metrics()
    start = time.perf_counter()
    parses_before = parse_count()

    def lightweight(user):
        requests = [user.request("GET", "/"), user.request("GET", "/api/algorithms"), user.request("GET", "/api/datasets")]
        return requests

    light_started = time.perf_counter()
    light_requests = [record for group in run_parallel(users, lightweight) for record in group]
    light_seconds = time.perf_counter() - light_started
    output["workload_a_lightweight"] = stats(light_requests)
    output["workload_a_wall_seconds"] = round(light_seconds, 4)
    output["workload_a_requests_per_second"] = round(len(light_requests) / light_seconds, 2) if light_seconds else None

    content = make_csv()
    upload_started = time.perf_counter()
    upload_requests = run_parallel(users, lambda user: upload(user, content))
    restore_requests = run_parallel(
        users,
        lambda user: user.request("GET", f"/api/paradigms/supervised/datasets/{user.dataset_id}"),
    )
    output["workload_b_upload_preview"] = stats(upload_requests + restore_requests)
    upload_seconds = time.perf_counter() - upload_started
    output["workload_b_upload_preview_wall_seconds"] = round(upload_seconds, 4)
    output["workload_b_upload_preview_requests_per_second"] = round(
        len(upload_requests + restore_requests) / upload_seconds, 2
    ) if upload_seconds else None
    output["upload_parse_calls"] = parse_count() - parses_before
    parse_after_upload = parse_count()

    def submit(user, cross_validation=False):
        payload = {"operation": "supervised", "payload": {
            "dataset_id": user.dataset_id, "config": benchmark_config(cross_validation),
        }}
        record = user.request("POST", "/api/jobs", json_body(payload), {"Content-Type": "application/json"})
        if record["status"] in (200, 202):
            record["job_id"] = json.loads(record["payload"])["job"]["job_id"]
        return record

    b_started = time.perf_counter()
    b_fits_before = fit_count()
    submissions = run_parallel(users, lambda user: submit(user))
    accepted = [(user, record["job_id"]) for user, record in zip(users, submissions) if "job_id" in record]

    def poll(args):
        user, job_id = args
        records = []
        deadline = time.monotonic() + MAX_JOB_WAIT_SECONDS
        while time.monotonic() < deadline:
            result = user.request("GET", f"/api/jobs/{job_id}?include_result=1")
            records.append(result)
            if result["status"] != 200:
                break
            state = json.loads(result["payload"]).get("job", {}).get("status")
            if state in {"completed", "failed", "cancelled"}:
                records[-1]["job_state"] = state
                job = json.loads(result["payload"]).get("job", {})
                if job.get("created_at") is not None and job.get("started_at") is not None:
                    records[-1]["queue_wait_ms"] = max(0, (job["started_at"] - job["created_at"]) * 1000)
                if job.get("started_at") is not None and job.get("finished_at") is not None:
                    records[-1]["execution_ms"] = max(0, (job["finished_at"] - job["started_at"]) * 1000)
                break
            time.sleep(0.2)
        return records

    poll_groups = run_parallel(accepted, poll, max_workers=8)
    job_polls = [record for group in poll_groups for record in group]
    b_terminal = [record for record in job_polls if "job_state" in record]
    b_fits = fit_count() - b_fits_before
    b_seconds = time.perf_counter() - b_started
    output["workload_b_jobs"] = {
        "submissions": stats(submissions),
        "polling_and_results": stats(job_polls),
        "terminal_states": [record.get("job_state", "timeout") for record in job_polls if "job_state" in record],
        "submitted": len(submissions), "accepted": len(accepted),
        "completed": sum(record.get("job_state") == "completed" for record in job_polls),
        "actual_decision_tree_fit_calls": b_fits,
        "wall_seconds": round(b_seconds, 4),
        "requests_per_second": round((len(submissions) + len(job_polls)) / b_seconds, 2) if b_seconds else None,
        "queue_wait_ms": [record["queue_wait_ms"] for record in b_terminal if "queue_wait_ms" in record],
        "execution_ms": [record["execution_ms"] for record in b_terminal if "execution_ms" in record],
    }

    # A separate bounded compute stage reuses each user's saved dataset. CV tasks
    # are serialized by the application's one-slot benchmark worker; a 50-user
    # stage therefore creates at most one simultaneous estimator fit.
    c_started = time.perf_counter()
    finish_queue_monitor = start_queue_monitor()
    c_fits_before = fit_count()
    compute_submissions = run_parallel(users, lambda user: submit(user, cross_validation=True))
    compute_accepted = [(user, record["job_id"]) for user, record in zip(users, compute_submissions) if "job_id" in record]
    compute_poll_groups = run_parallel(compute_accepted, poll, max_workers=8)
    compute_polls = [record for group in compute_poll_groups for record in group]
    c_terminal = [record for record in compute_polls if "job_state" in record]
    c_fits = fit_count() - c_fits_before
    queue_peaks = finish_queue_monitor()
    c_seconds = time.perf_counter() - c_started
    output["workload_c_bounded_cv"] = {
        "evaluation": "5-fold CV, one DecisionTreeClassifier, one estimator worker",
        "submissions": stats(compute_submissions),
        "polling_and_results": stats(compute_polls),
        "submitted": len(compute_submissions), "accepted": len(compute_accepted),
        "completed": sum(record.get("job_state") == "completed" for record in compute_polls),
        "actual_decision_tree_fit_calls": c_fits,
        "queue_peaks": queue_peaks,
        "wall_seconds": round(c_seconds, 4),
        "requests_per_second": round((len(compute_submissions) + len(compute_polls)) / c_seconds, 2) if c_seconds else None,
        "queue_wait_ms": [record["queue_wait_ms"] for record in c_terminal if "queue_wait_ms" in record],
        "execution_ms": [record["execution_ms"] for record in c_terminal if "execution_ms" in record],
    }

    if level == 1:
        import dataset_store
        user = users[0]
        gp_config = benchmark_config(False)
        gp_config["algorithms"] = ["gaussian_process_clf"]
        gp_config.pop("n_splits", None)
        gp_config["optimization"] = None
        from core.common.optimization import workload_configuration_digest
        gp_config["workload_confirmation"] = {
            "accepted": True, "estimated_fit_units": 1,
            "configuration_digest": workload_configuration_digest(gp_config),
        }
        gp_before = gp_fit_count()
        gp_boundary = "mlbench-performance-probe-gp"
        gp_body = multipart_fields({
            "dataset_id": user.dataset_id,
            "config": json.dumps(gp_config, separators=(",", ":"), allow_nan=False),
        }, gp_boundary)
        gp_result = user.request("POST", "/api/benchmark", gp_body, {
            "Content-Type": f"multipart/form-data; boundary={gp_boundary}",
        })
        gp_summary = summarize_request(gp_result)
        gp_summary["actual_gaussian_process_fit_calls"] = gp_fit_count() - gp_before
        if gp_result["status"] == 200:
            gp_summary["model_statuses"] = [model.get("status") for model in json.loads(gp_result["payload"]).get("models", [])]
        output["bounded_higher_cost_probe"] = gp_summary
        search_config = benchmark_config(False)
        search_config["optimization"] = {
            "method": "grid_search", "cv": 2, "scoring": "accuracy",
            "parameter_spaces": {"decision_tree_clf": {"max_depth": [1, 2]}},
        }
        search_boundary = "mlbench-performance-probe-search"
        search_body = multipart_fields({
            "dataset_id": user.dataset_id,
            "config": json.dumps(search_config, separators=(",", ":"), allow_nan=False),
        }, search_boundary)
        before_search = fit_count()
        search = user.request("POST", "/api/benchmark", search_body, {
            "Content-Type": f"multipart/form-data; boundary={search_boundary}",
        })
        search_summary = summarize_request(search)
        search_summary["actual_fit_calls"] = fit_count() - before_search
        if search["status"] == 200:
            search_result = json.loads(search["payload"])
            search_summary["model_statuses"] = [model.get("status") for model in search_result.get("models", [])]
            search_summary["workload_fit_units"] = search_result.get("workload_estimate", {}).get("total_fit_units")
        output["nested_search_benchmark"] = search_summary
        final_config = {
            "learning_paradigm": "supervised", "task": "classification",
            "roles": {"signal": "num", "amount": "num", "approved": "target_clf"},
            "algorithms": ["decision_tree_clf"], "algorithm_params": {"decision_tree_clf": {}},
            "evaluation_method": "stratified_kfold", "n_splits": 5, "repeats": 1,
            "max_rows": "All rows", "custom_max_rows": None, "random_state": 42,
            "preprocessing": {"numeric_imputation": "median", "categorical_imputation": "most_frequent",
                              "scaling": "standard", "encoding": "onehot", "max_categories": 100},
            "feature_selection": {"method": "none"}, "optimization": None,
        }
        before_final = fit_count()
        train = user.request("POST", "/api/models/train-final", json_body({
            "algorithm_id": "decision_tree_clf", "dataset_id": user.dataset_id,
            "config": final_config, "name": "Local performance probe", "description": "bounded 40-row fixture",
        }), {"Content-Type": "application/json"})
        lifecycle = {"train_final": summarize_request(train), "actual_fit_calls": 0}
        if train["status"] == 201:
            model_id = json.loads(train["payload"])["model"]["model_id"]
            lifecycle["actual_fit_calls"] = fit_count() - before_final
            after_train = fit_count()
            lifecycle["inspection"] = summarize_request(user.request("GET", f"/api/models/{model_id}?include_inspection=1"))
            lifecycle["prediction"] = summarize_request(user.request("POST", f"/api/models/{model_id}/predict", json_body({
                "values": {"signal": 1.2, "amount": 7},
            }), {"Content-Type": "application/json"}))
            lifecycle["export"] = summarize_request(user.request("GET", f"/api/models/{model_id}/download"))
            lifecycle["fit_calls_during_inspection_prediction_export"] = fit_count() - after_train
            user.request("DELETE", f"/api/models/{model_id}")
        output["representative_model_lifecycle"] = lifecycle

    import dataset_store
    output["dataset_parse_calls_after_upload_during_benchmarks"] = parse_count() - parse_after_upload
    output["storage_and_cache"] = {
        "stored_usage_bytes_and_count": dataset_store._stored_usage(),
        "parsed_cache": dataset_store.parsed_cache_info(),
    }

    output["wall_seconds"] = round(time.perf_counter() - start, 3)
    output["process_resources"] = {
        "before": started_metrics,
        "after": process_metrics(),
    }
    return users, output


def main():
    repository_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repository_root))
    from app import app
    restore_fit = instrument_decision_tree_fit()
    restore_gp = instrument_gaussian_process_fit()
    import app as app_module
    import dataset_store
    restore_parsing = instrument_dataset_parsing(app_module)
    removed_before = remove_probe_datasets(dataset_store)
    import core.background_jobs as background_jobs
    from core.common.resource_limits import MAX_CONCURRENT_BENCHMARKS, MAX_ESTIMATOR_JOBS

    server = waitress.create_server(app, host="127.0.0.1", port=0, threads=WORKER_THREADS, channel_timeout=30)
    port = server.effective_port
    thread = threading.Thread(target=server.run, name="performance-probe-waitress", daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    all_results = {
        "environment": {
            "python": sys.version.split()[0], "server": f"Waitress {waitress.__version__ if hasattr(waitress, '__version__') else 'installed'}",
            "waitress_threads": WORKER_THREADS, "native_thread_caps": {
                key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "levels": list(LEVELS), "dataset_rows": ROWS,
            "python_threads_at_start": threading.active_count(),
            "orphan_probe_datasets_removed_before_run": removed_before,
            "configured_limits": {
                "benchmark_workers": MAX_CONCURRENT_BENCHMARKS,
                "queued_jobs": background_jobs.MAX_QUEUED,
                "estimator_and_native_threads": MAX_ESTIMATOR_JOBS,
                "stored_dataset_count": dataset_store.MAX_DATASETS,
                "parsed_cache_bytes": dataset_store.PARSED_CACHE_MAX_BYTES,
                "parsed_cache_ttl_seconds": dataset_store.PARSED_CACHE_TTL_SECONDS,
                "job_result_bytes_each": background_jobs.MAX_RESULT_BYTES,
                "job_result_bytes_total": background_jobs.MAX_TOTAL_RESULT_BYTES,
            },
            "dataset_store_before": {"bytes": dataset_store._stored_usage()[0], "count": dataset_store._stored_usage()[1]},
            "note": "Loopback HTTP only; each simulated user has an independent cookie jar.",
        },
        "levels": [],
    }
    try:
        for level in LEVELS:
            users, result = run_level(base_url, level)
            all_results["levels"].append(result)
            # Clean owner-scoped datasets through the same HTTP session after each level.
            for user in users:
                if user.dataset_id:
                    user.request("DELETE", f"/api/datasets/{user.dataset_id}")
        all_results["dataset_store_after"] = {
            "bytes": dataset_store._stored_usage()[0], "count": dataset_store._stored_usage()[1],
            "parsed_cache": dataset_store.parsed_cache_info(),
        }
        print(json.dumps(all_results, indent=2))
    finally:
        remove_probe_datasets(dataset_store)
        restore_fit()
        restore_gp()
        restore_parsing()
        with contextlib.suppress(Exception):
            server.close()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
