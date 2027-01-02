import os
import hmac
import time
from collections import defaultdict, deque
from functools import wraps
import threading
import gzip
import secrets
import zipfile
from core.common.resource_limits import MAX_CONCURRENT_BENCHMARKS, bounded_benchmark_slot
import mimetypes
from flask import Flask, Response, g, has_request_context, jsonify, redirect, request, send_from_directory, session
from flask.json.provider import DefaultJSONProvider
from data_loader import load_dataset
from benchmark import run_benchmark
import dataset_store
import tree_visualization
import benchmark_report_store
import json
import pandas as pd
import numpy as np
from pathlib import Path
from core.discovery import discover
from core.model_inspection import capabilities as inspection_capabilities, inspect_fitted
from core.common.optimization import HARD_WORKLOAD_FIT_LIMIT, SOFT_WORKLOAD_FIT_LIMIT, _REQUEST_HARD_FIT_LIMIT
from core.common.gaussian_process import (
    MAX_GAUSSIAN_PROCESS_KERNEL_BYTES, MAX_GAUSSIAN_PROCESS_PREDICTION_WORK,
    MAX_GAUSSIAN_PROCESS_WORK,
)
from core.common.cost_metadata import HIGH_COST_WARNING_FIT_UNITS
from core.unsupervised import run_unsupervised
from core.semi_supervised import run_semi_supervised
from core.reinforcement import run_reinforcement
from core.self_supervised import run_self_supervised
from core.statistical_analysis import StatisticalInputError, analyze as analyze_statistics
from core.explainability import ExplanationError, capability_matrix as explanation_capabilities, explain_fitted_model
from core.common.data_formats import SUPPORTED_DATASET_EXTENSIONS, dataset_extension
from io import BytesIO
from core.model_management import (
    MAX_INFERENCE_RESPONSE_BYTES, MAX_INFERENCE_ROWS,
    capabilities as model_capabilities,
    predict_batch as predict_model_batch,
    predict_one as predict_model_one,
    train_final_model,
)
import model_store
import auth_store
from core.common.optimization import WorkloadConfirmationRequired
from core.common.json_safety import json_safe_value
from core import background_jobs

# Windows MIME databases do not consistently register the JavaScript module
# extension. Flask's static route uses this mapping for Content-Type.
mimetypes.add_type("text/javascript", ".mjs", strict=True)
app = Flask(__name__, static_folder="static", static_url_path="")


class SafeJSONProvider(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        kwargs["allow_nan"] = False
        return super().dumps(json_safe_value(obj), **kwargs)


app.json = SafeJSONProvider(app)
app.secret_key = os.environ.get("MLBENCH_SESSION_SECRET") or secrets.token_urlsafe(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("MLBENCH_SESSION_COOKIE_SECURE", "0").lower() in {"1", "true", "yes"},
    PERMANENT_SESSION_LIFETIME=__import__("datetime").timedelta(seconds=max(300, min(86400 * 30, int(os.environ.get("MLBENCH_SESSION_TTL_SECONDS", "86400"))))),
)


@app.errorhandler(405)
def log_method_not_allowed(error):
    route = request.url_rule.rule if request.url_rule is not None else "unmatched route"
    allowed = ",".join(sorted(error.valid_methods or [])) or "unknown"
    # Keep diagnostic fields to routing metadata; never log query strings or request bodies.
    app.logger.warning(
        "HTTP method not allowed: method=%s path=%s route=%s endpoint=%s allowed=%s",
        request.method, request.path, route, request.endpoint or "unmatched", allowed,
    )
    return error.get_response()
auth_store.initialize()
_AUTH_ATTEMPTS = defaultdict(deque)
_AUTH_LOCK = threading.RLock()
_ACTIVE_BENCHMARKS = defaultdict(int)
# Public MLBench features always remain available without an account. Account
# identity controls ownership and administration, not the shared work limits.
GUEST_ACCESS = True
_BENCHMARK_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_BENCHMARKS)
_STATISTICAL_ANALYSIS_SEMAPHORE = threading.BoundedSemaphore(2)
_MODEL_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(2)
_MODEL_EXPLANATION_SEMAPHORE = threading.BoundedSemaphore(1)
MAX_BATCH_EXPANDED_BYTES = 32 * 1024 * 1024
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_EDITOR_ROWS = 2000
MAX_EDITOR_COLUMNS = 30
MAX_EDITOR_CELLS = 60_000
MAX_EDITOR_FRAME_BYTES = 8 * 1024 * 1024
MAX_EDITOR_RESPONSE_BYTES = 4 * 1024 * 1024


class DatasetEditorLimitError(ValueError):
    pass


@app.after_request
def compress_json_response(response):
    if (
        response.mimetype != "application/json"
        or response.direct_passthrough
        or response.headers.get("Content-Encoding")
        or request.accept_encodings["gzip"] <= 0
    ):
        return response
    body = response.get_data()
    if len(body) < 1024:
        return response
    compressed = gzip.compress(body, compresslevel=6, mtime=0)
    if len(compressed) >= len(body):
        return response
    response.set_data(compressed)
    response.headers["Content-Encoding"] = "gzip"
    response.headers["Content-Length"] = str(len(compressed))
    response.vary.add("Accept-Encoding")
    return response
app.config["MAX_CONTENT_LENGTH"] = dataset_store.MAX_REQUEST_BYTES or None
DATASET_EXTENSIONS = SUPPORTED_DATASET_EXTENSIONS
FILE_PARADIGMS = {"supervised", "unsupervised", "semi_supervised", "self_supervised"}
ALL_PARADIGMS = FILE_PARADIGMS | {"reinforcement"}
MAX_PREVIEW_CLASS_CARDINALITY = 10_000
MAX_RANKING_SAMPLE_ROWS = 300
MAX_RANKING_SAMPLE_COLUMNS = 50
MAX_RANKING_SAMPLE_VALUE_LENGTH = 256


def server_bind_config(environ=None):
    """Return the development server bind address from the existing environment."""
    environ = os.environ if environ is None else environ
    host = str(environ.get("MLBENCH_HOST", "0.0.0.0")).strip()
    if not host:
        raise ValueError("MLBENCH_HOST must not be empty.")
    try:
        port = int(environ.get("MLBENCH_PORT", "5000"))
    except (TypeError, ValueError) as exc:
        raise ValueError("MLBENCH_PORT must be an integer from 1 to 65535.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("MLBENCH_PORT must be an integer from 1 to 65535.")
    return host, port


def _model_session_scope():
    if getattr(g, "account", None) is not None:
        return "user:" + g.account["id"]
    owner = session.get("mlbench_model_owner")
    if not isinstance(owner, str) or len(owner) != 32:
        owner = secrets.token_hex(16)
        session["mlbench_model_owner"] = owner
    return owner


def _account_quotas():
    return auth_store.quotas(g.account) if g.account is not None else auth_store.GUEST_QUOTAS


def _rate_limit(bucket, key, maximum, window=60):
    now = time.monotonic()
    with _AUTH_LOCK:
        if len(_AUTH_ATTEMPTS) > 4096:
            for old_key in list(_AUTH_ATTEMPTS):
                if not _AUTH_ATTEMPTS[old_key] or _AUTH_ATTEMPTS[old_key][-1] <= now - 3600:
                    del _AUTH_ATTEMPTS[old_key]
            if len(_AUTH_ATTEMPTS) > 4096:
                return False
        queue = _AUTH_ATTEMPTS[(bucket, key)]
        while queue and queue[0] <= now - window:
            queue.popleft()
        if len(queue) >= maximum:
            return False
        queue.append(now)
        return True


def _unexpected_api_error(operation):
    """Keep unexpected exception details in protected server logs only."""
    app.logger.exception("Unexpected API failure during %s", operation)
    return jsonify({"error": "The request could not be completed. Check the submitted data and try again."}), 500


def account_benchmark_slot(handler):
    @wraps(handler)
    def wrapped(*args, **kwargs):
        owner = _model_session_scope()
        with _AUTH_LOCK:
            if (_ACTIVE_BENCHMARKS[owner] + background_jobs.active_count(owner) >=
                    min(_account_quotas()["concurrent_benchmarks"], MAX_CONCURRENT_BENCHMARKS)):
                return jsonify({"error": "This account already has the maximum concurrent benchmark requests."}), 429
            _ACTIVE_BENCHMARKS[owner] += 1
        token = _REQUEST_HARD_FIT_LIMIT.set(HARD_WORKLOAD_FIT_LIMIT)
        try:
            return handler(*args, **kwargs)
        finally:
            _REQUEST_HARD_FIT_LIMIT.reset(token)
            with _AUTH_LOCK:
                _ACTIVE_BENCHMARKS[owner] -= 1
                if not _ACTIVE_BENCHMARKS[owner]:
                    del _ACTIVE_BENCHMARKS[owner]
    return wrapped


def _validate_job_request(operation, payload, owner):
    if operation not in {"supervised", "unsupervised", "semi_supervised", "self_supervised", "reinforcement", "train_final", "explain"}:
        raise ValueError("Unsupported background job operation.")
    if not isinstance(payload, dict):
        raise ValueError("Job payload must be a JSON object.")
    if operation in {"supervised", "unsupervised", "semi_supervised", "self_supervised", "reinforcement"}:
        paradigm = operation
        config = payload.get("config")
        validate_paradigm_file(paradigm, "config", config, allow_unknown_algorithms=True)
        if operation == "reinforcement":
            if config.get("learning_paradigm", config.get("paradigm")) != "reinforcement":
                raise ValueError("Reinforcement configuration must declare learning_paradigm='reinforcement'.")
        elif operation == "self_supervised":
            ids = [payload.get("pretraining_dataset_id"), payload.get("evaluation_dataset_id")]
            if not ids[0] or ids[0] == ids[1]:
                raise ValueError("Select an existing pretraining dataset and, optionally, a distinct evaluation dataset.")
            for dataset_id in filter(None, ids):
                if dataset_store.get_dataset(dataset_id, "self_supervised", owner=owner) is None:
                    raise ValueError("A self-supervised dataset is missing, expired, or belongs to another session.")
        else:
            dataset_id = payload.get("dataset_id")
            if not isinstance(dataset_id, str) or not dataset_id or dataset_store.get_dataset(dataset_id, paradigm, owner=owner) is None:
                raise ValueError("The selected dataset is missing, expired, or inaccessible. Select an accessible saved dataset or upload it again.")
            test_dataset_id = payload.get("test_dataset_id")
            if test_dataset_id and (operation != "supervised" or dataset_store.get_dataset(test_dataset_id, "supervised", owner=owner) is None):
                raise ValueError("External test dataset is missing or belongs to another session.")
            if operation == "supervised" and config.get("evaluation_method") == "external_test" and not test_dataset_id:
                raise ValueError("External-test evaluation needs a separately uploaded test dataset before the job is queued.")
            if test_dataset_id == dataset_id:
                raise ValueError("External test data must be a separate uploaded dataset.")
        return
    if operation == "train_final":
        if not isinstance(payload.get("config"), dict):
            raise ValueError("Final-model job requires a configuration object.")
        validate_paradigm_file("supervised", "config", payload["config"])
        algorithm_id, dataset_id = payload.get("algorithm_id"), payload.get("dataset_id")
        if algorithm_id not in payload["config"].get("algorithms", []) or dataset_store.get_dataset(dataset_id, "supervised", owner=owner) is None:
            raise ValueError("Choose an algorithm in the reviewed configuration and an owned supervised dataset.")
        if not isinstance(payload.get("name"), str) or not payload["name"].strip() or len(payload["name"]) > 120:
            raise ValueError("Model name is required and limited to 120 characters.")
        return
    loaded = model_store.load_trusted(owner, payload.get("model_id")) if isinstance(payload.get("model_id"), str) else None
    if loaded is None:
        raise ValueError("The retained model is missing, expired, or belongs to another account/session.")
    if not isinstance(payload.get("config"), dict):
        raise ValueError("Explanation job requires a config object.")
    dataset_id = (loaded[0].get("dataset") or {}).get("id") if loaded else None
    if not dataset_id or dataset_store.get_dataset(dataset_id, "supervised", owner=owner) is None:
        raise ValueError("The model's authorized source dataset is missing or expired.")


def _execute_job(operation, payload, owner, account_id, session_version):
    account = auth_store.get(account_id) if account_id else None
    if account_id and (account is None or not account["active"] or account["session_version"] != session_version):
        raise ValueError("The account session expired before this queued job started. Sign in again and retry.")
    token = _REQUEST_HARD_FIT_LIMIT.set(HARD_WORKLOAD_FIT_LIMIT)
    try:
        background_jobs.check_cancelled()
        if operation != "explain":
            background_jobs.progress("Waiting for the shared benchmark execution slot")
            _BENCHMARK_SEMAPHORE.acquire()
        else:
            background_jobs.progress("Computing explanation from the retained fitted model")
        try:
            return _execute_job_operation(operation, payload, owner, account)
        finally:
            if operation != "explain":
                _BENCHMARK_SEMAPHORE.release()
    finally:
        _REQUEST_HARD_FIT_LIMIT.reset(token)


def _execute_job_operation(operation, payload, owner, account):
    try:
        if operation == "reinforcement":
            background_jobs.progress("Training and evaluating agents")
            return run_reinforcement(payload["config"], artifact_owner=owner)
        if operation in {"supervised", "unsupervised", "semi_supervised", "self_supervised"}:
            paradigm = operation
            if operation == "self_supervised":
                stored = load_stored_dataset(payload["pretraining_dataset_id"], paradigm, owner=owner)
                if not stored:
                    raise ValueError("Pretraining dataset expired before this job started.")
                frame, _ = stored
                evaluation_frame = None
                if payload.get("evaluation_dataset_id"):
                    stored_eval = load_stored_dataset(payload["evaluation_dataset_id"], paradigm, owner=owner)
                    if not stored_eval:
                        raise ValueError("Downstream evaluation dataset expired before this job started.")
                    evaluation_frame, _ = stored_eval
                return run_self_supervised(frame, payload["config"], evaluation_frame, artifact_owner=owner)
            stored = load_stored_dataset(payload["dataset_id"], paradigm, owner=owner)
            if not stored:
                raise ValueError("Dataset expired before this job started. Re-upload it and submit a new job.")
            frame, _ = stored
            if operation == "supervised":
                external = None
                if payload.get("test_dataset_id"):
                    stored_test = load_stored_dataset(payload["test_dataset_id"], paradigm, owner=owner)
                    if not stored_test:
                        raise ValueError("External test dataset expired before this job started.")
                    external, _ = stored_test
                return run_benchmark(frame, payload["config"], external_test_frame=external, artifact_owner=owner)
            if operation == "unsupervised":
                return run_unsupervised(frame, payload["config"], artifact_owner=owner)
            return run_semi_supervised(frame, payload["config"], artifact_owner=owner)
        if operation == "train_final":
            stored = load_stored_dataset(payload["dataset_id"], "supervised", owner=owner)
            if not stored:
                raise ValueError("Training dataset expired before the final model job started.")
            frame, metadata = stored
            return {"model": train_final_model(
                frame, payload["config"], payload["algorithm_id"], owner,
                name=payload["name"], description=payload.get("description", ""),
                dataset_name=metadata.get("filename"), dataset_id=payload["dataset_id"],
                benchmark_evidence=_benchmark_evidence(payload.get("benchmark_result"), payload["algorithm_id"]),
                quota=auth_store.quotas(account) if account is not None else auth_store.GUEST_QUOTAS,
            )}
        loaded = model_store.load_trusted(owner, payload["model_id"])
        if loaded is None:
            raise ValueError("Model expired before the explanation job started.")
        metadata, estimator = loaded
        source_id = (metadata.get("dataset") or {}).get("id")
        stored = load_stored_dataset(source_id, "supervised", owner=owner) if source_id else None
        if not stored:
            raise ValueError("The model's source dataset expired or is unavailable.")
        frame, _ = stored
        if not _MODEL_EXPLANATION_SEMAPHORE.acquire(blocking=False):
            raise ValueError("Another explanation is running. Retry this job after it finishes.")
        try:
            return explain_fitted_model(owner, payload["model_id"], estimator, metadata, frame, payload["config"])
        finally:
            _MODEL_EXPLANATION_SEMAPHORE.release()
    except Exception:
        raise


@app.post("/api/jobs")
def submit_background_job():
    if request.content_length is not None and request.content_length > 256 * 1024:
        return jsonify({"error": "Job request exceeds 256 KiB."}), 413
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("payload"), dict):
        return jsonify({"error": "Job request must contain operation and payload objects."}), 400
    operation, task_payload = payload.get("operation"), payload["payload"]
    owner = _model_session_scope()
    try:
        with dataset_store.store_lock():
            _validate_job_request(operation, task_payload, owner)
            account_id = g.account["id"] if g.account is not None else None
            session_version = g.account["session_version"] if g.account is not None else None
            worker = lambda: _execute_job(operation, task_payload, owner, account_id, session_version)
            job, created = background_jobs.submit(owner, operation, task_payload,
                                                  min(_account_quotas()["concurrent_benchmarks"], MAX_CONCURRENT_BENCHMARKS), worker)
        return jsonify({"job": job, "created": created}), 202 if created else 200
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 429


@app.get("/api/jobs")
def list_background_jobs():
    return jsonify({"jobs": background_jobs.list_jobs(_model_session_scope()),
                    "limits": {"workers": MAX_CONCURRENT_BENCHMARKS, "queued": background_jobs.MAX_QUEUED,
                               "retention_seconds": background_jobs.RETENTION_SECONDS}})


@app.get("/api/jobs/<job_id>")
def get_background_job(job_id):
    job = background_jobs.get_job(_model_session_scope(), job_id, include_result=request.args.get("include_result") == "1")
    return (jsonify({"job": job}), 200) if job else (jsonify({"error": "Job is unavailable or has expired."}), 404)


@app.post("/api/jobs/<job_id>/cancel")
def cancel_background_job(job_id):
    job = background_jobs.cancel_job(_model_session_scope(), job_id)
    return (jsonify({"job": job}), 200) if job else (jsonify({"error": "Job is unavailable or has expired."}), 404)


@app.post("/api/jobs/<job_id>/retry")
def retry_background_job(job_id):
    owner = _model_session_scope()
    def factory(operation, task_payload):
        _validate_job_request(operation, task_payload, owner)
        account_id = g.account["id"] if g.account is not None else None
        version = g.account["session_version"] if g.account is not None else None
        return lambda: _execute_job(operation, task_payload, owner, account_id, version)
    try:
        submitted = background_jobs.retry_job(owner, job_id,
            min(_account_quotas()["concurrent_benchmarks"], MAX_CONCURRENT_BENCHMARKS), factory)
        return (jsonify({"job": submitted[0], "created": submitted[1]}), 202 if submitted[1] else 200) if submitted else (jsonify({"error": "Job is unavailable or has expired."}), 404)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 429


@app.delete("/api/jobs/<job_id>")
def delete_background_job(job_id):
    try:
        if not background_jobs.delete_job(_model_session_scope(), job_id):
            return jsonify({"error": "Job is unavailable or has expired."}), 404
        return jsonify({"deleted": True, "job_id": job_id})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409


@app.before_request
def account_boundary():
    g.account = None
    if request.endpoint == "static" and not request.path.endswith(".html"):
        return None
    if request.path.startswith("/api/auth/") and request.content_length is not None and request.content_length > 8192:
        return jsonify({"error": "Account request exceeds the 8 KiB limit."}), 413
    user_id = session.get("account_id")
    if user_id:
        account = auth_store.get(user_id)
        if account is None or not account["active"] or account["session_version"] != session.get("account_version"):
            session.clear()
            # A stale account session falls back to guest access for public
            # features; account-owned resources remain isolated by owner scope.
        else:
            g.account = account
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("Origin")
        if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
            return jsonify({"error": "Cross-origin requests are not allowed."}), 403
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify({"error": "Cross-site requests are not allowed."}), 403
        if g.account is not None or request.path.startswith("/api/auth/"):
            expected = session.get("csrf_token")
            received = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
            if not expected or not received or not hmac.compare_digest(expected, received):
                return jsonify({"error": "Security token is missing or expired. Refresh the page and retry."}), 403
    if request.path.endswith("/predict") or request.path.endswith("/predict-batch"):
        limit = min(_account_quotas()["prediction_requests_per_minute"], 120)
        if not _rate_limit("prediction", _model_session_scope(), limit):
            return jsonify({"error": "Prediction request quota reached. Try again in one minute."}), 429


@app.after_request
def account_security_cookie(response):
    if request.endpoint == "static" and not request.path.endswith(".html"):
        return response
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    if request.cookies.get("mlbench_csrf") != session["csrf_token"]:
        response.set_cookie("mlbench_csrf", session["csrf_token"], httponly=False,
                            secure=app.config["SESSION_COOKIE_SECURE"], samesite="Lax", path="/")
    response.headers["Cache-Control"] = "no-store" if request.path.startswith("/api/auth/") else response.headers.get("Cache-Control", "no-cache")
    return response


@app.get("/api/auth/me")
def current_account():
    return jsonify({"account": auth_store.public(g.account), "guest_access": GUEST_ACCESS,
                    "quotas": _account_quotas(), "storage_namespace": "user:" + g.account["id"] if g.account is not None else "guest:" + _model_session_scope()})


@app.post("/api/auth/register")
def register_account():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "Account details must be a JSON object."}), 400
    if not _rate_limit("registration", request.remote_addr or "unknown", 5, 3600):
        return jsonify({"error": "Too many account requests. Try again later."}), 429
    try:
        account = auth_store.create(data.get("username", ""), data.get("password"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    session.clear()
    session.permanent = True
    session["account_id"] = account["id"]
    session["account_version"] = account["session_version"]
    session["csrf_token"] = secrets.token_urlsafe(32)
    return jsonify({"account": auth_store.public(account)}), 201


@app.post("/api/auth/login")
def login_account():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid credentials or inactive account."}), 401
    key = request.remote_addr or "unknown"
    username = data.get("username", "")
    target = auth_store.by_username(username) if isinstance(username, str) else None
    account_limit = min(10, target["auth_attempts_per_5_minutes"] if target is not None else 10)
    if not _rate_limit("login", key, 10, 300):
        return jsonify({"error": "Too many login attempts. Try again later."}), 429
    if not _rate_limit("login_account", str(username).casefold()[:64], account_limit, 300):
        auth_store.authenticate(None, data.get("password", ""))
        return jsonify({"error": "Invalid credentials or inactive account."}), 401
    account = auth_store.authenticate(data.get("username", ""), data.get("password", ""))
    if account is None:
        return jsonify({"error": "Invalid credentials or inactive account."}), 401
    session.clear()
    session.permanent = True
    session["account_id"] = account["id"]
    session["account_version"] = account["session_version"]
    session["csrf_token"] = secrets.token_urlsafe(32)
    return jsonify({"account": auth_store.public(account)})


@app.post("/api/auth/logout")
def logout_account():
    if g.account is not None:
        auth_store.invalidate_sessions(g.account["id"])
    session.clear()
    session["csrf_token"] = secrets.token_urlsafe(32)
    return jsonify({"ok": True})


@app.post("/api/auth/password")
def change_account_password():
    if g.account is None:
        return jsonify({"error": "Sign in first."}), 401
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict) or not all(isinstance(data.get(key), str) for key in ("current_password", "new_password")):
        return jsonify({"error": "Current and new passwords are required."}), 400
    try:
        changed = auth_store.change_password(g.account["id"], data.get("current_password", ""), data.get("new_password", ""))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if not changed:
        return jsonify({"error": "Invalid credentials."}), 401
    session.clear()
    return jsonify({"ok": True, "message": "Password changed. Sign in again."})


@app.get("/api/admin/users")
def admin_users():
    if g.account is None or g.account["role"] != "admin":
        return jsonify({"error": "Administrator access required."}), 403
    return jsonify({"users": [{**auth_store.public(row), "quotas": auth_store.quotas(row)} for row in auth_store.list_users()],
                    "usage": {"dataset_storage_bytes": dataset_store._stored_usage()[0], **model_store.stats()}})


@app.patch("/api/admin/users/<user_id>")
def admin_update_user(user_id):
    if g.account is None or g.account["role"] != "admin":
        return jsonify({"error": "Administrator access required."}), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or set(data) - {"role", "active", "quotas"} or not isinstance(data.get("quotas", {}), dict):
        return jsonify({"error": "Unsupported account setting."}), 400
    try:
        updated = auth_store.update(user_id, role=data.get("role"), active=data.get("active"), quota_changes=data.get("quotas"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if updated is None:
        return jsonify({"error": "Account not found."}), 404
    app.logger.info("Account %s updated by administrator %s", user_id, g.account["id"])
    return jsonify({"account": auth_store.public(updated), "quotas": auth_store.quotas(updated)})


def _benchmark_evidence(payload, algorithm_id):
    """Keep a small, explicitly unverified snapshot from the current result."""
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return None
    for model in payload["models"]:
        if not isinstance(model, dict) or model.get("algorithm", model.get("algorithm_id")) != algorithm_id:
            continue
        metrics = model.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
        clean = {}
        for key, value in list(metrics.items())[:30]:
            if isinstance(key, str) and isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                clean[key[:80]] = float(value)
        return {
            "source": "client-provided completed benchmark snapshot; not independently verified",
            "status": str(model.get("status", "unknown"))[:40],
            "metrics": clean,
            "evaluation_method": str(payload.get("evaluation_method", ""))[:80],
        }
    return None


def validate_paradigm_file(paradigm, kind, payload, allow_unknown_algorithms=False):
    if paradigm not in ALL_PARADIGMS:
        raise ValueError(f"Unknown learning paradigm: {paradigm}")
    if kind not in {"config", "results"} or not isinstance(payload, dict):
        raise ValueError("Import must be a config or results JSON object.")
    declared = payload.get("learning_paradigm", payload.get("paradigm"))
    if declared is None and paradigm != "supervised":
        raise ValueError("The file is missing its learning_paradigm identifier.")
    if declared is not None and declared != paradigm:
        raise ValueError(f"This {declared} file cannot be imported into the {paradigm} page.")

    if kind == "config":
        algorithms = payload.get("algorithms")
        if algorithms is not None and (
            not isinstance(algorithms, list)
            or any(not isinstance(algorithm, str) or not algorithm for algorithm in algorithms)
        ):
            raise ValueError("algorithms must be a list of non-empty algorithm IDs.")
        algorithm_params = payload.get("algorithm_params", {})
        if not isinstance(algorithm_params, dict) or any(
            not isinstance(algorithm, str)
            or not algorithm
            or not isinstance(parameters, dict)
            for algorithm, parameters in algorithm_params.items()
        ):
            raise ValueError("algorithm_params must map algorithm IDs to parameter objects.")
        if paradigm == "supervised":
            if "primary_algorithms" in payload and (
                not isinstance(payload["primary_algorithms"], list)
                or any(not isinstance(key, str) or key not in (algorithms or []) for key in payload["primary_algorithms"])
            ):
                raise ValueError("primary_algorithms must contain only selected algorithm IDs.")
            task = payload.get("task", "classification")
            if task is not None and task not in {"classification", "regression"}:
                raise ValueError("Supervised config task must be classification or regression.")
            roles = payload.get("roles")
            if roles is not None and (
                not isinstance(roles, dict)
                or any(not isinstance(column, str) or role not in {
                    "num", "cat", "kernel", "kernel_id", "drop", "target", "target_clf", "target_reg",
                    "group", "time", "split",
                } for column, role in roles.items())
            ):
                raise ValueError("Supervised config roles must map column names to supported roles.")
            if algorithms and not allow_unknown_algorithms:
                task_algorithms = {
                    item["id"] for item in discover()["algorithms"]
                    if item["learning_paradigm"] == "supervised"
                    and (task is None or item["task_type"] == task)
                }
                unknown = sorted(set(algorithms) - task_algorithms)
                if unknown:
                    raise ValueError("Unsupported Supervised algorithm for the selected task: " + ", ".join(unknown))
        elif paradigm == "unsupervised":
            if not isinstance(algorithms, list) or not algorithms:
                raise ValueError("Unsupervised config must contain at least one algorithm.")
            if payload.get("task_type") not in {"clustering", "dimensionality_reduction", "anomaly_detection"}:
                raise ValueError("Unsupervised config task_type must be clustering, dimensionality_reduction, or anomaly_detection.")
            if payload.get("reference_column") is not None and (
                not isinstance(payload["reference_column"], str) or not payload["reference_column"].strip()
            ):
                raise ValueError("Unsupervised reference_column must be a non-empty column name.")
        elif paradigm == "semi_supervised":
            if not isinstance(algorithms, list) or not algorithms:
                raise ValueError("Semi-supervised config must contain at least one algorithm.")
            if payload.get("task_type", "classification") != "classification":
                raise ValueError("Semi-supervised execution currently supports classification only.")
            ratio = payload.get("labeled_ratio", 0.3)
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0.05 <= ratio <= 0.95:
                raise ValueError("Semi-supervised labeled_ratio must be between 0.05 and 0.95.")
            roles = payload.get("roles")
            if roles is not None and (
                not isinstance(roles, dict)
                or any(not isinstance(column, str) or role not in {
                    "num", "cat", "feature", "target", "target_clf",
                } for column, role in roles.items())
            ):
                raise ValueError("Semi-supervised roles must map column names to supported feature/target roles.")
        elif paradigm == "self_supervised":
            if not isinstance(algorithms, list) or not algorithms or not isinstance(payload.get("feature_columns"), list) or not payload["feature_columns"]:
                raise ValueError("Self-supervised config must include algorithms and non-empty feature_columns lists.")
            if len(set(payload["feature_columns"])) != len(payload["feature_columns"]) or any(
                not isinstance(column, str) or not column for column in payload["feature_columns"]
            ):
                raise ValueError("Self-supervised feature_columns must contain unique column names.")
            if not isinstance(payload.get("algorithm_params", {}), dict):
                raise ValueError("Self-supervised algorithm_params must be a JSON object.")
        elif paradigm == "reinforcement":
            if not isinstance(algorithms, list) or not algorithms:
                raise ValueError("Reinforcement config must contain at least one agent.")
            if payload.get("task_type", "value_based") != "value_based":
                raise ValueError("Reinforcement execution currently supports value_based agents only.")
            environment = payload.get("environment", {})
            if not isinstance(environment, dict):
                raise ValueError("Reinforcement environment must be a JSON object.")
            if environment.get("type", "GridWorld") != "GridWorld":
                raise ValueError("Only supported GridWorld environment configurations can be imported.")
            for key in ("rows", "columns"):
                value = environment.get(key, 4)
                if isinstance(value, bool) or not isinstance(value, int) or not 2 <= value <= 20:
                    raise ValueError(f"GridWorld {key} must be an integer from 2 to 20.")
            if "episodes" in payload and (
                isinstance(payload["episodes"], bool)
                or not isinstance(payload["episodes"], int)
                or not 1 <= payload["episodes"] <= 100000
            ):
                raise ValueError("Reinforcement episodes must be an integer from 1 to 100000.")
            if "evaluation_episodes" in payload and (
                isinstance(payload["evaluation_episodes"], bool)
                or not isinstance(payload["evaluation_episodes"], int)
                or not 1 <= payload["evaluation_episodes"] <= 100000
            ):
                raise ValueError("Reinforcement evaluation_episodes must be an integer from 1 to 100000.")
            if "max_steps_per_episode" in payload and (
                isinstance(payload["max_steps_per_episode"], bool)
                or not isinstance(payload["max_steps_per_episode"], int)
                or not 1 <= payload["max_steps_per_episode"] <= 10000
            ):
                raise ValueError("Reinforcement max_steps_per_episode must be an integer from 1 to 10000.")
        if paradigm != "supervised" and not allow_unknown_algorithms:
            known_algorithms = {
                item["id"] for item in discover()["algorithms"]
                if item["learning_paradigm"] == paradigm
            }
            unknown = sorted(set(algorithms or []) - known_algorithms)
            if unknown:
                raise ValueError("Unsupported algorithm for this page: " + ", ".join(unknown))
    else:
        models = payload.get("models", payload.get("results"))
        if not isinstance(models, list):
            raise ValueError("Results file must contain a models or results array.")
        if any(
            not isinstance(model, dict)
            or not isinstance(model.get("algorithm_id", model.get("algorithm", model.get("id"))), str)
            or not model.get("algorithm_id", model.get("algorithm", model.get("id")))
            for model in models
        ):
            raise ValueError("Every result model must be an object with an algorithm identifier.")
        for model in models:
            model_paradigm = model.get("learning_paradigm", model.get("paradigm"))
            if model_paradigm is not None and model_paradigm != paradigm:
                raise ValueError("Result models cannot include another learning paradigm.")
    return payload


def validate_dataset_upload(uploaded):
    dataset_extension(uploaded.filename)


def load_stored_dataset(dataset_id, paradigm, owner=None):
    stored = dataset_store.get_dataset(dataset_id, paradigm, owner=_model_session_scope() if owner is None else owner)
    if not stored:
        return None
    path, metadata = stored
    frame = dataset_store.get_cached_frame(dataset_id, paradigm, path)
    if frame is None:
        with path.open("rb") as saved_file:
            frame = load_dataset(saved_file, metadata["filename"])
        dataset_store.cache_frame(dataset_id, paradigm, path, frame)
    return frame, metadata


def _finite_stat(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if np.isfinite(result) else None


def dataset_preview(frame, filename, dataset_id=None):
    columns = []
    statistics = {}
    numeric_columns = [
        column for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column].dtype)
        and not pd.api.types.is_bool_dtype(frame[column].dtype)
    ][:20]
    for column in frame.columns:
        series = frame[column]
        distinct_count = int(series.nunique(dropna=True))
        distinct = series.drop_duplicates().head(4)
        values = ["(missing)" if bool(series.isna().loc[index]) else str(value) for index, value in distinct.items()]
        if series.isna().any() and not series.isna().all() and "(missing)" not in values:
            values.append("(missing)")
        class_counts = (series.value_counts(dropna=True, sort=True)
                        if distinct_count <= MAX_PREVIEW_CLASS_CARDINALITY else None)
        class_limit = 20
        top_class_counts = class_counts.head(class_limit) if class_counts is not None else pd.Series(dtype=int)
        class_distribution = {
            "available": class_counts is not None,
            "top_values": [{"value": str(value), "count": int(count)} for value, count in top_class_counts.items()],
            "other_count": int(max(0, int(class_counts.sum()) - int(top_class_counts.sum())))
            if class_counts is not None else int(series.notna().sum()),
            "truncated": class_counts is None or len(class_counts) > class_limit,
            "minimum_class_count": int(class_counts.min()) if class_counts is not None and len(class_counts) else None,
            "maximum_class_count": int(class_counts.max()) if class_counts is not None and len(class_counts) else None,
            "imbalance_ratio": (float(class_counts.max() / class_counts.min())
                                if class_counts is not None and len(class_counts) and class_counts.min() > 0 else None),
        }
        numeric_values = pd.to_numeric(series, errors="coerce")
        finite_numeric_count = int(np.isfinite(numeric_values.to_numpy(dtype=float, na_value=np.nan)).sum())
        columns.append({
            "name": str(column),
            "dtype": str(series.dtype),
            "detected_type": "Numeric" if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype) else "Categorical",
            "missing_values": int(series.isna().sum()),
            "missing_ratio": float(series.isna().mean()) if len(series) else 0.0,
            "numeric_value_count": finite_numeric_count,
            "non_missing_unique_count": distinct_count,
            "minimum_class_count": int(series.value_counts(dropna=True).min()) if series.notna().any() else 0,
            "distinct_values": values[:5],
            "distinct_values_truncated": distinct_count > 4,
            "class_distribution": class_distribution,
            "sample": [None if bool(series.isna().iloc[index]) else str(value) for index, value in enumerate(series.head(3).tolist())]
        })
        if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            numeric = numeric[np.isfinite(numeric.to_numpy(dtype=float))]
            raw_numeric = pd.to_numeric(series, errors="coerce")
            finite_mask = np.isfinite(raw_numeric.to_numpy(dtype=float, na_value=np.nan))
            quantiles = numeric.quantile([0.25, 0.5, 0.75]) if len(numeric) else {}
            if len(numeric) > 1 and numeric.nunique() > 1:
                histogram_counts, histogram_edges = np.histogram(numeric.to_numpy(dtype=float), bins=8)
                histogram = [int(value) for value in histogram_counts]
                histogram_bins = [
                    {"start": float(histogram_edges[index]), "end": float(histogram_edges[index + 1]),
                     "count": int(histogram_counts[index])}
                    for index in range(len(histogram_counts))
                ]
            elif len(numeric):
                histogram = [int(len(numeric))]
                histogram_bins = [{"start": float(numeric.iloc[0]), "end": float(numeric.iloc[0]),
                                   "count": int(len(numeric))}]
            else:
                histogram = []
                histogram_bins = []
            q25 = _finite_stat(quantiles.loc[0.25]) if len(numeric) else None
            q75 = _finite_stat(quantiles.loc[0.75]) if len(numeric) else None
            iqr = q75 - q25 if q25 is not None and q75 is not None else None
            lower_fence = q25 - 1.5 * iqr if iqr is not None else None
            upper_fence = q75 + 1.5 * iqr if iqr is not None else None
            outliers = ((numeric < lower_fence) | (numeric > upper_fence)) if iqr is not None else pd.Series(False, index=numeric.index)
            inlier_values = numeric[~outliers]
            outlier_count = int(outliers.sum())
            statistics[str(column)] = {
                "kind": "numeric", "count": int(numeric.count()),
                "missing_count": int(series.isna().sum()),
                "missing_ratio": _finite_stat(series.isna().mean()) if len(series) else 0.0,
                "invalid_numeric_count": int((series.notna().to_numpy() & ~finite_mask).sum()),
                "zero_count": int((numeric == 0).sum()),
                "distinct": int(numeric.nunique(dropna=True)),
                "constant": bool(len(numeric) > 0 and numeric.nunique(dropna=True) == 1),
                "mean": _finite_stat(numeric.mean()) if len(numeric) else None,
                "std": _finite_stat(numeric.std()) if len(numeric) > 1 else None,
                "population_std": _finite_stat(numeric.std(ddof=0)) if len(numeric) else None,
                "variance": _finite_stat(numeric.var()) if len(numeric) > 1 else None,
                "population_variance": _finite_stat(numeric.var(ddof=0)) if len(numeric) else None,
                "skewness": _finite_stat(numeric.skew()) if len(numeric) > 2 and numeric.nunique() > 1 else None,
                "kurtosis_excess": _finite_stat(numeric.kurt()) if len(numeric) > 3 and numeric.nunique() > 1 else None,
                "min": _finite_stat(numeric.min()) if len(numeric) else None,
                "q25": q25,
                "median": _finite_stat(quantiles.loc[0.5]) if len(numeric) else None,
                "q75": q75,
                "max": _finite_stat(numeric.max()) if len(numeric) else None,
                "histogram": [int(value) for value in histogram],
                "histogram_bins": histogram_bins,
                "outlier_count_iqr_1_5": outlier_count,
                "outlier_rule": "outside 1.5 × IQR fences",
                "lower_whisker": _finite_stat(inlier_values.min()) if len(inlier_values) else None,
                "upper_whisker": _finite_stat(inlier_values.max()) if len(inlier_values) else None,
            }
        else:
            all_counts = class_counts
            counts = all_counts.head(20) if all_counts is not None else pd.Series(dtype=int)
            probabilities = all_counts / all_counts.sum() if all_counts is not None and all_counts.sum() else pd.Series(dtype=float)
            rare_cutoff = max(5, int(np.ceil(0.01 * len(series))))
            statistics[str(column)] = {
                "kind": "categorical", "count": int(series.notna().sum()),
                "distinct": distinct_count,
                "missing_count": int(series.isna().sum()),
                "missing_ratio": float(series.isna().mean()) if len(series) else 0.0,
                "constant": bool(series.notna().any() and distinct_count == 1),
                "most_frequent": str(all_counts.index[0]) if all_counts is not None and len(all_counts) else None,
                "entropy_bits": float(-(probabilities * np.log2(probabilities)).sum()) if len(probabilities) else None,
                "rare_category_cutoff": rare_cutoff,
                "rare_category_count": int((all_counts < rare_cutoff).sum()) if all_counts is not None else None,
                "top_values": [{"value": str(value), "count": int(count)} for value, count in counts.items()],
                "other_count": int(max(0, int(all_counts.sum()) - int(counts.sum())))
                if all_counts is not None else int(series.notna().sum()),
                "top_values_truncated": all_counts is None or len(all_counts) > len(counts),
                "distribution_available": all_counts is not None,
                "imbalance_ratio": class_distribution["imbalance_ratio"],
            }
    if numeric_columns:
        sample_count = min(300, len(frame))
        sampled = frame[numeric_columns].sample(n=sample_count, random_state=42) if sample_count else frame[numeric_columns].head(0)
        numeric_sample = sampled.astype(object).where(np.isfinite(sampled.to_numpy(dtype=float)), None)
        exploration_sample = {
            "sampled": sample_count < len(frame),
            "total_rows": int(len(frame)),
            "rows_used": int(sample_count),
            "columns": [str(column) for column in numeric_columns],
            "values": numeric_sample.to_numpy().tolist(),
        }
    else:
        exploration_sample = {"sampled": False, "total_rows": int(len(frame)), "rows_used": 0,
                              "columns": [], "values": []}
    ranking_columns = list(frame.columns[:MAX_RANKING_SAMPLE_COLUMNS])
    ranking_count = min(MAX_RANKING_SAMPLE_ROWS, len(frame))
    ranking_frame = frame[ranking_columns].sample(n=ranking_count, random_state=42) if ranking_count else frame[ranking_columns].head(0)
    truncated_ranking_columns = []
    ranking_values = []
    for _, row in ranking_frame.iterrows():
        values = []
        for column, value in row.items():
            if isinstance(value, (dict, list, tuple, set)):
                text_value = str(value)
                if len(text_value) > MAX_RANKING_SAMPLE_VALUE_LENGTH:
                    truncated_ranking_columns.append(str(column))
                values.append(text_value[:MAX_RANKING_SAMPLE_VALUE_LENGTH])
            elif value is None or bool(pd.isna(value)):
                values.append(None)
            elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) and not np.isfinite(value):
                values.append(None)
            elif isinstance(value, (str, bytes)):
                text_value = value.decode(errors="replace") if isinstance(value, bytes) else value
                if len(text_value) > MAX_RANKING_SAMPLE_VALUE_LENGTH:
                    truncated_ranking_columns.append(str(column))
                values.append(text_value[:MAX_RANKING_SAMPLE_VALUE_LENGTH])
            elif isinstance(value, np.generic):
                values.append(value.item())
            else:
                values.append(value)
        ranking_values.append(values)
    ranking_sample = {
        "sampled": ranking_count < len(frame),
        "total_rows": int(len(frame)),
        "rows_used": int(ranking_count),
        "columns": [str(column) for column in ranking_columns],
        "values": ranking_values,
        "source_row_ids": [str(index)[:100] for index in ranking_frame.index],
        "truncated_columns": sorted(set(truncated_ranking_columns)),
        "columns_truncated": len(frame.columns) > len(ranking_columns),
    }
    result = {
        "filename": filename,
        "format": Path(filename or "").suffix.lstrip(".").upper(),
        "rows": int(len(frame)),
        "total_rows": int(len(frame)),
        "total_columns": int(len(frame.columns)),
        "missing_values": int(frame.isna().sum().sum()),
        "statistics": statistics,
        "exploration_sample": exploration_sample,
        "ranking_sample": ranking_sample,
        "sample": frame.head(5).astype(object).where(frame.head(5).notna(), None).to_dict(orient="records"),
        "columns": columns
    }
    if dataset_id:
        result["dataset_id"] = dataset_id
    return result


def dataset_editor_payload(frame, filename, dataset_id):
    """Return complete tabular contents only after an explicit editor request."""
    rows, columns = frame.shape
    if rows > MAX_EDITOR_ROWS or columns > MAX_EDITOR_COLUMNS or rows * columns > MAX_EDITOR_CELLS:
        raise DatasetEditorLimitError(
            f"The editor is limited to {MAX_EDITOR_ROWS:,} rows, {MAX_EDITOR_COLUMNS} columns, "
            f"and {MAX_EDITOR_CELLS:,} cells. This dataset has {rows:,} rows and {columns} columns; "
            "use the existing preview or create a smaller dataset."
        )
    if int(frame.memory_usage(index=False, deep=True).sum()) > MAX_EDITOR_FRAME_BYTES:
        raise DatasetEditorLimitError(
            "This dataset exceeds the browser editor's 8 MiB in-memory limit. Use the preview or a smaller dataset."
        )
    names = [str(column) for column in frame.columns]
    if len(set(names)) != len(names) or any(not name.strip() for name in names):
        raise ValueError("The editor requires unique, non-empty column names.")
    for column in frame.columns:
        if frame[column].map(lambda value: isinstance(value, (dict, list, tuple, set))).any():
            raise ValueError("Nested cell values cannot be edited as a table. Export or flatten the nested data first.")
    values = json.loads(frame.to_json(orient="values", date_format="iso", force_ascii=False, default_handler=str))
    payload = {
        "dataset_id": dataset_id,
        "filename": filename,
        "editor_data": {"columns": names, "rows": values},
        "preview": dataset_preview(frame, filename, dataset_id),
    }
    response_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(response_bytes) > MAX_EDITOR_RESPONSE_BYTES:
        raise DatasetEditorLimitError(
            "The complete editor data exceeds the 4 MiB response limit. Use the preview or a smaller dataset."
        )
    return response_bytes


@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "static"), "index.html")


@app.post("/api/preview")
def preview():
    paradigm = request.form.get("paradigm", "supervised")
    if paradigm != "supervised":
        return jsonify({"error": "Use the matching paradigm-specific dataset upload route."}), 400
    uploaded = request.files.get("dataset")
    if not uploaded:
        return jsonify({"error": "Choose a CSV, JSON, TXT, or XLSX dataset."}), 400
    try:
        validate_dataset_upload(uploaded)
        extension = Path(uploaded.filename or "").suffix.lower()
        dataset_id = dataset_store.save_upload(uploaded, extension, "supervised", owner=_model_session_scope(), quota=_account_quotas())
        stored = dataset_store.get_dataset(dataset_id, "supervised", owner=_model_session_scope())
        if not stored:
            raise ValueError("The uploaded dataset could not be stored. Please try again.")
        path, metadata = stored
        with path.open("rb") as saved_file:
            frame = load_dataset(saved_file, metadata["filename"])
        dataset_store.cache_frame(dataset_id, "supervised", path, frame)
        return jsonify(dataset_preview(frame, metadata["filename"], dataset_id))
    except ValueError as exc:
        message = str(exc)
        status = 507 if "storage is limited" in message.lower() or "quota reached" in message.lower() else 400
        if "dataset_id" in locals():
            dataset_store.remove_dataset(dataset_id, owner=_model_session_scope())
        return jsonify({"error": message}), status
    except Exception:
        if "dataset_id" in locals():
            dataset_store.remove_dataset(dataset_id, owner=_model_session_scope())
        return _unexpected_api_error("dataset preview and upload")


@app.post("/api/paradigms/<paradigm>/datasets")
def upload_paradigm_dataset(paradigm):
    if paradigm not in FILE_PARADIGMS:
        return jsonify({"error": "This learning paradigm does not accept tabular datasets."}), 400
    uploaded = request.files.get("dataset")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Choose a dataset file to upload."}), 400
    dataset_id = None
    try:
        validate_dataset_upload(uploaded)
        extension = Path(uploaded.filename).suffix.lower()
        dataset_id = dataset_store.save_upload(uploaded, extension, paradigm, owner=_model_session_scope(), quota=_account_quotas())
        stored = load_stored_dataset(dataset_id, paradigm)
        if not stored:
            raise ValueError("The uploaded dataset could not be stored for this paradigm.")
        frame, metadata = stored
        return jsonify(dataset_preview(frame, metadata["filename"], dataset_id))
    except ValueError as exc:
        message = str(exc)
        status = 507 if "storage is limited" in message.lower() or "quota reached" in message.lower() else 400
        if dataset_id:
            dataset_store.remove_dataset(dataset_id, owner=_model_session_scope())
        return jsonify({"error": message}), status
    except Exception:
        if dataset_id:
            dataset_store.remove_dataset(dataset_id, owner=_model_session_scope())
        return _unexpected_api_error("paradigm dataset upload")


@app.get("/api/paradigms/<paradigm>/datasets/<dataset_id>")
def get_paradigm_dataset(paradigm, dataset_id):
    if paradigm not in FILE_PARADIGMS:
        return jsonify({"error": "This learning paradigm does not accept tabular datasets."}), 400
    stored = load_stored_dataset(dataset_id, paradigm)
    if not stored:
        return jsonify({"error": f"Dataset is missing or does not belong to {paradigm}."}), 404
    try:
        frame, metadata = stored
        if request.args.get("include_data", "").lower() in {"1", "true", "yes"}:
            serialized = dataset_editor_payload(frame, metadata["filename"], metadata["id"])
            return Response(serialized, content_type="application/json; charset=utf-8")
        return jsonify(dataset_preview(frame, metadata["filename"], metadata["id"]))
    except DatasetEditorLimitError as exc:
        return jsonify({"error": str(exc)}), 413
    except Exception:
        return _unexpected_api_error("paradigm dataset restore")


@app.post("/api/paradigms/<paradigm>/validate-import")
def validate_paradigm_import(paradigm):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Import validation requires a JSON object."}), 400
    try:
        kind = data.get("kind")
        payload = validate_paradigm_file(paradigm, kind, data.get("payload"))
        return jsonify({"valid": True, "learning_paradigm": paradigm, "kind": kind, "payload": payload})
    except (ValueError, TypeError, AttributeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/paradigms/<paradigm>/export")
def export_paradigm_file(paradigm):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Export requires a JSON object."}), 400
    try:
        kind = data.get("kind")
        payload = validate_paradigm_file(paradigm, kind, data.get("payload"))
        exported = dict(payload)
        exported["learning_paradigm"] = paradigm
        exported.setdefault("schema_version", "1.0")
        filename = f"{paradigm}_{'config' if kind == 'config' else 'results'}.json"
        content = json.dumps(exported, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        response = app.response_class(
            BytesIO(content).getvalue(),
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
        return response
    except (ValueError, TypeError, AttributeError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/paradigms/reinforcement/environment")
def import_reinforcement_environment():
    uploaded = request.files.get("environment")
    if not uploaded or Path(uploaded.filename or "").suffix.lower() != ".json":
        return jsonify({"error": "Import a supported GridWorld environment definition as a JSON file."}), 400
    try:
        environment = json.loads(uploaded.stream.read().decode("utf-8-sig"))
        if not isinstance(environment, dict) or environment.get("type") != "GridWorld":
            raise ValueError("Environment type must be GridWorld; Python environment uploads are not supported.")
        rows = environment.get("rows", 4)
        columns = environment.get("columns", 4)
        if any(isinstance(value, bool) or not isinstance(value, int) or not 2 <= value <= 20 for value in (rows, columns)):
            raise ValueError("GridWorld rows and columns must be integers from 2 to 20.")
        return jsonify({"learning_paradigm": "reinforcement", "environment": {
            "type": "GridWorld", "rows": rows, "columns": columns,
        }})
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/datasets/<dataset_id>")
def restore_dataset(dataset_id):
    stored = load_stored_dataset(dataset_id, "supervised")
    if not stored:
        return jsonify({"error": "The saved dataset is no longer available. Upload it again to continue."}), 404
    try:
        frame, metadata = stored
        if request.args.get("include_data", "").lower() in {"1", "true", "yes"}:
            serialized = dataset_editor_payload(frame, metadata["filename"], metadata["id"])
            return Response(serialized, content_type="application/json; charset=utf-8")
        return jsonify(dataset_preview(frame, metadata["filename"], metadata["id"]))
    except DatasetEditorLimitError as exc:
        return jsonify({"error": str(exc)}), 413
    except Exception:
        return _unexpected_api_error("dataset restore")


@app.get("/api/datasets")
def list_saved_datasets():
    owner = _model_session_scope()
    protected = background_jobs.referenced_dataset_ids(owner)
    datasets = dataset_store.list_datasets(owner=owner, protected_ids=protected)
    storage_bytes = sum(item["size_bytes"] for item in datasets)
    quotas = _account_quotas()
    global_bytes, global_count = dataset_store._stored_usage()
    return jsonify({"datasets": datasets, "usage": {"count": len(datasets), "storage_bytes": storage_bytes,
        "global_count": global_count, "global_storage_bytes": global_bytes,
        "max_count_global": dataset_store.MAX_DATASETS, "max_storage_bytes_global": dataset_store.MAX_STORAGE_BYTES,
        "max_count_owned": quotas["datasets"], "max_storage_bytes_owned": quotas["dataset_bytes"]}})


@app.delete("/api/datasets/<dataset_id>")
def delete_saved_dataset(dataset_id):
    owner = _model_session_scope()
    try:
        if not dataset_store.remove_dataset(dataset_id, owner=owner,
                                            protected_ids=background_jobs.referenced_dataset_ids(owner)):
            return jsonify({"error": "Dataset not found or it belongs to another account/session."}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    return jsonify({"deleted": True, "dataset_id": dataset_id})


@app.post("/api/benchmark")
@bounded_benchmark_slot(_BENCHMARK_SEMAPHORE)
@account_benchmark_slot
def benchmark():
    uploaded = request.files.get("dataset")
    external_uploaded = request.files.get("test_dataset")
    dataset_id = request.form.get("dataset_id")
    if not uploaded and not dataset_id:
        return jsonify({"error": "Choose a dataset before running the benchmark."}), 400
    try:
        config = json.loads(request.form.get("config", "{}"))
        validate_paradigm_file("supervised", "config", config, allow_unknown_algorithms=True)
        if uploaded and uploaded.filename:
            validate_dataset_upload(uploaded)
            frame = load_dataset(uploaded.stream, uploaded.filename)
        else:
            stored = load_stored_dataset(dataset_id, "supervised")
            if not stored:
                return jsonify({"error": "The saved dataset is no longer available. Upload it again to continue."}), 404
            frame, _metadata = stored
        external_test_frame = None
        if external_uploaded and external_uploaded.filename:
            validate_dataset_upload(external_uploaded)
            external_test_frame = load_dataset(external_uploaded.stream, external_uploaded.filename)
        return jsonify(run_benchmark(
            frame, config, external_test_frame=external_test_frame,
            artifact_owner=_model_session_scope(),
        ))
    except Exception as exc:
        app.logger.exception("Benchmark execution failed")
        if isinstance(exc, (ValueError, TypeError)):
            payload = {"error": str(exc)}
            if isinstance(getattr(exc, "response", None), dict):
                payload.update(exc.response)
            return jsonify(payload), 400
        return jsonify({"error": "Benchmark execution failed. Review the configuration and try again."}), 500


@app.post("/api/unsupervised")
@bounded_benchmark_slot(_BENCHMARK_SEMAPHORE)
@account_benchmark_slot
def unsupervised_benchmark():
    try:
        payload = request.get_json(silent=True) or {}
        config = payload.get("config", payload)
        validate_paradigm_file("unsupervised", "config", config, allow_unknown_algorithms=True)
        uploaded = request.files.get("dataset")
        dataset_id = payload.get("dataset_id") if not uploaded else None
        if uploaded:
            frame = load_dataset(uploaded.stream, uploaded.filename)
        elif dataset_id:
            stored = load_stored_dataset(dataset_id, "unsupervised")
            if not stored:
                return jsonify({"error": "The saved dataset is no longer available."}), 404
            frame, _metadata = stored
        else:
            frame = pd.DataFrame(payload.get("data", {}))
            if frame.empty:
                return jsonify({"error": "Choose a dataset for unsupervised learning."}), 400
        return jsonify(run_unsupervised(frame, config, artifact_owner=_model_session_scope()))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return _unexpected_api_error("unsupervised benchmark execution")


@app.post("/api/semi-supervised")
@bounded_benchmark_slot(_BENCHMARK_SEMAPHORE)
@account_benchmark_slot
def semi_supervised_benchmark():
    try:
        payload = request.get_json(silent=True) or {}
        config = payload.get("config", payload)
        validate_paradigm_file("semi_supervised", "config", config, allow_unknown_algorithms=True)
        uploaded = request.files.get("dataset")
        dataset_id = payload.get("dataset_id")
        if uploaded:
            frame = load_dataset(uploaded.stream, uploaded.filename)
        elif dataset_id:
            stored = load_stored_dataset(dataset_id, "semi_supervised")
            if not stored:
                return jsonify({"error": "The saved dataset is no longer available."}), 404
            frame, _metadata = stored
        else:
            frame = pd.DataFrame(payload.get("data", {}))
            if frame.empty:
                return jsonify({"error": "Choose a dataset for semi-supervised learning."}), 400
        return jsonify(run_semi_supervised(frame, config, artifact_owner=_model_session_scope()))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return _unexpected_api_error("semi-supervised benchmark execution")


@app.post("/api/self-supervised")
@bounded_benchmark_slot(_BENCHMARK_SEMAPHORE)
@account_benchmark_slot
def self_supervised_benchmark():
    try:
        payload = request.get_json(silent=True) or {}
        config = payload.get("config", payload)
        validate_paradigm_file("self_supervised", "config", config, allow_unknown_algorithms=True)
        pretraining_id = payload.get("pretraining_dataset_id")
        if not pretraining_id:
            return jsonify({"error": "Select a self-supervised pretraining dataset."}), 400
        stored = load_stored_dataset(pretraining_id, "self_supervised")
        if not stored:
            return jsonify({"error": "Pretraining dataset is missing or belongs to another learning page."}), 404
        pretraining_frame, _metadata = stored

        evaluation_frame = None
        evaluation_id = payload.get("evaluation_dataset_id")
        if evaluation_id:
            if evaluation_id == pretraining_id:
                return jsonify({"error": "Downstream evaluation requires a separate dataset upload."}), 400
            evaluation_stored = load_stored_dataset(evaluation_id, "self_supervised")
            if not evaluation_stored:
                return jsonify({"error": "Downstream evaluation dataset is missing or belongs to another learning page."}), 404
            evaluation_frame, _eval_metadata = evaluation_stored
        return jsonify(run_self_supervised(
            pretraining_frame, config, evaluation_frame,
            artifact_owner=_model_session_scope(),
        ))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return _unexpected_api_error("self-supervised benchmark execution")


@app.post("/api/reinforcement")
@bounded_benchmark_slot(_BENCHMARK_SEMAPHORE)
@account_benchmark_slot
def reinforcement_benchmark():
    try:
        payload = request.get_json(silent=True) or {}
        config = payload.get("config", payload)
        validate_paradigm_file("reinforcement", "config", config, allow_unknown_algorithms=True)
        declared = config.get("learning_paradigm", config.get("paradigm"))
        if declared != "reinforcement":
            raise ValueError("Reinforcement configuration must declare learning_paradigm='reinforcement'.")
        return jsonify(run_reinforcement(config, artifact_owner=_model_session_scope()))
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return _unexpected_api_error("reinforcement benchmark execution")


@app.post("/api/statistical-analysis")
def statistical_analysis():
    """Run one explicitly requested, bounded analysis of existing numeric results."""
    if request.content_length is not None and request.content_length > 128 * 1024:
        return jsonify({"error": "Statistical analysis payload exceeds 128 KiB. Send only the bounded measurement matrix and settings."}), 413
    if not _STATISTICAL_ANALYSIS_SEMAPHORE.acquire(blocking=False):
        return jsonify({"error": "Another statistical analysis is running. Try this bounded analysis again shortly."}), 429
    try:
        payload = request.get_json(silent=True)
        return jsonify(analyze_statistics(payload))
    except StatisticalInputError as exc:
        return jsonify({"error": str(exc)}), 400
    except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
        return jsonify({"error": f"Statistical analysis could not be computed safely: {exc}"}), 400
    finally:
        _STATISTICAL_ANALYSIS_SEMAPHORE.release()


@app.get("/api/models")
def list_models():
    owner = _model_session_scope()
    summaries = []
    summary_fields = (
        "model_id", "name", "description", "algorithm_id", "algorithm_name",
        "learning_paradigm", "task", "dataset", "training_timestamp", "expires_at",
        "artifact_size_bytes", "training_seconds", "training_rows", "feature_order",
        "features", "target", "final_tuning",
    )
    for item in model_store.list_models(owner):
        summaries.append({key: item[key] for key in summary_fields if key in item})
    catalog_capabilities = model_capabilities()
    return jsonify({
        "models": summaries,
        "capabilities": catalog_capabilities,
        "explainability": explanation_capabilities(catalog_capabilities),
        "limits": {
            "models_per_session": min(model_store.MAX_MODELS_PER_SESSION, _account_quotas()["models"]),
            "artifact_bytes": model_store.MAX_ARTIFACT_BYTES,
            "storage_bytes": model_store.MAX_TOTAL_ARTIFACT_BYTES,
            "ttl_seconds": model_store.MODEL_TTL_SECONDS,
            "inference_rows": MAX_INFERENCE_ROWS,
            "soft_fit_units": SOFT_WORKLOAD_FIT_LIMIT,
            "hard_fit_units": HARD_WORKLOAD_FIT_LIMIT,
        },
    })


@app.post("/api/models/<model_id>/explain")
def explain_retained_model(model_id):
    if request.content_length is not None and request.content_length > 16 * 1024:
        return jsonify({"error": "Explanation configuration exceeds 16 KiB."}), 413
    if not _MODEL_EXPLANATION_SEMAPHORE.acquire(blocking=False):
        return jsonify({"error": "An explanation is already running. Try again after it finishes."}), 429
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
            return jsonify({"error": "Explanation request must contain a config object."}), 400
        owner = _model_session_scope()
        loaded = model_store.load_trusted(owner, model_id)
        if loaded is None:
            return jsonify({"error": "Model is unavailable, expired, or belongs to another account/session."}), 404
        metadata, estimator = loaded
        dataset_id = (metadata.get("dataset") or {}).get("id")
        if not isinstance(dataset_id, str) or not dataset_id:
            return jsonify({"error": "The retained model has no associated authorized source dataset for explanations."}), 409
        stored = load_stored_dataset(dataset_id, "supervised")
        if stored is None:
            return jsonify({"error": "The model's source dataset expired or is unavailable. Re-upload it and train a retained model before explaining."}), 409
        frame, _dataset_metadata = stored
        result = explain_fitted_model(owner, model_id, estimator, metadata, frame, payload["config"])
        return jsonify(result)
    except ExplanationError as exc:
        return jsonify({"error": str(exc)}), 400
    except model_store.ModelStoreError as exc:
        return jsonify({"error": str(exc)}), 409
    finally:
        _MODEL_EXPLANATION_SEMAPHORE.release()


@app.post("/api/models/train-final")
@bounded_benchmark_slot(_BENCHMARK_SEMAPHORE)
@account_benchmark_slot
def create_final_model():
    if request.content_length is not None and request.content_length > 256 * 1024:
        return jsonify({"error": "Final-model configuration exceeds 256 KiB."}), 413
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Final-model request must be a JSON object."}), 400
    algorithm_id = payload.get("algorithm_id")
    dataset_id = payload.get("dataset_id")
    config = payload.get("config")
    name = payload.get("name", "")
    description = payload.get("description", "")
    if not isinstance(algorithm_id, str) or not algorithm_id or not isinstance(dataset_id, str) or not dataset_id:
        return jsonify({"error": "Select one algorithm and an existing uploaded training dataset."}), 400
    if not isinstance(name, str) or not name.strip() or len(name) > 120 or not isinstance(description, str) or len(description) > 2_000:
        return jsonify({"error": "Model name is required (up to 120 characters); description is limited to 2,000 characters."}), 400
    try:
        validate_paradigm_file("supervised", "config", config)
        selected = config.get("algorithms", [])
        if algorithm_id not in selected:
            raise ValueError("The selected final-model algorithm must be part of the reviewed benchmark configuration.")
        owner = _model_session_scope()
        if len(model_store.list_models(owner)) >= min(model_store.MAX_MODELS_PER_SESSION, _account_quotas()["models"]):
            return jsonify({"error": "The account model quota is reached. Delete a retained model before training another."}), 409
        storage = model_store.stats()
        if storage["models"] >= model_store.MAX_MODELS or storage["artifact_bytes"] >= model_store.MAX_TOTAL_ARTIFACT_BYTES:
            return jsonify({"error": "The server's bounded model storage is full. Delete an existing artifact or wait for one to expire before training."}), 409
        stored = load_stored_dataset(dataset_id, "supervised")
        if not stored:
            return jsonify({"error": "The training dataset is missing or expired. Upload it again before training a final model."}), 404
        frame, dataset_metadata = stored
        result = train_final_model(
            frame, config, algorithm_id, owner,
            name=name, description=description,
            dataset_name=dataset_metadata.get("filename"),
            dataset_id=dataset_id,
            benchmark_evidence=_benchmark_evidence(payload.get("benchmark_result"), algorithm_id),
            quota=_account_quotas(),
        )
        return jsonify({"model": result}), 201
    except WorkloadConfirmationRequired as exc:
        response = {"error": str(exc), **exc.response}
        return jsonify(response), 409
    except model_store.ModelStoreError as exc:
        return jsonify({"error": str(exc)}), 413
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Final model training failed")
        return jsonify({"error": "Final-model training failed. Check the selected algorithm, configuration, and dataset."}), 500


@app.get("/api/models/<model_id>")
def model_detail(model_id):
    include_inspection = request.args.get("include_inspection", "").lower() in {"1", "true", "yes"}
    item = (
        model_store.load_trusted(_model_session_scope(), model_id)
        if include_inspection else model_store.get(_model_session_scope(), model_id)
    )
    if item is None:
        return jsonify({"error": "Model is unavailable, expired, or belongs to another browser session."}), 404
    metadata, estimator = item
    response = {"model": metadata}
    if include_inspection:
        fitted = estimator.named_steps.get("model", estimator) if hasattr(estimator, "named_steps") else estimator
        response["inspection"] = inspect_fitted(
            fitted, metadata.get("transformed_feature_names", metadata.get("feature_order", [])),
            algorithm_id=metadata.get("algorithm_id"),
            provenance=metadata.get("implementation_provenance"),
        )
        if hasattr(fitted, "tree_") and hasattr(fitted.tree_, "node_count"):
            import tree_visualization
            tree_artifact = tree_visualization.build_visualization(
                fitted, metadata.get("transformed_feature_names", metadata.get("feature_order", [])),
                metadata.get("algorithm_id"), metadata.get("task"),
            )
            if tree_artifact is not None:
                response["inspection"]["tree_data"] = tree_artifact
        response["inspection"]["provenance"] = "final deployable model"
    return jsonify(response)


@app.patch("/api/models/<model_id>")
def update_model(model_id):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or set(payload) - {"name", "description"} or not payload:
        return jsonify({"error": "Provide only a model name and/or description."}), 400
    name, description = payload.get("name"), payload.get("description")
    if name is not None and (not isinstance(name, str) or not name.strip() or len(name) > 120):
        return jsonify({"error": "Model name is required and limited to 120 characters."}), 400
    if description is not None and (not isinstance(description, str) or len(description) > 2_000):
        return jsonify({"error": "Model description is limited to 2,000 characters."}), 400
    item = model_store.update(_model_session_scope(), model_id, name=name.strip() if name is not None else None, description=description)
    if item is None:
        return jsonify({"error": "Model is unavailable, expired, or belongs to another browser session."}), 404
    return jsonify({"model": item})


@app.delete("/api/models/<model_id>")
def remove_model(model_id):
    if not model_store.delete(_model_session_scope(), model_id):
        return jsonify({"error": "Model is unavailable, expired, or belongs to another browser session."}), 404
    return jsonify({"deleted": True, "model_id": model_id})


@app.get("/api/models/<model_id>/download")
def download_model(model_id):
    item = model_store.get(_model_session_scope(), model_id)
    if item is None:
        return jsonify({"error": "Model is unavailable, expired, or belongs to another browser session."}), 404
    metadata, artifact = item
    from werkzeug.utils import secure_filename
    safe_name = secure_filename(metadata.get("name", "mlbench_model")) or "mlbench_model"
    response = Response(artifact, mimetype="application/octet-stream")
    response.headers.set("Content-Disposition", "attachment", filename=f"{safe_name}.pkl")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/models/<model_id>/predict")
def predict_final_model(model_id):
    if request.content_length is not None and request.content_length > 128 * 1024:
        return jsonify({"error": "Single prediction payload exceeds 128 KiB."}), 413
    if not _MODEL_INFERENCE_SEMAPHORE.acquire(blocking=False):
        return jsonify({"error": "Two model inferences are already running. Try again shortly."}), 429
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("values"), dict):
            return jsonify({"error": "Prediction request must contain a values object keyed by model feature name."}), 400
        include_neighbors = payload.get("include_neighbors", False)
        neighbor_count = payload.get("neighbor_count", 10)
        if not isinstance(include_neighbors, bool) or not isinstance(neighbor_count, int) or isinstance(neighbor_count, bool) or not 1 <= neighbor_count <= 20:
            return jsonify({"error": "Neighbor inspection must be a boolean and neighbor_count must be an integer from 1 to 20."}), 400
        result = predict_model_one(
            _model_session_scope(), model_id, payload["values"],
            include_neighbors=include_neighbors, neighbor_count=neighbor_count,
        )
        if result is None:
            return jsonify({"error": "Model is unavailable, expired, or belongs to another browser session."}), 404
        return jsonify(result)
    except (ValueError, TypeError, model_store.ModelStoreError) as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        _MODEL_INFERENCE_SEMAPHORE.release()


@app.post("/api/models/<model_id>/predict-batch")
def predict_final_model_batch(model_id):
    if request.content_length is not None and request.content_length > 9 * 1024 * 1024:
        return jsonify({"error": "Batch upload exceeds the 8 MiB file limit."}), 413
    if not _MODEL_INFERENCE_SEMAPHORE.acquire(blocking=False):
        return jsonify({"error": "Two model inferences are already running. Try again shortly."}), 429
    try:
        uploaded = request.files.get("dataset")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error": "Choose a CSV or Excel batch file."}), 400
        extension = dataset_extension(uploaded.filename)
        if extension not in {".csv", ".xlsx"}:
            return jsonify({"error": "Batch prediction accepts CSV and .xlsx Excel files."}), 400
        position = uploaded.stream.tell()
        uploaded.stream.seek(0, 2)
        size = uploaded.stream.tell()
        uploaded.stream.seek(position)
        if size > 8 * 1024 * 1024:
            return jsonify({"error": "Batch file exceeds the 8 MiB limit."}), 413
        if extension == ".xlsx":
            with zipfile.ZipFile(uploaded.stream) as workbook:
                expanded_size = sum(item.file_size for item in workbook.infolist())
            uploaded.stream.seek(0)
            if expanded_size > MAX_BATCH_EXPANDED_BYTES:
                return jsonify({"error": "Expanded Excel batch exceeds the 32 MiB safety limit. Reduce workbook contents before prediction."}), 413
        frame = load_dataset(uploaded.stream, uploaded.filename)
        result = predict_model_batch(
            _model_session_scope(), model_id, frame, request.form.get("target_column") or None,
            include_features=request.form.get("include_features") == "true",
        )
        if result is None:
            return jsonify({"error": "Model is unavailable, expired, or belongs to another browser session."}), 404
        return jsonify(result)
    except (ValueError, TypeError, model_store.ModelStoreError) as exc:
        return jsonify({"error": str(exc)}), 400
    except zipfile.BadZipFile:
        return jsonify({"error": "The Excel batch is not a valid .xlsx workbook."}), 400
    finally:
        _MODEL_INFERENCE_SEMAPHORE.release()


@app.post("/api/algorithms/refresh")
def refresh_algorithm_discovery():
    try:
        return jsonify(discover(refresh=True))
    except Exception:
        return _unexpected_api_error("algorithm discovery refresh")


@app.get("/api/discovery")
def algorithm_discovery():
    try:
        return jsonify(discover())
    except Exception:
        return _unexpected_api_error("algorithm discovery")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/visualizations/<run_id>/<algorithm_id>")
def get_tree_visualization(run_id, algorithm_id):
    owner = _model_session_scope()
    available = tree_visualization.contexts(run_id, algorithm_id, owner=owner)
    if not available:
        return jsonify({"error": "This fitted tree visualization is missing or has expired. Run the benchmark again to create it."}), 404
    repeat = request.args.get("repeat")
    fold = request.args.get("fold")
    if repeat is None and fold is None:
        return jsonify({"run_id": run_id, "algorithm_id": algorithm_id, "contexts": available})
    try:
        if repeat is None or fold is None:
            raise ValueError
        repeat_number = int(repeat)
        fold_number = int(fold)
        if repeat_number < 0 or fold_number < 1:
            raise ValueError
    except ValueError:
        return jsonify({"error": "Visualization repeat and fold identifiers are invalid."}), 400
    data = tree_visualization.get(run_id, algorithm_id, repeat_number, fold_number, owner=owner)
    if data is None:
        return jsonify({"error": "The requested fitted tree is unavailable or has expired. Choose another fold or repeat, or run the benchmark again."}), 404
    trees = data.get("trees")
    if not isinstance(trees, list) or not trees:
        if data.get("inspection_summary"):
            return jsonify({key: value for key, value in data.items() if key != "trees"})
        return jsonify({"error": "The saved artifact does not contain supported fitted model details."}), 404
    tree_index_raw = request.args.get("tree_index", "0")
    try:
        tree_index = int(tree_index_raw)
        if str(tree_index) != tree_index_raw or not 0 <= tree_index < len(trees):
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "Tree index must identify a tree in the selected fitted estimator."}), 400
    response = {key: value for key, value in data.items() if key != "trees"}
    response["tree"] = trees[tree_index]
    response["selected_tree_index"] = tree_index
    return jsonify(response)


def store_benchmark_report(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
        raise ValueError("Report data must contain the selected benchmark result.")
    models = payload["result"].get("models", payload["result"].get("results"))
    if not isinstance(models, list):
        raise ValueError("The benchmark result does not contain an algorithm results list.")
    metadata = payload.get("metadata", payload["result"].get("report_metadata", {}))
    if not isinstance(metadata, dict):
        raise ValueError("Report metadata must be a JSON object.")
    return benchmark_report_store.save({
        "result": payload["result"],
        "metadata": metadata,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }, owner=_model_session_scope() if has_request_context() else None)


@app.post("/reports")
def create_benchmark_report():
    raw_payload = request.form.get("payload")
    if not raw_payload:
        return jsonify({"error": "Report data is missing. Return to the benchmark results and try again."}), 400
    try:
        report_id = store_benchmark_report(json.loads(raw_payload))
    except benchmark_report_store.ReportTooLargeError as exc:
        return jsonify({"error": str(exc)}), 413
    except (json.JSONDecodeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return redirect(f"/benchmark-report.html?report_id={report_id}", code=303)


@app.post("/api/reports")
def create_benchmark_report_api():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Report data must be valid JSON."}), 400
    try:
        report_id = store_benchmark_report(payload)
    except benchmark_report_store.ReportTooLargeError as exc:
        return jsonify({"error": str(exc)}), 413
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"report_id": report_id}), 201


@app.get("/api/reports/<report_id>")
def get_benchmark_report(report_id):
    report = benchmark_report_store.get(report_id, owner=_model_session_scope())
    if report is None:
        return jsonify({"error": "This benchmark report is missing or has expired. Generate it again from the results page."}), 404

    result = report["result"]
    run_id = result.get("run_id")
    models = result.get("models", result.get("results", []))
    contexts = {}
    if run_id:
        for model in models:
            if not isinstance(model, dict):
                continue
            algorithm_id = model.get("algorithm") or model.get("algorithm_id")
            artifact_id = model.get("configuration_instance_id") or algorithm_id
            if model.get("status") == "success" and algorithm_id:
                retained = tree_visualization.contexts(run_id, artifact_id, owner=_model_session_scope())
                if retained or algorithm_id in tree_visualization.TREE_ALGORITHMS:
                    contexts[artifact_id] = retained
    return jsonify({"report": report, "visualization_contexts": contexts})


@app.get("/api/algorithms")
def algorithms():
    discovered = discover()
    algorithms = [
        {
            **item,
            "inspection_capabilities": inspection_capabilities(item),
            "task": item["task_type"],
            "paradigm": item["learning_paradigm"],
            "category": item.get("category", item["task_type"]),
            "supported_task_types": item.get(
                "supported_task_types", [item["task_type"]]
            ),
        }
        for item in discovered["algorithms"]
    ]
    return jsonify({
        "algorithms": algorithms,
        "families": discovered["families"],
        "discovery": discovered,
        "installed_versions": discovered.get("installed_versions", {}),
        "workload_limits": {
            "soft_fit_units": SOFT_WORKLOAD_FIT_LIMIT,
            "hard_fit_units": HARD_WORKLOAD_FIT_LIMIT,
            "gaussian_process_work": MAX_GAUSSIAN_PROCESS_WORK,
            "gaussian_process_kernel_bytes": MAX_GAUSSIAN_PROCESS_KERNEL_BYTES,
            "gaussian_process_prediction_work": MAX_GAUSSIAN_PROCESS_PREDICTION_WORK,
            "high_cost_warning_fit_units": HIGH_COST_WARNING_FIT_UNITS,
        },
    })


if __name__ == "__main__":
    host, port = server_bind_config()
    app.run(host=host, port=port, debug=False)
