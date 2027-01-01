"""Process-local CPU and benchmark concurrency limits for the Flask service."""
import os
from functools import wraps


def _bounded_environment_value(name, default, maximum):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(max(1, value), maximum)


MAX_ESTIMATOR_JOBS = _bounded_environment_value("MLBENCH_MAX_ESTIMATOR_JOBS", 2, 16)
MAX_CONCURRENT_BENCHMARKS = _bounded_environment_value("MLBENCH_MAX_CONCURRENT_BENCHMARKS", 1, 8)

# Set these before NumPy, SciPy, scikit-learn, or joblib load native runtimes.
for _variable in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ[_variable] = str(min(_bounded_environment_value(_variable, MAX_ESTIMATOR_JOBS, 64), MAX_ESTIMATOR_JOBS))


def bound_estimator_jobs(estimator):
    """Clamp estimator-level job counts and return requested/effective metadata."""
    get_params = getattr(estimator, "get_params", None)
    if not callable(get_params):
        return {"worker_limit": MAX_ESTIMATOR_JOBS, "requested": [], "effective": []}
    parameters = get_params(deep=True)
    requested = []
    effective = []
    updates = {}
    for name, value in parameters.items():
        if name.rsplit("__", 1)[-1] != "n_jobs" or isinstance(value, bool) or not isinstance(value, int):
            continue
        if value == -1:
            bounded = MAX_ESTIMATOR_JOBS
        elif value > 0:
            bounded = min(value, MAX_ESTIMATOR_JOBS)
        else:
            continue
        requested.append({"parameter": name, "value": value})
        effective.append({"parameter": name, "value": bounded})
        if bounded != value:
            updates[name] = bounded
    if updates:
        estimator.set_params(**updates)
    return {"worker_limit": MAX_ESTIMATOR_JOBS, "requested": requested, "effective": effective}


def bounded_benchmark_slot(semaphore):
    """Reject excess CPU-heavy requests instead of queuing more training in memory."""
    def decorate(handler):
        @wraps(handler)
        def wrapped(*args, **kwargs):
            if not semaphore.acquire(blocking=False):
                from flask import jsonify
                return jsonify({"error": "A benchmark is already running on this server. Wait for it to finish, then retry."}), 429
            try:
                return handler(*args, **kwargs)
            finally:
                semaphore.release()
        return wrapped
    return decorate
