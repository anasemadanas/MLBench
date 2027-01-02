import logging
import platform
import uuid
import re
import hashlib
import json

import numpy as np
import pandas as pd
import sklearn


SCHEMA_VERSION = "1.0"
logger = logging.getLogger(__name__)


def dataframe_fingerprint(frame):
    """Return a version-scoped content identity without exposing row values."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset fingerprint requires a pandas DataFrame.")
    schema = {
        "format": "mlbench-pandas-hash-v1",
        "pandas_version": pd.__version__,
        "shape": [int(frame.shape[0]), int(frame.shape[1])],
        "index_type": type(frame.index).__qualname__,
        "index_dtype": str(getattr(frame.index, "dtype", "multi")),
        "index_names": [None if name is None else str(name) for name in frame.index.names],
        "columns": [],
    }
    for position, column in enumerate(frame.columns):
        dtype = frame.dtypes.iloc[position]
        column_schema = {"type": type(column).__qualname__, "name": str(column), "dtype": str(dtype)}
        if isinstance(dtype, pd.CategoricalDtype):
            category_hashes = pd.util.hash_pandas_object(dtype.categories, index=False, categorize=True)
            column_schema["categorical_domain_sha256"] = hashlib.sha256(
                category_hashes.to_numpy(dtype="<u8", copy=False).tobytes()
            ).hexdigest()
            column_schema["categorical_ordered"] = bool(dtype.ordered)
        schema["columns"].append(column_schema)
    digest = hashlib.sha256(json.dumps(
        schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8"))
    index_hashes = pd.util.hash_pandas_object(frame.index, index=False, categorize=True)
    digest.update(index_hashes.to_numpy(dtype="<u8", copy=False).tobytes())
    for position in range(frame.shape[1]):
        column_hashes = pd.util.hash_pandas_object(frame.iloc[:, position], index=False, categorize=True)
        digest.update(column_hashes.to_numpy(dtype="<u8", copy=False).tobytes())
    return {
        "algorithm": "mlbench-pandas-hash-v1+sha256",
        "sha256": digest.hexdigest(),
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
    }


def public_error_message(error):
    message = " ".join(str(error or "").split())
    if re.search(r"\b[A-Za-z]:[\\/]|(?<!\w)/(?:[^/\s]+/)+", message):
        return "The algorithm failed while processing the data. Technical details were recorded in protected server logs."
    return message[:1_000] or "The algorithm failed without a public error message. Technical details were recorded in protected server logs."


def runtime_versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def common_result(paradigm, task_type, algorithm_id, algorithm_name, status="success",
                  execution_time=0.0, configuration=None, metrics=None, details=None, errors=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "algorithm_id": algorithm_id,
        "algorithm_name": algorithm_name,
        "algorithm": algorithm_id,
        "name": algorithm_name,
        "learning_paradigm": paradigm,
        "paradigm": paradigm,
        "task_type": task_type,
        "task": task_type,
        "execution_status": status,
        "status": status,
        "execution_time": float(execution_time),
        "configuration": configuration or {},
        "metrics": metrics or {},
        "detailed_results": details or {},
        "details": details or {},
        "errors": errors,
        "error": errors,
    }


def failed_result(paradigm, task_type, algorithm_id, execution_time, configuration, error):
    logger.error(
        "Algorithm %s failed during %s execution: %s",
        algorithm_id,
        paradigm,
        error,
        exc_info=(type(error), error, error.__traceback__),
    )
    algorithm_name = algorithm_id
    try:
        # Discovery is already cached during normal execution. Resolve the same
        # registered name used by successful results without adding an API call.
        from core.discovery import discover
        catalog = discover()
        algorithms = catalog.get("algorithms", []) if isinstance(catalog, dict) else catalog
        algorithm_name = next(
            (item.get("name") for item in algorithms if item.get("id") == algorithm_id),
            algorithm_id,
        )
    except Exception:
        pass
    result = common_result(
        paradigm, task_type, algorithm_id, algorithm_name, status="error",
        execution_time=execution_time, configuration=configuration, errors=public_error_message(error),
    )
    return result


def run_result(paradigm, task_type, configuration, models, *, run_id=None, **details):
    successful = any(model.get("status") == "success" for model in models)
    result = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id or uuid.uuid4().hex,
        "learning_paradigm": paradigm,
        "paradigm": paradigm,
        "task_type": task_type,
        "execution_status": "success" if successful else "error",
        "status": "success" if successful else "error",
        "configuration": configuration,
        "models": models,
        "runtime_versions": runtime_versions(),
    }
    result.update(details)
    return result
