import logging
import traceback
import uuid


SCHEMA_VERSION = "1.0"
logger = logging.getLogger(__name__)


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
    result = common_result(
        paradigm, task_type, algorithm_id, algorithm_id, status="error",
        execution_time=execution_time, configuration=configuration, errors=str(error),
    )
    result["traceback"] = "".join(
        traceback.format_exception(type(error), error, error.__traceback__)
    )
    return result


def run_result(paradigm, task_type, configuration, models, **details):
    successful = any(model.get("status") == "success" for model in models)
    result = {
        "schema_version": SCHEMA_VERSION,
        "run_id": uuid.uuid4().hex,
        "learning_paradigm": paradigm,
        "paradigm": paradigm,
        "task_type": task_type,
        "execution_status": "success" if successful else "error",
        "status": "success" if successful else "error",
        "configuration": configuration,
        "models": models,
    }
    result.update(details)
    return result
