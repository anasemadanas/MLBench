import os
import mimetypes
from flask import Flask, jsonify, redirect, request, send_from_directory
from data_loader import load_dataset
from benchmark import run_benchmark
import dataset_store
import tree_visualization
import benchmark_report_store
import json
import pandas as pd
from pathlib import Path
from core.discovery import discover
from core.unsupervised import run_unsupervised
from core.semi_supervised import run_semi_supervised
from core.reinforcement import run_reinforcement
from core.self_supervised import run_self_supervised
from core.common.data_formats import SUPPORTED_DATASET_EXTENSIONS, dataset_extension
from io import BytesIO

# Windows MIME databases do not consistently register the JavaScript module
# extension. Flask's static route uses this mapping for Content-Type.
mimetypes.add_type("text/javascript", ".mjs", strict=True)
app = Flask(__name__, static_folder="static", static_url_path="")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
DATASET_EXTENSIONS = SUPPORTED_DATASET_EXTENSIONS
FILE_PARADIGMS = {"supervised", "unsupervised", "semi_supervised", "self_supervised"}
ALL_PARADIGMS = FILE_PARADIGMS | {"reinforcement"}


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
            task = payload.get("task", "classification")
            if task is not None and task not in {"classification", "regression"}:
                raise ValueError("Supervised config task must be classification or regression.")
            roles = payload.get("roles")
            if roles is not None and (
                not isinstance(roles, dict)
                or any(not isinstance(column, str) or role not in {
                    "num", "cat", "drop", "target", "target_clf", "target_reg",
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
            if payload.get("task_type") not in {"clustering", "dimensionality_reduction"}:
                raise ValueError("Unsupervised config task_type must be clustering or dimensionality_reduction.")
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


def dataset_preview(frame, filename, dataset_id=None):
    columns = []
    for column in frame.columns:
        series = frame[column]
        distinct = series.drop_duplicates().head(4)
        values = ["(missing)" if bool(series.isna().loc[index]) else str(value) for index, value in distinct.items()]
        if series.isna().any() and not series.isna().all() and "(missing)" not in values:
            values.append("(missing)")
        columns.append({
            "name": str(column),
            "dtype": str(series.dtype),
            "detected_type": "Numeric" if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype) else "Categorical",
            "missing_values": int(series.isna().sum()),
            "numeric_value_count": int(pd.to_numeric(series, errors="coerce").notna().sum()),
            "non_missing_unique_count": int(series.nunique(dropna=True)),
            "minimum_class_count": int(series.value_counts(dropna=True).min()) if series.notna().any() else 0,
            "distinct_values": values[:5],
            "distinct_values_truncated": int(series.nunique(dropna=True)) > 4,
            "sample": [None if bool(series.isna().iloc[index]) else str(value) for index, value in enumerate(series.head(3).tolist())]
        })
    result = {
        "filename": filename,
        "format": Path(filename or "").suffix.lstrip(".").upper(),
        "rows": int(len(frame)),
        "total_rows": int(len(frame)),
        "total_columns": int(len(frame.columns)),
        "missing_values": int(frame.isna().sum().sum()),
        "sample": frame.head(5).astype(object).where(frame.head(5).notna(), None).to_dict(orient="records"),
        "columns": columns
    }
    if dataset_id:
        result["dataset_id"] = dataset_id
    return result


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
        dataset_id = dataset_store.save_upload(uploaded, extension, "supervised")
        stored = dataset_store.get_dataset(dataset_id)
        if not stored:
            raise ValueError("The uploaded dataset could not be stored. Please try again.")
        path, metadata = stored
        with path.open("rb") as saved_file:
            frame = load_dataset(saved_file, metadata["filename"])
        return jsonify(dataset_preview(frame, metadata["filename"], dataset_id))
    except Exception as exc:
        if "dataset_id" in locals():
            dataset_store.remove_dataset(dataset_id)
        return jsonify({"error": str(exc)}), 400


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
        dataset_id = dataset_store.save_upload(uploaded, extension, paradigm)
        stored = dataset_store.get_dataset(dataset_id, paradigm)
        if not stored:
            raise ValueError("The uploaded dataset could not be stored for this paradigm.")
        path, metadata = stored
        with path.open("rb") as saved_file:
            frame = load_dataset(saved_file, metadata["filename"])
        return jsonify(dataset_preview(frame, metadata["filename"], dataset_id))
    except Exception as exc:
        if dataset_id:
            dataset_store.remove_dataset(dataset_id)
        return jsonify({"error": str(exc)}), 400


@app.get("/api/paradigms/<paradigm>/datasets/<dataset_id>")
def get_paradigm_dataset(paradigm, dataset_id):
    if paradigm not in FILE_PARADIGMS:
        return jsonify({"error": "This learning paradigm does not accept tabular datasets."}), 400
    stored = dataset_store.get_dataset(dataset_id, paradigm)
    if not stored:
        return jsonify({"error": f"Dataset is missing or does not belong to {paradigm}."}), 404
    path, metadata = stored
    try:
        with path.open("rb") as saved_file:
            frame = load_dataset(saved_file, metadata["filename"])
        return jsonify(dataset_preview(frame, metadata["filename"], metadata["id"]))
    except Exception as exc:
        return jsonify({"error": f"Unable to restore the saved dataset: {exc}"}), 400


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
    stored = dataset_store.get_dataset(dataset_id, "supervised")
    if not stored:
        return jsonify({"error": "The saved dataset is no longer available. Upload it again to continue."}), 404
    path, metadata = stored
    try:
        with path.open("rb") as saved_file:
            frame = load_dataset(saved_file, metadata["filename"])
        return jsonify(dataset_preview(frame, metadata["filename"], metadata["id"]))
    except Exception as exc:
        return jsonify({"error": f"Unable to restore the saved dataset: {exc}"}), 400


@app.post("/api/benchmark")
def benchmark():
    uploaded = request.files.get("dataset")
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
            stored = dataset_store.get_dataset(dataset_id, "supervised")
            if not stored:
                return jsonify({"error": "The saved dataset is no longer available. Upload it again to continue."}), 404
            path, metadata = stored
            with path.open("rb") as saved_file:
                frame = load_dataset(saved_file, metadata["filename"])
        return jsonify(run_benchmark(frame, config))
    except Exception as exc:
        app.logger.exception("Benchmark execution failed")
        return jsonify({"error": str(exc)}), 400


@app.post("/api/unsupervised")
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
            stored = dataset_store.get_dataset(dataset_id, "unsupervised")
            if not stored:
                return jsonify({"error": "The saved dataset is no longer available."}), 404
            path, metadata = stored
            with path.open("rb") as saved_file:
                frame = load_dataset(saved_file, metadata["filename"])
        else:
            frame = pd.DataFrame(payload.get("data", {}))
            if frame.empty:
                return jsonify({"error": "Choose a dataset for unsupervised learning."}), 400
        return jsonify(run_unsupervised(frame, config))
    except Exception as exc:
        app.logger.exception("Unsupervised benchmark execution failed")
        return jsonify({"error": str(exc)}), 400


@app.post("/api/semi-supervised")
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
            stored = dataset_store.get_dataset(dataset_id, "semi_supervised")
            if not stored:
                return jsonify({"error": "The saved dataset is no longer available."}), 404
            path, metadata = stored
            with path.open("rb") as saved_file:
                frame = load_dataset(saved_file, metadata["filename"])
        else:
            frame = pd.DataFrame(payload.get("data", {}))
            if frame.empty:
                return jsonify({"error": "Choose a dataset for semi-supervised learning."}), 400
        return jsonify(run_semi_supervised(frame, config))
    except Exception as exc:
        app.logger.exception("Semi-supervised benchmark execution failed")
        return jsonify({"error": str(exc)}), 400


@app.post("/api/self-supervised")
def self_supervised_benchmark():
    try:
        payload = request.get_json(silent=True) or {}
        config = payload.get("config", payload)
        validate_paradigm_file("self_supervised", "config", config, allow_unknown_algorithms=True)
        pretraining_id = payload.get("pretraining_dataset_id")
        if not pretraining_id:
            return jsonify({"error": "Select a self-supervised pretraining dataset."}), 400
        stored = dataset_store.get_dataset(pretraining_id, "self_supervised")
        if not stored:
            return jsonify({"error": "Pretraining dataset is missing or belongs to another learning page."}), 404
        path, metadata = stored
        with path.open("rb") as saved_file:
            pretraining_frame = load_dataset(saved_file, metadata["filename"])

        evaluation_frame = None
        evaluation_id = payload.get("evaluation_dataset_id")
        if evaluation_id:
            if evaluation_id == pretraining_id:
                return jsonify({"error": "Downstream evaluation requires a separate dataset upload."}), 400
            evaluation_stored = dataset_store.get_dataset(evaluation_id, "self_supervised")
            if not evaluation_stored:
                return jsonify({"error": "Downstream evaluation dataset is missing or belongs to another learning page."}), 404
            eval_path, eval_metadata = evaluation_stored
            with eval_path.open("rb") as saved_file:
                evaluation_frame = load_dataset(saved_file, eval_metadata["filename"])
        return jsonify(run_self_supervised(pretraining_frame, config, evaluation_frame))
    except Exception as exc:
        app.logger.exception("Self-supervised benchmark execution failed")
        return jsonify({"error": str(exc)}), 400


@app.post("/api/reinforcement")
def reinforcement_benchmark():
    try:
        payload = request.get_json(silent=True) or {}
        config = payload.get("config", payload)
        validate_paradigm_file("reinforcement", "config", config, allow_unknown_algorithms=True)
        declared = config.get("learning_paradigm", config.get("paradigm"))
        if declared != "reinforcement":
            raise ValueError("Reinforcement configuration must declare learning_paradigm='reinforcement'.")
        return jsonify(run_reinforcement(config))
    except Exception as exc:
        app.logger.exception("Reinforcement benchmark execution failed")
        return jsonify({"error": str(exc)}), 400


@app.post("/api/algorithms/refresh")
def refresh_algorithm_discovery():
    try:
        return jsonify(discover(refresh=True))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/discovery")
def algorithm_discovery():
    try:
        return jsonify(discover())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/visualizations/<run_id>/<algorithm_id>")
def get_tree_visualization(run_id, algorithm_id):
    available = tree_visualization.contexts(run_id, algorithm_id)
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
    data = tree_visualization.get(run_id, algorithm_id, repeat_number, fold_number)
    if data is None:
        return jsonify({"error": "The requested fitted tree is unavailable or has expired. Choose another fold or repeat, or run the benchmark again."}), 404
    trees = data.get("trees")
    if not isinstance(trees, list) or not trees:
        return jsonify({"error": "The saved visualization does not contain a fitted tree."}), 404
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
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Report metadata must be a JSON object.")
    return benchmark_report_store.save({
        "result": payload["result"],
        "metadata": metadata,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
    })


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
    report = benchmark_report_store.get(report_id)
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
            if algorithm_id in tree_visualization.TREE_ALGORITHMS:
                contexts[algorithm_id] = tree_visualization.contexts(run_id, algorithm_id)
    return jsonify({"report": report, "visualization_contexts": contexts})


@app.get("/api/algorithms")
def algorithms():
    discovered = discover()
    algorithms = [
        {
            **item,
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
    })


if __name__ == "__main__":
    # 0.0.0.0 allows other devices on the same Wi-Fi network to connect.
    app.run(host="0.0.0.0", port=5000, debug=False)
