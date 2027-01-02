import time
import uuid

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from core.common.resource_limits import bound_estimator_jobs
from core.common.optimization import validate_non_supervised_resource_work
from core.common.preprocessing import numeric_feature_matrix
from core.common.random_state import read_random_state
from core.discovery import discover, load_algorithm
from core.result_schema import common_result, dataframe_fingerprint, failed_result, run_result
from core.configuration_instances import annotate_configuration, configuration_plan
from core.parameter_validation import validate_algorithm_parameters
from core.model_inspection import retain_fitted
from core.background_jobs import progress as job_progress


def run_self_supervised(frame, config, evaluation_frame=None, artifact_owner=None):
    if not isinstance(config, dict):
        raise ValueError("Self-supervised configuration must be a JSON object.")
    algorithm_ids = config.get("algorithms")
    if not isinstance(algorithm_ids, list) or not algorithm_ids:
        raise ValueError("Select at least one self-supervised algorithm.")
    feature_columns = config.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("Select at least one numeric pretraining feature column.")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Pretraining feature columns must be unique.")

    seed = read_random_state(config)
    eval_target = config.get("evaluation_target")
    eval_features = config.get("evaluation_feature_columns") or feature_columns
    evaluation_labels = None
    downstream_split = None
    if evaluation_frame is not None:
        if not eval_target or eval_target not in evaluation_frame.columns:
            raise ValueError("The downstream evaluation dataset must include its configured target column.")
        if len(evaluation_frame) < 4:
            raise ValueError("Downstream evaluation requires at least four labeled samples.")
        if list(eval_features) != list(feature_columns):
            raise ValueError("Downstream evaluation features must match the pretraining feature columns in the same order.")
        evaluation_labels = evaluation_frame[eval_target]
        valid = evaluation_labels.notna().to_numpy()
        evaluation_labels = evaluation_labels.iloc[np.flatnonzero(valid)]
        if len(evaluation_labels) < 4 or evaluation_labels.nunique() < 2:
            raise ValueError("Downstream evaluation requires at least four labeled samples across two classes.")
        class_counts = evaluation_labels.value_counts()
        if int(class_counts.min()) < 2:
            raise ValueError("Downstream evaluation requires at least two labeled samples in every class for an independent split.")
        test_size_value = config.get("downstream_test_size", 0.25)
        if isinstance(test_size_value, bool):
            raise ValueError("Downstream test size must be a finite fraction strictly between 0 and 1.")
        try:
            downstream_test_size = float(test_size_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Downstream test size must be a finite fraction strictly between 0 and 1.") from exc
        if not np.isfinite(downstream_test_size) or not 0 < downstream_test_size < 1:
            raise ValueError("Downstream test size must be a finite fraction strictly between 0 and 1.")
        class_count = int(evaluation_labels.nunique())
        evaluation_count = int(np.ceil(len(evaluation_labels) * downstream_test_size))
        training_count = len(evaluation_labels) - evaluation_count
        if min(evaluation_count, training_count) < class_count:
            raise ValueError("Downstream test size must leave at least one sample from every class in both splits.")
        labels = evaluation_labels.to_numpy()
        indices = np.arange(len(labels))
        downstream_split = train_test_split(
            indices, test_size=downstream_test_size, random_state=seed, stratify=labels
        )

    preprocessing_options = config.get("preprocessing") or {}
    if not isinstance(preprocessing_options, dict):
        raise ValueError("preprocessing must be an object.")
    matrix, preprocessor = numeric_feature_matrix(frame, feature_columns, options=preprocessing_options)
    if len(matrix) < 2:
        raise ValueError("Self-supervised pretraining requires at least two rows.")
    metadata_by_id = {item["id"]: item for item in discover()["algorithms"]}
    plan = configuration_plan(config, algorithm_ids)
    workload_metadata = dict(metadata_by_id)
    workload_parameters = {}
    for item in plan:
        if item["algorithm_id"] in metadata_by_id:
            workload_metadata[item["instance_id"]] = metadata_by_id[item["algorithm_id"]]
            workload_parameters[item["instance_id"]] = item["parameters"]
    planned_supported = [item for item in plan if item["algorithm_id"] in metadata_by_id]
    validate_non_supervised_resource_work(
        [item["instance_id"] for item in planned_supported], workload_metadata, workload_parameters,
        matrix.shape[0], matrix.shape[1], "self_supervised",
    )

    evaluation_matrix = None
    if evaluation_frame is not None:
        evaluation_matrix, _ = numeric_feature_matrix(
            evaluation_frame.iloc[np.flatnonzero(valid)], feature_columns, preprocessor
        )

    models = []
    run_id = uuid.uuid4().hex
    for algorithm_index, item in enumerate(plan, 1):
        algorithm_id = item["algorithm_id"]
        job_progress(f"Pretraining {algorithm_id}", algorithm_index - 1, len(plan))
        started = time.perf_counter()
        params = dict(item["parameters"])
        try:
            metadata, module = load_algorithm(algorithm_id)
            if metadata["learning_paradigm"] != "self_supervised":
                raise ValueError("Selected module is not a self-supervised algorithm.")
            if not hasattr(module, "create_algorithm"):
                raise ValueError("Self-supervised algorithm must define create_algorithm(parameters).")
            params = validate_algorithm_parameters(
                metadata,
                params,
                {"samples": len(matrix), "features": matrix.shape[1]},
            )
            params.setdefault("random_state", seed)
            algorithm = module.create_algorithm(params)
            if not hasattr(algorithm, "fit") or not hasattr(algorithm, "transform"):
                raise ValueError("Self-supervised algorithm instance must implement fit(X) and transform(X).")

            # Only unlabeled pretraining features enter this call.
            bound_estimator_jobs(algorithm)
            job_progress(f"Pretraining {algorithm_id}")
            algorithm.fit(matrix)
            job_progress(f"Pretraining complete for {algorithm_id}")
            retain_fitted(run_id, item["instance_id"], algorithm, feature_names=feature_columns,
                          owner=artifact_owner, provenance=metadata.get("implementation_metadata"),
                          source="self-supervised fitted representation model")
            embeddings = np.asarray(algorithm.transform(matrix), dtype=float)
            if embeddings.ndim != 2 or embeddings.shape[0] != len(matrix) or not np.isfinite(embeddings).all():
                raise ValueError("Self-supervised transform must return a finite 2D embedding for each input row.")
            pretraining_metrics = {}
            loss_history = getattr(algorithm, "training_loss_", None)
            if loss_history is not None:
                loss_history = np.asarray(loss_history, dtype=float)
                if loss_history.ndim != 1 or not np.isfinite(loss_history).all():
                    raise ValueError("training_loss_ must contain finite scalar loss values.")
                if len(loss_history):
                    pretraining_metrics["initial_training_loss"] = float(loss_history[0])
                    pretraining_metrics["final_training_loss"] = float(loss_history[-1])
                    pretraining_metrics["training_loss"] = loss_history.tolist()
            reconstruction_loss = getattr(algorithm, "reconstruction_loss_", None)
            if reconstruction_loss is not None:
                pretraining_metrics["reconstruction_loss"] = float(reconstruction_loss)
            if "contrastive" in metadata["task_type"]:
                if loss_history is not None and len(loss_history):
                    pretraining_metrics["contrastive_loss"] = float(loss_history[-1])
            pretraining_metrics["embedding_dimensions"] = int(embeddings.shape[1])
            pretraining_metrics["pretraining_samples"] = int(len(matrix))

            downstream = None
            if evaluation_matrix is not None:
                eval_embeddings = np.asarray(algorithm.transform(evaluation_matrix), dtype=float)
                labels = evaluation_labels.to_numpy()
                train_rows, test_rows = downstream_split
                probe = LogisticRegression(max_iter=2000, random_state=seed)
                probe.fit(eval_embeddings[train_rows], labels[train_rows])
                predictions = probe.predict(eval_embeddings[test_rows])
                downstream = {
                    "metrics": {
                        "accuracy": float(accuracy_score(labels[test_rows], predictions)),
                        "training_samples": int(len(train_rows)),
                        "evaluation_samples": int(len(test_rows)),
                    },
                    "details": {
                        "actual": labels[test_rows].tolist(),
                        "predictions": predictions.tolist(),
                        "target": eval_target,
                        "evaluation_dataset": "separate_labeled_dataset",
                    },
                }

            details = {
                "pretraining": {
                    "loss_history": pretraining_metrics.get("training_loss", []),
                    "embeddings": embeddings.tolist(),
                    "feature_columns": list(feature_columns),
                },
                "downstream_evaluation": downstream,
            }
            models.append(annotate_configuration(common_result(
                "self_supervised", metadata["task_type"], algorithm_id, metadata["name"],
                "success", time.perf_counter() - started,
                {"algorithm_params": params, "random_state": seed},
                {"pretraining": pretraining_metrics,
                 "downstream": downstream["metrics"] if downstream else None},
                details,
            ), item, metadata["name"]))
            job_progress(f"Completed {algorithm_id}", algorithm_index, len(plan))
        except Exception as exc:
            models.append(annotate_configuration(failed_result(
                "self_supervised", "representation_learning", algorithm_id,
                time.perf_counter() - started,
                {"algorithm_params": params, "random_state": seed}, exc,
            ), item, metadata_by_id.get(algorithm_id, {}).get("name", algorithm_id)))
    return run_result(
        "self_supervised", "representation_learning", config, models,
        run_id=run_id,
        pretraining_samples=int(len(matrix)),
        downstream_evaluation=evaluation_frame is not None,
        data_fingerprint=dataframe_fingerprint(frame),
        evaluation_data_fingerprint=(dataframe_fingerprint(evaluation_frame)
                                     if evaluation_frame is not None else None),
    )
