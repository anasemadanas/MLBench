import time

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from core.common.preprocessing import numeric_feature_matrix
from core.common.random_state import read_random_state
from core.result_schema import common_result, failed_result, run_result
from core.discovery import load_algorithm
from core.parameter_validation import validate_algorithm_parameters


def _matrix(frame, config):
    roles = config.get("roles") or {}
    columns = [column for column in frame.columns if roles.get(column) in ("num", "cat", "feature")]
    if not columns:
        columns = list(frame.select_dtypes(include=[np.number]).columns)
    if not columns:
        raise ValueError("Select at least one numeric feature for unsupervised learning.")
    frame = frame[columns].copy()
    numeric = list(frame.select_dtypes(include=[np.number]).columns)
    if not numeric:
        raise ValueError("Unsupervised learning requires at least one numeric feature.")
    matrix, _ = numeric_feature_matrix(frame, numeric)
    return matrix


def run_unsupervised(frame, config):
    algorithms = config.get("algorithms") or []
    if not algorithms:
        raise ValueError("Select at least one unsupervised algorithm.")
    matrix = _matrix(frame, config)
    task_type = config.get("task_type")
    if task_type not in ("clustering", "dimensionality_reduction", None):
        raise ValueError("Unsupervised task type must be clustering or dimensionality_reduction.")
    seed = read_random_state(config)
    params_by_id = config.get("algorithm_params") or {}
    models = []

    for algorithm_id in algorithms:
        started = time.perf_counter()
        params = dict(params_by_id.get(algorithm_id) or {})
        try:
            metadata, module = load_algorithm(algorithm_id)
            if metadata["learning_paradigm"] != "unsupervised":
                raise ValueError("Selected module is not an unsupervised algorithm.")
            algorithm_task = metadata["task_type"]
            if task_type and task_type != algorithm_task:
                raise ValueError(f"{algorithm_id} is a {algorithm_task} algorithm, not {task_type}.")
            params = validate_algorithm_parameters(
                metadata,
                params,
                {"samples": len(matrix), "features": matrix.shape[1]},
            )
            params.setdefault("random_state", seed)
            estimator = module.create_estimator(params)
            if algorithm_task == "clustering":
                if callable(getattr(estimator, "fit_predict", None)):
                    labels = np.asarray(estimator.fit_predict(matrix))
                else:
                    estimator.fit(matrix)
                    if not hasattr(estimator, "labels_"):
                        raise ValueError("Unsupervised estimator must implement fit_predict or expose labels_.")
                    labels = np.asarray(estimator.labels_)
                if labels.ndim != 1 or len(labels) != len(matrix):
                    raise ValueError("Clustering estimator must return one label per input row.")
                unique = np.unique(labels)
                cluster_count = int(len(unique) - (1 if -1 in unique else 0))
                noise_count = int(np.sum(labels == -1)) if -1 in unique else 0
                metrics = {
                    "number_of_clusters": cluster_count,
                    "noise_points": noise_count,
                    "silhouette_score": None,
                    "davies_bouldin_index": None,
                    "calinski_harabasz_index": None,
                }
                if cluster_count >= 2 and len(unique) < len(matrix) - noise_count:
                    filtered = labels != -1
                    filtered_labels = labels[filtered]
                    filtered_matrix = matrix[filtered]
                    if len(np.unique(filtered_labels)) >= 2:
                        metrics["silhouette_score"] = float(silhouette_score(filtered_matrix, filtered_labels))
                        metrics["davies_bouldin_index"] = float(davies_bouldin_score(filtered_matrix, filtered_labels))
                        metrics["calinski_harabasz_index"] = float(calinski_harabasz_score(filtered_matrix, filtered_labels))
                details = {
                    "labels": labels.tolist(),
                    "input_dimensions": int(matrix.shape[1]),
                    "output_dimensions": int(matrix.shape[1]),
                    "visualization_points": matrix[:, :2].tolist(),
                }
                result = common_result("unsupervised", "clustering", algorithm_id,
                                       metadata["name"],
                                       "success", time.perf_counter() - started,
                                       {"algorithm_params": params, "random_state": seed},
                                       metrics, details)
                models.append(result)
            elif algorithm_task == "dimensionality_reduction":
                if callable(getattr(estimator, "fit_transform", None)):
                    transformed = np.asarray(estimator.fit_transform(matrix))
                elif callable(getattr(estimator, "fit", None)) and callable(
                    getattr(estimator, "transform", None)
                ):
                    estimator.fit(matrix)
                    transformed = np.asarray(estimator.transform(matrix))
                else:
                    raise ValueError("Dimensionality-reduction estimator must implement fit_transform or fit/transform.")
                if transformed.ndim != 2 or transformed.shape[0] != len(matrix):
                    raise ValueError("Dimensionality-reduction estimator must return one embedding per input row.")
                metrics = {
                    "number_of_input_dimensions": int(matrix.shape[1]),
                    "number_of_output_dimensions": int(transformed.shape[1]),
                }
                explained = getattr(estimator, "explained_variance_ratio_", None)
                if explained is not None:
                    explained = np.asarray(explained, dtype=float)
                    metrics["explained_variance_ratio"] = explained.tolist()
                    metrics["cumulative_explained_variance"] = float(np.sum(explained))
                details = {
                    "transformed_values": transformed.tolist(),
                    "input_dimensions": int(matrix.shape[1]),
                    "output_dimensions": int(transformed.shape[1]),
                }
                models.append(common_result(
                    "unsupervised", algorithm_task, algorithm_id, metadata["name"],
                    "success", time.perf_counter() - started,
                    {"algorithm_params": params, "random_state": seed}, metrics, details
                ))
            else:
                raise ValueError(f"Unsupported unsupervised task type: {algorithm_task}.")
        except Exception as exc:
            models.append(failed_result(
                "unsupervised", task_type or "clustering", algorithm_id,
                time.perf_counter() - started, {"algorithm_params": params}, exc,
            ))
    return run_result(
        "unsupervised", task_type or "clustering", config, models,
        metrics={}, rows_used=int(len(frame)),
    )
