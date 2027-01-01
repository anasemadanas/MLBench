import time
import uuid

from core.common.resource_limits import bound_estimator_jobs
from core.common.optimization import validate_non_supervised_resource_work
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils import gen_batches
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score, homogeneity_score,
    completeness_score, v_measure_score, fowlkes_mallows_score,
)
from core.common.preprocessing import make_preprocessor
from core.common.random_state import read_random_state
from core.result_schema import common_result, failed_result, run_result
from core.configuration_instances import annotate_configuration, configuration_plan
from core.discovery import discover, load_algorithm
from core.parameter_validation import validate_algorithm_parameters
from core.model_inspection import retain_fitted
from core.background_jobs import progress as job_progress


def _matrix(frame, config, preprocessing_mode="standard"):
    roles = config.get("roles") or {}
    reference_column = config.get("reference_column")
    columns = [column for column in frame.columns if roles.get(column) in ("num", "cat", "feature")]
    if reference_column in columns:
        columns.remove(reference_column)
    if not columns:
        columns = list(frame.select_dtypes(include=[np.number]).columns)
        if reference_column in columns:
            columns.remove(reference_column)
    if not columns:
        raise ValueError("Select at least one numeric feature for unsupervised learning.")
    frame = frame[columns].copy()
    numeric = list(frame.select_dtypes(include=[np.number]).columns)
    categorical = [column for column in frame.columns if column not in numeric]
    if not numeric and not categorical:
        raise ValueError("Unsupervised learning requires at least one usable feature.")
    options = config.get("preprocessing") or {}
    if not isinstance(options, dict):
        raise ValueError("preprocessing must be an object.")
    preprocessor = make_preprocessor(
        numeric, categorical, scale=True, mode=preprocessing_mode,
        options=options, target_available=False,
    )
    return preprocessor.fit_transform(frame)


def _visualization_points(matrix):
    points = matrix[:, :2]
    if sparse.issparse(points):
        points = points.toarray()
    return np.asarray(points).tolist()


def _dense_embedding(values):
    """Normalize native dense/sparse transforms without creating object arrays."""
    if sparse.issparse(values):
        return values.toarray()
    return np.asarray(values)


def _incremental_embedding(estimator, matrix):
    """Fit natively, then transform in bounded row batches into the retained embedding."""
    requested_batch = estimator.batch_size
    batch_size = int(requested_batch) if requested_batch is not None else 5 * int(matrix.shape[1])
    minimum_batch_size = int(estimator.n_components or 0)
    batch_size = max(minimum_batch_size, min(max(1, batch_size), len(matrix)))
    # Use sklearn's own IncrementalPCA.partial_fit on native-sized batches.
    # This mirrors estimator.fit's documented batching while avoiding its
    # full-array validation copy when copy=False. Sparse batches are densified
    # one at a time, as in sklearn's native fit implementation.
    for batch_slice in gen_batches(len(matrix), batch_size, min_batch_size=minimum_batch_size):
        batch = matrix[batch_slice]
        if sparse.issparse(batch):
            batch = batch.toarray()
        if not estimator.copy:
            batch = batch.copy()
        estimator.partial_fit(batch)
    components = int(estimator.n_components_)
    batch_size = min(max(components, batch_size), len(matrix))
    transformed = np.empty((len(matrix), components), dtype=float)
    for start in range(0, len(matrix), batch_size):
        stop = min(len(matrix), start + batch_size)
        chunk = matrix[start:stop]
        transformed[start:stop] = estimator.transform(chunk.copy() if not estimator.copy else chunk)
    return transformed


def run_unsupervised(frame, config, artifact_owner=None):
    algorithms = config.get("algorithms") or []
    if not algorithms:
        raise ValueError("Select at least one unsupervised algorithm.")
    task_type = config.get("task_type")
    if task_type not in ("clustering", "dimensionality_reduction", "anomaly_detection", None):
        raise ValueError("Unsupervised task type must be clustering, dimensionality_reduction, or anomaly_detection.")
    seed = read_random_state(config)
    reference_column = config.get("reference_column")
    reference_labels = None
    if reference_column:
        if reference_column not in frame.columns:
            raise ValueError("reference_column must name a column in the unsupervised dataset.")
        if frame[reference_column].isna().any():
            raise ValueError("The reference label column cannot contain missing values.")
        if task_type == "dimensionality_reduction":
            raise ValueError("Reference labels are available only for clustering and anomaly detection.")
        reference_labels = frame[reference_column].to_numpy()
    discovered = {item["id"]: item for item in discover()["algorithms"]}
    supported_ids = [
        algorithm_id for algorithm_id in algorithms
        if algorithm_id in discovered
        and discovered[algorithm_id]["learning_paradigm"] == "unsupervised"
        and (task_type is None or discovered[algorithm_id]["task_type"] == task_type)
    ]
    roles = config.get("roles") or {}
    input_columns = [column for column in frame.columns if roles.get(column) in ("num", "cat", "feature")]
    if not input_columns:
        input_columns = list(frame.select_dtypes(include=[np.number]).columns)
    plan = configuration_plan(config, algorithms)
    numeric_count = sum(pd.api.types.is_numeric_dtype(frame[column]) for column in input_columns)
    categorical_count = len(input_columns) - numeric_count
    preprocessing = config.get("preprocessing") if isinstance(config.get("preprocessing"), dict) else {}
    encoding = preprocessing.get("encoding", "onehot")
    if encoding == "onehot":
        try:
            category_cap = int(preprocessing.get("max_categories", 1000))
        except (TypeError, ValueError, OverflowError):
            category_cap = 1000
        category_cap = max(2, min(1000, category_cap))
        estimated_features = numeric_count + sum(
            min(category_cap, int(frame[column].nunique(dropna=True)) + int(frame[column].isna().any()))
            for column in input_columns if not pd.api.types.is_numeric_dtype(frame[column])
        )
    else:
        estimated_features = numeric_count + categorical_count
    workload_metadata = dict(discovered)
    workload_parameters = {}
    for item in plan:
        if item["algorithm_id"] not in discovered:
            continue
        workload_metadata[item["instance_id"]] = discovered[item["algorithm_id"]]
        workload_parameters[item["instance_id"]] = item["parameters"]
    planned_supported = [item for item in plan if item["algorithm_id"] in supported_ids]
    validate_non_supervised_resource_work(
        [item["instance_id"] for item in planned_supported], workload_metadata, workload_parameters,
        len(frame), max(1, estimated_features), task_type,
    )
    models = []
    run_id = uuid.uuid4().hex
    matrices_by_mode = {}

    for algorithm_index, item in enumerate(plan, 1):
        algorithm_id = item["algorithm_id"]
        job_progress(f"Preparing {algorithm_id}", algorithm_index - 1, len(plan))
        started = time.perf_counter()
        params = dict(item["parameters"])
        try:
            metadata, module = load_algorithm(algorithm_id)
            if metadata["learning_paradigm"] != "unsupervised":
                raise ValueError("Selected module is not an unsupervised algorithm.")
            algorithm_task = metadata["task_type"]
            if task_type and task_type != algorithm_task:
                raise ValueError(f"{algorithm_id} is a {algorithm_task} algorithm, not {task_type}.")
            preprocessing_mode = metadata.get("preprocessing_mode", "standard")
            if preprocessing_mode not in matrices_by_mode:
                matrices_by_mode[preprocessing_mode] = _matrix(frame, config, preprocessing_mode)
            matrix = matrices_by_mode[preprocessing_mode]
            params = validate_algorithm_parameters(
                metadata,
                params,
                {"samples": len(matrix), "features": matrix.shape[1]},
            )
            params.setdefault("random_state", seed)
            estimator = module.create_estimator(params)
            bound_estimator_jobs(estimator)
            if algorithm_task == "anomaly_detection":
                if callable(getattr(estimator, "fit_predict", None)):
                    job_progress(f"Fitting {algorithm_id}")
                    labels = np.asarray(estimator.fit_predict(matrix))
                else:
                    job_progress(f"Fitting {algorithm_id}")
                    estimator.fit(matrix)
                    job_progress(f"Fit complete for {algorithm_id}")
                    if not callable(getattr(estimator, "predict", None)):
                        raise ValueError("Anomaly detector must implement fit_predict or fit/predict.")
                    labels = np.asarray(estimator.predict(matrix))
                retain_fitted(run_id, item["instance_id"], estimator, owner=artifact_owner,
                              provenance=metadata.get("implementation_metadata"),
                              source="unsupervised fitted estimator")
                if labels.ndim != 1 or len(labels) != len(matrix):
                    raise ValueError("Anomaly detector must return one label per input row.")
                outlier_count = int(np.sum(labels == -1))
                scores = None
                anomaly_score_threshold = None
                anomaly_threshold_source = None
                if callable(getattr(estimator, "decision_function", None)):
                    scores = (-np.asarray(estimator.decision_function(matrix), dtype=float)).tolist()
                    # sklearn outlier estimators use decision_function == 0 as
                    # their fitted inlier/outlier boundary. The displayed score
                    # is its negation, so its equivalent boundary is also zero.
                    anomaly_score_threshold = 0.0
                    anomaly_threshold_source = "negated decision_function zero boundary"
                elif hasattr(estimator, "negative_outlier_factor_"):
                    scores = (-np.asarray(estimator.negative_outlier_factor_, dtype=float)).tolist()
                    offset = getattr(estimator, "offset_", None)
                    if offset is not None and np.asarray(offset).ndim == 0 and np.isfinite(float(offset)):
                        anomaly_score_threshold = -float(offset)
                        anomaly_threshold_source = "negated fitted offset_"
                metrics = {
                    "outlier_count": outlier_count,
                    "inlier_count": int(len(labels) - outlier_count),
                    "outlier_fraction": float(outlier_count / len(labels)),
                }
                if reference_labels is not None:
                    metrics.update({
                        "adjusted_rand_index": float(adjusted_rand_score(reference_labels, labels)),
                        "normalized_mutual_info": float(normalized_mutual_info_score(reference_labels, labels)),
                        "homogeneity": float(homogeneity_score(reference_labels, labels)),
                        "completeness": float(completeness_score(reference_labels, labels)),
                        "v_measure": float(v_measure_score(reference_labels, labels)),
                        "fowlkes_mallows": float(fowlkes_mallows_score(reference_labels, labels)),
                    })
                models.append(annotate_configuration(common_result(
                    "unsupervised", "anomaly_detection", algorithm_id, metadata["name"],
                    "success", time.perf_counter() - started,
                    {"algorithm_params": params, "random_state": seed}, metrics,
                    {"labels": labels.tolist(), "anomaly_scores": scores,
                     "anomaly_score_convention": "higher_is_more_anomalous",
                     "anomaly_score_threshold": anomaly_score_threshold,
                     "anomaly_threshold_source": anomaly_threshold_source,
                     "input_dimensions": int(matrix.shape[1]),
                     "visualization_points": _visualization_points(matrix)},
                ), item, metadata["name"]))
            elif algorithm_task == "clustering":
                if callable(getattr(estimator, "fit_predict", None)):
                    job_progress(f"Fitting {algorithm_id}")
                    labels = np.asarray(estimator.fit_predict(matrix))
                else:
                    job_progress(f"Fitting {algorithm_id}")
                    estimator.fit(matrix)
                    job_progress(f"Fit complete for {algorithm_id}")
                    if not hasattr(estimator, "labels_"):
                        raise ValueError("Unsupervised estimator must implement fit_predict or expose labels_.")
                    labels = np.asarray(estimator.labels_)
                retain_fitted(run_id, item["instance_id"], estimator, owner=artifact_owner,
                              provenance=metadata.get("implementation_metadata"),
                              source="clustering fitted estimator")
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
                inlier_count = len(matrix) - noise_count
                if cluster_count >= 2 and cluster_count < inlier_count:
                    filtered = labels != -1
                    filtered_labels = labels[filtered]
                    filtered_matrix = matrix[filtered]
                    if len(np.unique(filtered_labels)) >= 2:
                        metrics["silhouette_score"] = float(silhouette_score(filtered_matrix, filtered_labels))
                        metrics["davies_bouldin_index"] = float(davies_bouldin_score(filtered_matrix, filtered_labels))
                        metrics["calinski_harabasz_index"] = float(calinski_harabasz_score(filtered_matrix, filtered_labels))
                if reference_labels is not None:
                    metrics.update({
                        "adjusted_rand_index": float(adjusted_rand_score(reference_labels, labels)),
                        "normalized_mutual_info": float(normalized_mutual_info_score(reference_labels, labels)),
                        "homogeneity": float(homogeneity_score(reference_labels, labels)),
                        "completeness": float(completeness_score(reference_labels, labels)),
                        "v_measure": float(v_measure_score(reference_labels, labels)),
                        "fowlkes_mallows": float(fowlkes_mallows_score(reference_labels, labels)),
                    })
                details = {
                    "labels": labels.tolist(),
                    "input_dimensions": int(matrix.shape[1]),
                    "output_dimensions": int(matrix.shape[1]),
                    "visualization_points": _visualization_points(matrix),
                }
                centers = getattr(estimator, "cluster_centers_", None)
                if centers is not None:
                    center_array = np.asarray(centers)
                    if center_array.ndim == 2 and center_array.shape[0] <= 100 and center_array.shape[1] <= 200:
                        details["cluster_centers"] = center_array.tolist()
                if algorithm_id == "agglomerative":
                    children = getattr(estimator, "children_", None)
                    if children is not None:
                        child_array = np.asarray(children, dtype=int)
                        leaf_count = int(getattr(estimator, "n_leaves_", len(matrix)))
                        hierarchy = {"leaf_count": leaf_count, "merge_count": int(len(child_array))}
                        if child_array.ndim == 2 and child_array.shape[1] == 2 and len(child_array) <= 300:
                            merge_counts = np.ones(leaf_count + len(child_array), dtype=int)
                            for merge_index, (left, right) in enumerate(child_array):
                                merge_counts[leaf_count + merge_index] = merge_counts[left] + merge_counts[right]
                            hierarchy["children"] = child_array.tolist()
                            hierarchy["merge_counts"] = merge_counts[leaf_count:].tolist()
                            distances = getattr(estimator, "distances_", None)
                            if distances is not None:
                                distance_array = np.asarray(distances, dtype=float)
                                if distance_array.shape == (len(child_array),) and np.isfinite(distance_array).all():
                                    hierarchy["distances"] = distance_array.tolist()
                        details["hierarchy"] = hierarchy
                result = common_result("unsupervised", "clustering", algorithm_id,
                                       metadata["name"],
                                       "success", time.perf_counter() - started,
                                       {"algorithm_params": params, "random_state": seed},
                                       metrics, details)
                models.append(annotate_configuration(result, item, metadata["name"]))
            elif algorithm_task == "dimensionality_reduction":
                if algorithm_id == "incremental_pca":
                    job_progress(f"Fitting {algorithm_id} in native batches")
                    transformed = _incremental_embedding(estimator, matrix)
                    job_progress(f"Fit complete for {algorithm_id}")
                elif callable(getattr(estimator, "fit_transform", None)):
                    job_progress(f"Fitting {algorithm_id}")
                    transformed = _dense_embedding(estimator.fit_transform(matrix))
                    job_progress(f"Fit complete for {algorithm_id}")
                elif callable(getattr(estimator, "fit", None)) and callable(
                    getattr(estimator, "transform", None)
                ):
                    job_progress(f"Fitting {algorithm_id}")
                    estimator.fit(matrix)
                    job_progress(f"Fit complete for {algorithm_id}")
                    transformed = _dense_embedding(estimator.transform(matrix))
                else:
                    raise ValueError("Dimensionality-reduction estimator must implement fit_transform or fit/transform.")
                retain_fitted(run_id, item["instance_id"], estimator, owner=artifact_owner,
                              provenance=metadata.get("implementation_metadata"),
                              source="dimensionality-reduction fitted estimator")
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
                for attribute in (
                    "components_", "explained_variance_", "explained_variance_ratio_", "singular_values_",
                ):
                    fitted_value = getattr(estimator, attribute, None)
                    if fitted_value is not None:
                        details[attribute.removesuffix("_")] = _dense_embedding(fitted_value).tolist()
                if hasattr(estimator, "explained_variance_"):
                    metrics["explained_variance"] = np.asarray(estimator.explained_variance_).tolist()
                if hasattr(estimator, "singular_values_"):
                    metrics["singular_values"] = np.asarray(estimator.singular_values_).tolist()
                models.append(annotate_configuration(common_result(
                    "unsupervised", algorithm_task, algorithm_id, metadata["name"],
                    "success", time.perf_counter() - started,
                    {"algorithm_params": params, "random_state": seed}, metrics, details
                ), item, metadata["name"]))
            else:
                raise ValueError(f"Unsupported unsupervised task type: {algorithm_task}.")
            job_progress(f"Completed {algorithm_id}", algorithm_index, len(plan))
        except Exception as exc:
            models.append(annotate_configuration(failed_result(
                "unsupervised", task_type or "clustering", algorithm_id,
                time.perf_counter() - started, {"algorithm_params": params}, exc,
            ), item, discovered.get(algorithm_id, {}).get("name", algorithm_id)))
    return run_result(
        "unsupervised", task_type or "clustering", config, models,
        run_id=run_id, metrics={}, rows_used=int(len(frame)),
    )
