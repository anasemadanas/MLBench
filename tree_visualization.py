"""Serialize and retain fitted sklearn tree visualizations for a benchmark run."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import numpy as np


TREE_ALGORITHMS = {
    "decision_tree_clf",
    "decision_tree_id3",
    "decision_tree_reg",
    "random_forest_clf",
    "random_forest_reg",
}
_TTL_SECONDS = 2 * 60 * 60
_MAX_ARTIFACTS = 128
_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
_MAX_STORE_BYTES = 64 * 1024 * 1024
_MAX_TREE_NODES = 30_000
_STORE: dict[tuple[str, str, int, int], tuple[float, dict[str, Any], int]] = {}
_STORE_BYTES = 0
_LOCK = threading.RLock()


def _json_number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _tree_data(tree_estimator, feature_names, task, class_labels=None,
               class_index_labels=None):
    tree = tree_estimator.tree_
    if tree.node_count > _MAX_TREE_NODES:
        raise ValueError(f"Tree has {tree.node_count} nodes; visualization is limited to {_MAX_TREE_NODES}.")
    nodes = []
    estimator_classes = list(getattr(tree_estimator, "classes_", []))
    mapped_labels = class_labels or estimator_classes
    if class_index_labels is not None:
        mapped_labels = class_index_labels

    for node_id in range(tree.node_count):
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        is_leaf = left == right
        node = {
            "id": node_id,
            "is_leaf": is_leaf,
            "feature": None if is_leaf else feature_names[int(tree.feature[node_id])],
            "threshold": None if is_leaf else _json_number(tree.threshold[node_id]),
            "impurity": _json_number(tree.impurity[node_id]),
            "samples": int(tree.n_node_samples[node_id]),
            "weighted_samples": _json_number(tree.weighted_n_node_samples[node_id]),
            "left": None if is_leaf else left,
            "right": None if is_leaf else right,
        }
        if task == "classification":
            proportions = np.asarray(tree.value[node_id][0], dtype=float)
            predicted_index = int(np.argmax(proportions))
            distribution_values = proportions
            total = float(np.sum(proportions))
            weighted_samples = float(tree.weighted_n_node_samples[node_id])
            # Recent sklearn releases store class proportions; older releases store counts.
            if np.isclose(total, 1.0) and weighted_samples > 1.0:
                distribution_values = proportions * weighted_samples
            labels = list(mapped_labels)
            distribution = {
                str(labels[index]): _json_number(distribution_values[index])
                for index in range(min(len(labels), len(distribution_values)))
            }
            node["class_distribution"] = distribution
            node["predicted_class"] = str(labels[predicted_index]) if predicted_index < len(labels) else str(predicted_index)
        else:
            node["predicted_value"] = _json_number(tree.value[node_id][0][0])
        nodes.append(node)
    return {"root": 0, "nodes": nodes}


def build_visualization(estimator, feature_names, algorithm_id, task):
    """Build display data from the fitted estimator; does not fit or mutate it."""
    feature_names = [str(name) for name in feature_names]
    if hasattr(estimator, "estimators_"):
        estimators = list(estimator.estimators_)
        if sum(tree.tree_.node_count for tree in estimators) > _MAX_TREE_NODES:
            raise ValueError(f"Forest exceeds the {_MAX_TREE_NODES}-node visualization limit.")
        outer_classes = list(getattr(estimator, "classes_", []))
        trees = [
            _tree_data(
                fitted_tree,
                feature_names,
                task,
                class_labels=outer_classes,
                class_index_labels=(outer_classes if task == "classification" else None),
            )
            for fitted_tree in estimators
        ]
        importance_values = np.asarray(estimator.feature_importances_, dtype=float)
        importances = [
            {"feature": feature_names[index], "importance": _json_number(value)}
            for index, value in enumerate(importance_values)
        ]
        importances.sort(key=lambda item: item["importance"] or 0.0, reverse=True)
    elif hasattr(estimator, "tree_"):
        classes = list(getattr(estimator, "classes_", []))
        trees = [_tree_data(estimator, feature_names, task, class_labels=classes)]
        importances = []
    else:
        return None

    return {
        "algorithm_id": algorithm_id,
        "task": task,
        "criterion": str(getattr(estimator, "criterion", "unknown")),
        "feature_names": feature_names,
        "tree_count": len(trees),
        "trees": trees,
        "feature_importances": importances,
    }


def _cleanup(now=None):
    global _STORE_BYTES
    cutoff = (time.time() if now is None else now) - _TTL_SECONDS
    expired = [key for key, (created, _, _) in _STORE.items() if created < cutoff]
    for key in expired:
        _, _, size = _STORE.pop(key)
        _STORE_BYTES -= size


def save(run_id, algorithm_id, repeat, fold, visualization):
    global _STORE_BYTES
    key = (str(run_id), str(algorithm_id), int(repeat or 0), int(fold))
    try:
        size = len(json.dumps(visualization, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Visualization data must contain only finite JSON-compatible values.") from exc
    if size > _MAX_ARTIFACT_BYTES:
        return False
    with _LOCK:
        _cleanup()
        previous = _STORE.pop(key, None)
        if previous is not None:
            _STORE_BYTES -= previous[2]
        while _STORE and (
            len(_STORE) >= _MAX_ARTIFACTS or
            _STORE_BYTES + size > _MAX_STORE_BYTES
        ):
            _, (_, _, removed_size) = _STORE.popitem()
            _STORE_BYTES -= removed_size
        _STORE[key] = (time.time(), visualization, size)
        _STORE_BYTES += size
    return True


def contexts(run_id, algorithm_id):
    with _LOCK:
        _cleanup()
        found = []
        for (saved_run, saved_algorithm, repeat, fold) in _STORE:
            if saved_run == str(run_id) and saved_algorithm == str(algorithm_id):
                found.append({"repeat": repeat, "fold": fold})
        return sorted(found, key=lambda item: (item["repeat"], item["fold"]))


def get(run_id, algorithm_id, repeat, fold):
    key = (str(run_id), str(algorithm_id), int(repeat or 0), int(fold))
    with _LOCK:
        _cleanup()
        item = _STORE.get(key)
        if item is None:
            return None
        return item[1]


def clear():
    """Clear retained data; useful for isolated tests and explicit cleanup."""
    global _STORE_BYTES
    with _LOCK:
        _STORE.clear()
        _STORE_BYTES = 0
