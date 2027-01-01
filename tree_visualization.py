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
    "extra_tree_clf",
    "extra_tree_reg",
    "categorical_id3",
    "decision_tree_reg",
    "random_forest_clf",
    "random_forest_reg",
    "extra_trees_clf",
    "extra_trees_reg",
    "bagging_clf",
    "bagging_reg",
    "adaboost_clf",
    "adaboost_reg",
    "gradient_boosting_clf",
    "gradient_boosting_reg",
}
_TTL_SECONDS = 2 * 60 * 60
_MAX_ARTIFACTS = 128
_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
_MAX_STORE_BYTES = 64 * 1024 * 1024
_MAX_TREE_NODES = 30_000
_MAX_IMPORTANCE_FEATURES = 100
_STORE: dict[tuple[str, str, int, int, str], tuple[float, str, int]] = {}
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
            if weighted_samples > 1.0 and abs(total - 1.0) <= 1e-8 + 1e-5:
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


def _categorical_tree_data(root, feature_names, limit=3_000):
    nodes = [{"id": 0, "is_leaf": True}]
    stack = [(0, root)]
    total_node_count = 0
    count_stack = [root]
    while count_stack:
        current = count_stack.pop()
        if isinstance(current, dict):
            total_node_count += 1
            count_stack.extend((current.get("branches") or {}).values())
    while stack and len(nodes) < limit:
        node_id, source = stack.pop()
        if not isinstance(source, dict):
            continue
        counts = source.get("counts") or {}
        labels = list(counts)
        values = [float(counts[label]) for label in labels]
        predicted = labels[int(np.argmax(values))] if values else source.get("prediction")
        branches = list((source.get("branches") or {}).items())
        item = {
            "id": node_id,
            "is_leaf": source.get("feature") is None or not branches,
            "feature": (str(feature_names[source["feature"]])
                        if isinstance(source.get("feature"), int) and source["feature"] < len(feature_names)
                        else None),
            "categorical": True,
            "predicted_class": str(predicted) if predicted is not None else None,
            "class_distribution": {str(label): int(counts[label]) for label in labels[:50]},
            "samples": int(sum(values)),
            "weighted_samples": float(sum(values)),
            "impurity": None,
            "children": [],
            "child_count": len(branches),
            "omitted_child_count": max(0, len(branches) - 50),
        }
        for branch, child in branches[:50]:
            if len(nodes) >= limit:
                break
            child_id = len(nodes)
            nodes.append({"id": child_id, "is_leaf": True})
            display_branch = branch[1] if isinstance(branch, (list, tuple)) and len(branch) == 2 else branch
            item["children"].append({"id": child_id, "branch_value": str(display_branch)})
            stack.append((child_id, child))
        nodes[node_id] = item
    root_branch_count = len((root or {}).get("branches") or {}) if isinstance(root, dict) else 0
    truncated = bool(stack) or any(node.get("omitted_child_count", 0) for node in nodes)
    return {
        "root": 0, "nodes": nodes, "truncated": truncated, "node_limit": limit,
        "total_node_count": total_node_count, "root_branch_count": root_branch_count,
    }


def build_visualization(estimator, feature_names, algorithm_id, task):
    """Build display data from the fitted estimator; does not fit or mutate it."""
    feature_names = [str(name) for name in feature_names]
    semantics = "individual fitted estimator tree"
    estimator_count_total = 1
    if hasattr(estimator, "estimators_"):
        raw_estimators = np.asarray(estimator.estimators_, dtype=object)
        estimator_count_total = int(raw_estimators.size)
        estimators = list(raw_estimators.ravel())
        gradient_stages = type(estimator).__name__.startswith("GradientBoosting")
        if gradient_stages:
            semantics = "additive regression-tree contribution by boosting stage; not a standalone class prediction"
        estimators = [item for item in estimators if hasattr(item, "tree_")]
        if len(estimators) > 500:
            estimators = estimators[:500]
        tree_task = "regression" if gradient_stages else task
        if sum(tree.tree_.node_count for tree in estimators) > _MAX_TREE_NODES:
            raise ValueError(f"Forest exceeds the {_MAX_TREE_NODES}-node visualization limit.")
        outer_classes = list(getattr(estimator, "classes_", []))
        trees = [
            _tree_data(
                fitted_tree,
                feature_names,
                tree_task,
                class_labels=outer_classes,
                class_index_labels=(outer_classes if tree_task == "classification" else None),
            )
            for fitted_tree in estimators
        ]
        importance_values = np.asarray(getattr(estimator, "feature_importances_", []), dtype=float)
        importances = [
            {"feature": feature_names[index], "importance": _json_number(value)}
            for index, value in enumerate(importance_values[:len(feature_names)])
        ]
        importances.sort(key=lambda item: item["importance"] or 0.0, reverse=True)
    elif hasattr(estimator, "tree_"):
        classes = list(getattr(estimator, "classes_", []))
        if isinstance(estimator.tree_, dict):
            trees = [_categorical_tree_data(estimator.tree_, feature_names)]
        else:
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
        "estimator_count_total": estimator_count_total,
        "visualizable_tree_count": len(trees),
        "trees": trees,
        "tree_semantics": semantics,
        "tree_count_truncated": hasattr(estimator, "estimators_") and np.asarray(estimator.estimators_, dtype=object).size > len(trees),
        "feature_importances": importances[:_MAX_IMPORTANCE_FEATURES],
        "feature_importances_total": len(importances),
        "feature_importances_truncated": len(importances) > _MAX_IMPORTANCE_FEATURES,
    }


def _cleanup(now=None):
    global _STORE_BYTES
    cutoff = (time.time() if now is None else now) - _TTL_SECONDS
    expired = [key for key, (created, _, _) in _STORE.items() if created < cutoff]
    for key in expired:
        _, _, size = _STORE.pop(key)
        _STORE_BYTES -= size


def save(run_id, algorithm_id, repeat, fold, visualization, owner=None):
    global _STORE_BYTES
    key = (str(run_id), str(algorithm_id), int(repeat or 0), int(fold), str(owner or ""))
    try:
        serialized = json.dumps(visualization, ensure_ascii=False, allow_nan=False)
        size = len(serialized.encode("utf-8"))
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
            oldest_key = next(iter(_STORE))
            _, _, removed_size = _STORE.pop(oldest_key)
            _STORE_BYTES -= removed_size
        _STORE[key] = (time.time(), serialized, size)
        _STORE_BYTES += size
    return True


def contexts(run_id, algorithm_id, owner=None):
    with _LOCK:
        _cleanup()
        found = []
        for (saved_run, saved_algorithm, repeat, fold, saved_owner) in _STORE:
            if (saved_run == str(run_id) and saved_algorithm == str(algorithm_id)
                    and (owner is None or saved_owner == str(owner or ""))):
                found.append({"repeat": repeat, "fold": fold})
        return sorted(found, key=lambda item: (item["repeat"], item["fold"]))


def get(run_id, algorithm_id, repeat, fold, owner=None):
    key = (str(run_id), str(algorithm_id), int(repeat or 0), int(fold), str(owner or ""))
    with _LOCK:
        _cleanup()
        item = _STORE.get(key)
        if item is None:
            return None
        serialized = item[1]
    try:
        return json.loads(serialized)
    except json.JSONDecodeError:
        return None


def clear():
    """Clear retained data; useful for isolated tests and explicit cleanup."""
    global _STORE_BYTES
    with _LOCK:
        _STORE.clear()
        _STORE_BYTES = 0
