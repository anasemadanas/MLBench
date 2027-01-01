"""Multiway ID3 decision tree for categorical feature values."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from core.common.categories import categorical_key

ALGORITHM = {
    "id": "categorical_id3",
    "name": "Categorical ID3 Classifier (multiway)",
    "family_id": "decision_tree",
    "family_name": "Decision Tree",
    "variant_id": "categorical_id3",
    "variant_name": "Categorical ID3 (multiway)",
    "description": "Custom multiway ID3 using entropy and information gain for categorical features.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}


_MISSING = "__MLBENCH_MISSING_CATEGORY__"

def _entropy(labels):
    counts = np.asarray(list(Counter(labels).values()), dtype=float)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


class CategoricalID3Classifier(ClassifierMixin, BaseEstimator):
    """ID3 using entropy and information gain with multiway categorical splits."""

    input_mode = "categorical_frame"
    display_name = "Categorical ID3 Classifier (multiway)"

    def __init__(self, max_depth=0, min_gain=0.0):
        self.max_depth = max_depth
        self.min_gain = min_gain

    def fit(self, X, y):
        frame = self._frame(X)
        labels = np.asarray(y, dtype=object)
        if len(frame) != len(labels):
            raise ValueError("X and y must contain the same number of rows.")
        if len(labels) == 0:
            raise ValueError("ID3 requires at least one training sample.")
        self.classes_ = np.asarray(sorted(pd.unique(labels).tolist(), key=str), dtype=object)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        rows = [
            [categorical_key(value, _MISSING) for value in row]
            for row in frame.itertuples(index=False, name=None)
        ]
        self.tree_ = self._build(rows, labels, list(range(frame.shape[1])))
        return self

    @staticmethod
    def _frame(X):
        if isinstance(X, pd.DataFrame):
            return X.reset_index(drop=True).copy()
        values = np.asarray(X, dtype=object)
        if values.ndim != 2:
            raise ValueError("Categorical ID3 expects a two-dimensional feature table.")
        return pd.DataFrame(values, columns=[f"feature_{i}" for i in range(values.shape[1])])

    def _build(self, rows, labels, features, depth=0):
        counts = Counter(labels.tolist())
        majority = self.classes_[max(range(len(self.classes_)), key=lambda i: counts[self.classes_[i]])]
        node = {"prediction": majority, "counts": counts, "feature": None, "branches": {}}
        if len(counts) == 1 or not features or (self.max_depth > 0 and depth >= self.max_depth):
            return node

        base_entropy = _entropy(labels.tolist())
        best_feature, best_gain = None, 0.0
        for feature in features:
            groups = {}
            for row, label in zip(rows, labels):
                groups.setdefault(row[feature], []).append(label)
            weighted_entropy = sum(len(group) / len(labels) * _entropy(group) for group in groups.values())
            gain = base_entropy - weighted_entropy
            if gain > best_gain + 1e-12:
                best_feature, best_gain = feature, gain
        if best_feature is None or best_gain < self.min_gain:
            return node

        node["feature"] = best_feature
        groups = {}
        for row, label in zip(rows, labels):
            groups.setdefault(row[best_feature], ([], []))
            groups[row[best_feature]][0].append(row)
            groups[row[best_feature]][1].append(label)
        remaining = [feature for feature in features if feature != best_feature]
        node["branches"] = {
            value: self._build(group_rows, np.asarray(group_labels, dtype=object), remaining, depth + 1)
            for value, (group_rows, group_labels) in groups.items()
        }
        return node

    def _leaf_for(self, row):
        node = self.tree_
        while node["feature"] is not None:
            branch = node["branches"].get(
                categorical_key(row[node["feature"]], _MISSING)
            )
            if branch is None:
                return node
            node = branch
        return node

    def predict(self, X):
        frame = self._frame(X)
        rows = frame.itertuples(index=False, name=None)
        return np.asarray([self._leaf_for(row)["prediction"] for row in rows], dtype=object)

    def predict_proba(self, X):
        frame = self._frame(X)
        probabilities = []
        for row in frame.itertuples(index=False, name=None):
            counts = self._leaf_for(row)["counts"]
            total = sum(counts.values())
            probabilities.append([counts.get(label, 0) / total for label in self.classes_])
        return np.asarray(probabilities, dtype=float)


def create_model(max_depth=0, min_gain=0.0):
    return CategoricalID3Classifier(max_depth=int(max_depth), min_gain=float(min_gain)), False
