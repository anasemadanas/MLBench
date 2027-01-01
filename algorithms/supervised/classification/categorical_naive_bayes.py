"""Custom categorical Naive Bayes with configurable additive smoothing."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from core.common.categories import categorical_key

ALGORITHM = {
    "id": "categorical_naive_bayes",
    "name": "Custom Categorical Naive Bayes",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "categorical_laplace",
    "variant_name": "Custom Categorical",
    "description": "Custom categorical Naive Bayes with additive smoothing parameter alpha (default 1.0).",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"alpha": 1.0},
    "parameter_schema": {
        "alpha": {
            "type": "number",
            "label": "Laplace alpha",
            "minimum": 0,
            "exclusive_minimum": True,
            "help": "Must be finite and greater than zero.",
        },
    },
    "built_in": True,
}


class CategoricalNaiveBayes(ClassifierMixin, BaseEstimator):
    """Categorical Bayes model using Orange's class-given-feature tables.

    For each observed feature value, Orange smooths P(class | value) and
    combines its evidence ratio against the smoothed class prior. ``alpha=1``
    is Orange's Laplace default; alpha remains configurable for experiments.
    """

    input_mode = "categorical_frame"
    display_name = "Custom Categorical Naive Bayes"

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    @staticmethod
    def _frame(X):
        if isinstance(X, pd.DataFrame):
            return X.reset_index(drop=True).copy()
        values = np.asarray(X, dtype=object)
        if values.ndim != 2:
            raise ValueError("Categorical Naive Bayes expects a two-dimensional feature table.")
        return pd.DataFrame(values, columns=[f"feature_{i}" for i in range(values.shape[1])])

    def fit(self, X, y):
        if not np.isfinite(float(self.alpha)) or float(self.alpha) <= 0:
            raise ValueError("Laplace smoothing alpha must be a finite positive number.")
        frame = self._frame(X)
        labels = np.asarray(y, dtype=object)
        if len(frame) != len(labels) or not len(labels):
            raise ValueError("X and y must contain the same non-zero number of rows.")
        self.classes_ = np.asarray(sorted(pd.unique(labels).tolist(), key=str), dtype=object)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        rows = [
            [categorical_key(value) for value in row]
            for row in frame.itertuples(index=False, name=None)
        ]
        self.class_counts_ = Counter(labels.tolist())
        self.feature_counts_ = []
        self.feature_totals_ = []
        for feature in range(frame.shape[1]):
            counts_by_class = {label: Counter() for label in self.classes_}
            totals = Counter()
            for row, target in zip(rows, labels):
                category = row[feature]
                # Orange ignores missing attributes during both fitting and prediction.
                if category is not None:
                    counts_by_class[target][category] += 1
                    totals[category] += 1
            self.feature_counts_.append(counts_by_class)
            self.feature_totals_.append(totals)
        alpha = float(self.alpha)
        total_rows = len(labels)
        self.class_priors_ = {
            label: (self.class_counts_[label] + alpha) /
                   (total_rows + alpha * len(self.classes_))
            for label in self.classes_
        }
        return self

    def predict_log_proba(self, X):
        frame = self._frame(X)
        if frame.shape[1] != self.n_features_in_:
            raise ValueError("Prediction data has a different number of features than the fitted data.")
        alpha = float(self.alpha)
        result = []
        for row in frame.itertuples(index=False, name=None):
            keys = [categorical_key(value) for value in row]
            scores = []
            for label in self.classes_:
                prior = self.class_priors_[label]
                score = np.log(prior)
                for feature, category in enumerate(keys):
                    if category is None:
                        continue
                    category_total = self.feature_totals_[feature].get(category, 0)
                    numerator = self.feature_counts_[feature][label].get(category, 0) + alpha
                    denominator = category_total + alpha * len(self.classes_)
                    class_given_category = numerator / denominator
                    score += np.log(class_given_category) - np.log(prior)
                scores.append(score)
            result.append(scores)
        return np.asarray(result, dtype=float)

    def predict_proba(self, X):
        log_probabilities = self.predict_log_proba(X)
        maxima = np.max(log_probabilities, axis=1, keepdims=True)
        probabilities = np.exp(log_probabilities - maxima)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]


def create_model(alpha=1.0):
    return CategoricalNaiveBayes(alpha=alpha), False
