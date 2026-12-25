import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.naive_bayes import GaussianNB

from benchmark import run_benchmark


class InfiniteRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), np.inf)


def classification(frame, algorithm="decision_tree_clf", **extra):
    return run_benchmark(frame, {
        "task": "classification", "roles": {"x": "num", "target": "target_clf"},
        "algorithms": [algorithm], "evaluation_method": "holdout", "test_size": 0.25,
        "random_state": 13, **extra,
    })["models"][0]


def regression(frame, algorithm="linear_regression"):
    return run_benchmark(frame, {
        "task": "regression", "roles": {"x": "num", "target": "target_reg"},
        "algorithms": [algorithm], "evaluation_method": "holdout", "test_size": 0.25,
        "random_state": 13,
    })["models"][0]


class BenchmarkAccuracyAuditTests(unittest.TestCase):
    def test_binary_and_multiclass_metrics_and_confusion_match_sklearn(self):
        for classes in (2, 3):
            with self.subTest(classes=classes):
                frame = pd.DataFrame({"x": np.arange(36), "target": np.arange(36) % classes})
                result = classification(frame)
                self.assertEqual(result["status"], "success", result.get("error"))
                actual = np.asarray(result["details"]["actual"], dtype=int)
                predicted = np.asarray(result["details"]["predicted"], dtype=int)
                labels = sorted(frame.target.unique().tolist(), key=str)
                expected_cm = confusion_matrix(actual, predicted, labels=labels)
                self.assertEqual(np.asarray(result["details"]["confusion_matrix"]).shape, (classes, classes))
                np.testing.assert_array_equal(result["details"]["confusion_matrix"], expected_cm)
                self.assertEqual(expected_cm.sum(), len(actual))
                metrics = result["metrics"]
                self.assertAlmostEqual(metrics["accuracy"], accuracy_score(actual, predicted))
                self.assertAlmostEqual(metrics["precision"], precision_score(actual, predicted, average="weighted", zero_division=0))
                self.assertAlmostEqual(metrics["recall"], recall_score(actual, predicted, average="weighted", zero_division=0))
                self.assertAlmostEqual(metrics["f1_score"], f1_score(actual, predicted, average="weighted", zero_division=0))

    def test_constant_zero_variance_and_encoded_scaled_gaussian_nb(self):
        frame = pd.DataFrame({"x": [0, 1] * 15, "constant": 1, "category": ["a", "b"] * 15,
                              "target": ["n", "y"] * 15})
        # The categorical encoder can emit a fold-constant column; GaussianNB handles zero variance.
        with patch("benchmark.get_classifier", return_value=(GaussianNB(), True)):
            result = run_benchmark(frame, {
            "task": "classification", "roles": {"x": "num", "constant": "num", "category": "cat", "target": "target_clf"},
            "algorithms": ["naive_bayes"], "evaluation_method": "stratified_kfold", "n_splits": 3,
            })["models"][0]
        self.assertEqual(result["status"], "success", result.get("error"))
        self.assertEqual(result["metrics"]["evaluated_samples"], len(frame))

    def test_single_class_test_partition_has_full_class_matrix(self):
        frame = pd.DataFrame({"x": range(10), "target": ["a"] * 5 + ["b"] * 5})
        # Explicitly isolate two members of class b in test while retaining both classes in train.
        with patch("benchmark.train_test_split", return_value=(np.arange(8), np.array([8, 9]))):
            result = classification(frame)
        self.assertEqual(result["status"], "success", result.get("error"))
        matrix = np.asarray(result["details"]["confusion_matrix"])
        self.assertEqual(matrix.shape, (2, 2))
        self.assertEqual(matrix.sum(), 2)
        self.assertEqual(result["metrics"]["evaluated_samples"], 2)

    def test_regression_metrics_match_sklearn_and_one_sample_r2_is_null(self):
        frame = pd.DataFrame({"x": np.arange(20), "target": np.arange(20) * 2.0 + 1})
        result = regression(frame)
        actual, predicted = map(np.asarray, (result["details"]["actual"], result["details"]["predicted"]))
        metrics = result["metrics"]
        mse = mean_squared_error(actual, predicted)
        self.assertAlmostEqual(metrics["r2"], r2_score(actual, predicted))
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(mse))
        self.assertAlmostEqual(metrics["mae"], mean_absolute_error(actual, predicted))
        self.assertAlmostEqual(metrics["mse"], mse)

        tiny = pd.DataFrame({"x": [1, 2, 3, 4], "target": [3., 5., 7., 9.]})
        one = run_benchmark(tiny, {"task": "regression", "roles": {"x": "num", "target": "target_reg"},
                                   "algorithms": ["linear_regression"], "evaluation_method": "holdout",
                                   "test_size": 0.1, "random_state": 0})["models"][0]
        self.assertEqual(one["metrics"]["evaluated_samples"], 1)
        self.assertIsNone(one["metrics"]["r2"])
        self.assertIsNone(one["rank_score"])

    def test_constant_regression_target_zero_mape_and_nonfinite_targets(self):
        frame = pd.DataFrame({"x": range(12), "target": [0.] * 12})
        result = regression(frame)
        self.assertEqual(result["status"], "success", result.get("error"))
        self.assertIsNone(result["metrics"]["mape"])
        self.assertTrue(np.isfinite(result["metrics"]["mse"]))
        frame.loc[0, "target"] = np.inf
        result = regression(frame)
        self.assertEqual(result["status"], "success", result.get("error"))
        self.assertEqual(result["metrics"]["evaluated_samples"], 3)

    def test_nonfinite_model_predictions_are_individual_errors(self):
        frame = pd.DataFrame({"x": range(12), "target": np.arange(12, dtype=float)})
        with patch("benchmark.get_regressor", return_value=(InfiniteRegressor(), False)):
            result = regression(frame, "linear_regression")
        self.assertEqual(result["status"], "error")
        self.assertIn("non-finite regression predictions", result["error"])
        self.assertEqual(result["details"], {})
        self.assertIsNone(result["rank_score"])

    def test_missing_features_are_imputed_and_input_target_errors_are_explicit(self):
        frame = pd.DataFrame({"x": [0, 1, None, 3, 4, 5, 6, 7], "target": [0, 1] * 4})
        result = classification(frame)
        self.assertEqual(result["status"], "success", result.get("error"))
        invalid = frame.copy()
        invalid["target"] = "same"
        with self.assertRaisesRegex(ValueError, "at least two target classes"):
            classification(invalid)


if __name__ == "__main__":
    unittest.main()
