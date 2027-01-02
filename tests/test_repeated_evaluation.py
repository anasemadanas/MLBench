import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score

import benchmark as benchmark_module
from benchmark import run_benchmark
from algorithms.supervised.classification import get_classifier as real_get_classifier


class BrokenClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise RuntimeError("intentional repeat fit failure")

    def predict(self, X):
        raise AssertionError("predict should not run")


def classification_frame(rows=60):
    return pd.DataFrame({"x": np.arange(rows), "category": np.where(np.arange(rows) % 2, "odd", "even"),
                         "target": np.where(np.arange(rows) % 2, "yes", "no")})


def regression_frame(rows=61):
    x = np.arange(rows, dtype=float)
    return pd.DataFrame({"x": x, "target": 2.5 * x + np.sin(x)})


def run_classification(frame, method, **options):
    return run_benchmark(frame, {"task": "classification",
        "roles": {"x": "num", "category": "cat", "target": "target_clf"},
        "algorithms": ["decision_tree_clf"], "evaluation_method": method,
        "repeats": 10, "n_splits": 5, "training_size": 70,
        "random_state": 23, "debug_details": True, **options})


class RepeatedEvaluationTests(unittest.TestCase):
    def test_repeated_random_split_classification_runs_ten_stratified_repeats(self):
        result = run_classification(classification_frame(), "repeated_random_split")
        model = result["models"][0]
        self.assertEqual(result["repeats"], 10)
        self.assertEqual(result["training_size"], 70)
        self.assertEqual(result["train_rows"], 42)
        self.assertEqual(result["test_rows"], 18)
        self.assertGreaterEqual(result["estimated_preprocessing_work_units"], 0)
        self.assertEqual(len(model["repeat_results"]), 10)
        self.assertEqual(model["successful_repeats"], 10)
        self.assertEqual(model["failed_repeats"], 0)
        self.assertEqual(result["evaluated_samples"], 180)
        self.assertEqual(len(set(result["repeat_seeds"])), 10)
        self.assertTrue(all(repeat["status"] == "success" for repeat in model["repeat_results"]))
        for metric_name in ("accuracy", "precision", "recall", "f1_score", "auc", "mcc"):
            values = [repeat["metrics"][metric_name] for repeat in model["repeat_results"]
                      if repeat["metrics"].get(metric_name) is not None]
            self.assertAlmostEqual(model["metrics"][metric_name], np.mean(values))
            self.assertAlmostEqual(model["metrics_std"][metric_name], np.std(values, ddof=0))
        # Repeated random test membership is not constrained to one appearance per row.
        tested = [row for repeat in model["repeat_results"] for row in repeat["debug_predictions"]]
        counts = pd.Series([item["row_index"] for item in tested]).value_counts()
        self.assertTrue((counts > 1).any())
        self.assertTrue((counts == 0).any() or len(counts) < len(classification_frame()))
        test_signatures = [tuple(tuple(fold["test_row_indices"]) for fold in repeat["fold_distribution"])
                           for repeat in result["fold_distribution"]]
        self.assertEqual(len(set(test_signatures)), 10)

    def test_repeated_stratified_kfold_has_complete_oof_coverage_each_repeat(self):
        result = run_classification(classification_frame(), "repeated_kfold")
        model = result["models"][0]
        self.assertEqual(result["n_splits"], 5)
        self.assertEqual(result["evaluated_samples"], 60 * 10)
        self.assertEqual(len(model["repeat_results"]), 10)
        for repeat in model["repeat_results"]:
            rows = [row for fold in repeat["fold_distribution"] for row in fold["test_row_indices"]]
            self.assertEqual(sorted(rows), list(range(1, 61)))
            self.assertEqual(len(rows), len(set(rows)))
            self.assertEqual(len(repeat["fold_results"]), 5)
            self.assertEqual(repeat["metrics"]["evaluated_samples"], 60)
        signatures = [tuple(tuple(fold["test_row_indices"]) for fold in repeat["fold_distribution"])
                      for repeat in result["fold_distribution"]]
        self.assertEqual(len(set(signatures)), 10)

    def test_repeated_kfold_regression_runs_ten_repeats_and_aggregates_metrics(self):
        frame = regression_frame()
        result = run_benchmark(frame, {"task": "regression", "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["linear_regression"], "evaluation_method": "repeated_kfold",
            "n_splits": 5, "repeats": 10, "random_state": 9, "debug_details": True})
        model = result["models"][0]
        self.assertEqual(len(model["repeat_results"]), 10)
        self.assertEqual(result["evaluated_samples"], len(frame) * 10)
        for repeat in model["repeat_results"]:
            rows = [row for fold in repeat["fold_distribution"] for row in fold["test_row_indices"]]
            self.assertEqual(sorted(rows), list(range(1, len(frame) + 1)))
            self.assertEqual(len(rows), len(set(rows)))
        values = [repeat["metrics"]["mae"] for repeat in model["repeat_results"]]
        self.assertAlmostEqual(model["metrics"]["mae"], np.mean(values))
        self.assertAlmostEqual(model["metrics_std"]["mae"], np.std(values, ddof=0))

    def test_repeated_random_split_regression_runs_ten_independent_experiments(self):
        frame = regression_frame()
        result = run_benchmark(frame, {"task": "regression", "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["linear_regression"], "evaluation_method": "repeated_random_split",
            "training_size": 70, "repeats": 10, "random_state": 12})
        model = result["models"][0]
        self.assertEqual(len(model["repeat_results"]), 10)
        self.assertEqual(result["evaluated_samples"], 190)
        self.assertTrue(all(repeat["metrics"]["evaluated_samples"] == 19 for repeat in model["repeat_results"]))
        values = [repeat["metrics"]["rmse"] for repeat in model["repeat_results"]]
        self.assertAlmostEqual(model["metrics"]["rmse"], np.mean(values))
        self.assertAlmostEqual(model["metrics_std"]["rmse"], np.std(values, ddof=0))

    def test_same_seed_is_identical_and_different_seed_changes_splits(self):
        frame = classification_frame()
        first = run_classification(frame, "repeated_kfold", random_state=5)
        same = run_classification(frame, "repeated_kfold", random_state=5)
        changed = run_classification(frame, "repeated_kfold", random_state=6)
        self.assertEqual(first["repeat_seeds"], same["repeat_seeds"])
        self.assertEqual(first["fold_distribution"], same["fold_distribution"])
        self.assertEqual(first["models"][0]["metrics"], same["models"][0]["metrics"])
        self.assertNotEqual(first["fold_distribution"], changed["fold_distribution"])
        random_first = run_classification(frame, "repeated_random_split", random_state=5)
        random_same = run_classification(frame, "repeated_random_split", random_state=5)
        random_changed = run_classification(frame, "repeated_random_split", random_state=6)
        self.assertEqual(random_first["fold_distribution"], random_same["fold_distribution"])
        self.assertNotEqual(random_first["fold_distribution"], random_changed["fold_distribution"])

    def test_preprocessing_is_fitted_only_on_each_training_partition(self):
        frame = classification_frame(30)
        real_preprocessor = benchmark_module.make_preprocessor
        fitted_sizes = []

        class SpyPreprocessor:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def fit_transform(self, X, y=None):
                fitted_sizes.append(len(X))
                return self.wrapped.fit_transform(X, y)

            def transform(self, X):
                return self.wrapped.transform(X)

        with patch("benchmark.make_preprocessor", side_effect=lambda *args, **kwargs: SpyPreprocessor(real_preprocessor(*args, **kwargs))):
            result = run_classification(frame, "repeated_random_split", repeats=3)
        self.assertEqual(result["models"][0]["successful_repeats"], 3)
        self.assertEqual(len(fitted_sizes), 3)
        self.assertTrue(all(size == 21 for size in fitted_sizes))
        self.assertTrue(all(size < len(frame) for size in fitted_sizes))

    def test_repeated_debug_setting_only_changes_diagnostic_payload(self):
        frame = classification_frame(30)
        enabled = run_classification(frame, "repeated_kfold", repeats=2, debug_details=True)
        disabled = run_classification(frame, "repeated_kfold", repeats=2, debug_details=False)
        self.assertEqual(enabled["models"][0]["metrics"], disabled["models"][0]["metrics"])
        self.assertEqual(enabled["models"][0]["metrics_std"], disabled["models"][0]["metrics_std"])
        self.assertTrue(enabled["models"][0]["repeat_results"][0]["debug_predictions"])
        self.assertEqual(disabled["models"][0]["repeat_results"][0]["debug_predictions"], [])
        self.assertIn("test_row_indices", enabled["models"][0]["repeat_results"][0]["fold_distribution"][0])
        self.assertNotIn("test_row_indices", disabled["models"][0]["repeat_results"][0]["fold_distribution"][0])

    def test_small_datasets_and_rare_classes_fail_with_clear_errors(self):
        small = pd.DataFrame({"x": range(4), "category": ["a", "b", "a", "b"], "target": ["a", "b", "a", "b"]})
        with self.assertRaisesRegex(ValueError, "requires at least 5 rows"):
            run_classification(small, "repeated_kfold")
        rare = classification_frame(20)
        rare.loc[rare.index[-1], "target"] = "rare"
        with self.assertRaisesRegex(ValueError, "at least 2 rows"):
            run_classification(rare, "repeated_kfold")
        underfolded = pd.DataFrame({"x": range(23), "category": ["a", "b"] * 11 + ["a"],
                                    "target": ["major"] * 20 + ["minor"] * 3})
        with self.assertRaisesRegex(ValueError, "requires at least 5 rows in every class"):
            run_classification(underfolded, "repeated_kfold")
        one_each = pd.DataFrame({"x": range(8), "category": ["a", "b"] * 4,
                                 "target": ["a"] * 7 + ["b"]})
        with self.assertRaisesRegex(ValueError, "Each classification class needs at least 2 rows"):
            run_classification(one_each, "repeated_random_split")

    def test_repeat_failures_are_counted_and_do_not_look_successful(self):
        frame = classification_frame(30)
        calls = {"count": 0}

        def factory(name, params=None):
            calls["count"] += 1
            if calls["count"] == 1:
                return BrokenClassifier(), False
            return real_get_classifier(name, params)

        with patch("benchmark.get_classifier", side_effect=factory):
            result = run_classification(frame, "repeated_random_split", repeats=3)
        model = result["models"][0]
        self.assertEqual(model["successful_repeats"], 2)
        self.assertEqual(model["failed_repeats"], 1)
        self.assertEqual(model["repeat_results"][0]["status"], "error")
        self.assertIn("intentional repeat fit failure", model["repeat_results"][0]["error"])
        self.assertEqual(model["metrics"]["successful_repeats"], 2)
        self.assertEqual(model["metrics"]["failed_repeats"], 1)

    def test_single_test_row_produces_null_r2_and_null_r2_standard_deviation(self):
        frame = pd.DataFrame({"x": np.arange(5, dtype=float), "target": np.arange(5, dtype=float) * 2})
        result = run_benchmark(frame, {"task": "regression", "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["linear_regression"], "evaluation_method": "repeated_random_split",
            "repeats": 3, "training_size": 80, "random_state": 2})
        model = result["models"][0]
        self.assertEqual(model["successful_repeats"], 3)
        self.assertIsNone(model["metrics"]["r2"])
        self.assertIsNone(model["metrics_std"]["r2"])

    def test_auc_aggregation_is_applied_inside_each_repeat(self):
        frame = classification_frame(60)
        for aggregation in ("pooled_oof", "mean_valid_folds"):
            result = run_benchmark(frame, {"task": "classification",
                "roles": {"x": "num", "category": "cat", "target": "target_clf"},
                "algorithms": ["categorical_naive_bayes"], "evaluation_method": "repeated_kfold",
                "n_splits": 5, "repeats": 10, "random_state": 19,
                "auc_aggregation": aggregation})
            model = result["models"][0]
            repeat_auc = [repeat["metrics"]["auc"] for repeat in model["repeat_results"]]
            valid = [value for value in repeat_auc if value is not None]
            self.assertEqual(model["metrics"]["auc_valid_repeats"], len(valid))
            self.assertEqual(model["metrics"]["auc_total_repeats"], 10)
            self.assertAlmostEqual(model["metrics"]["auc"], float(np.mean(valid)))

    def test_existing_holdout_and_kfold_methods_remain_available(self):
        frame = classification_frame(30)
        holdout = run_classification(frame, "holdout", test_size=0.2)
        kfold = run_classification(frame, "stratified_kfold", n_splits=5)
        self.assertEqual(holdout["evaluation_method"], "holdout")
        self.assertEqual(holdout["evaluated_samples"], 6)
        self.assertEqual(kfold["evaluation_method"], "stratified_kfold")
        self.assertEqual(kfold["evaluated_samples"], len(frame))

    def test_frontend_exposes_and_round_trips_repeated_configuration(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        index = (root / "static/index.html").read_text(encoding="utf-8")
        app_js = (root / "static/js/app.js").read_text(encoding="utf-8")
        for method in ("repeated_random_split", "repeated_kfold"):
            self.assertIn(f'value="{method}"', index)
            self.assertIn(f'"{method}"', app_js)
        self.assertIn('repeats: Number($("repeatCount").value)', app_js)
        self.assertIn('training_size: Number($("trainingSize").value)', app_js)
        self.assertIn('$("repeatCount").value =', app_js)
        self.assertIn('$("trainingSize").value =', app_js)


if __name__ == "__main__":
    unittest.main()
