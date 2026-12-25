import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score

from benchmark import run_benchmark
from algorithms.supervised.classification.categorical_naive_bayes import CategoricalNaiveBayes


class NoScoreClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.value_ = self.classes_[0]
        return self

    def predict(self, X):
        return np.repeat(self.value_, len(X))


def run_clf(frame, algorithms=("decision_tree_clf",), **options):
    roles = {column: "cat" if frame[column].dtype == object else "num" for column in frame.columns[:-1]}
    roles["target"] = "target_clf"
    config = {"task": "classification", "roles": roles, "algorithms": list(algorithms),
              "evaluation_method": "stratified_kfold", "n_splits": 5, "random_state": 17,
              "debug_details": True, **options}
    return run_benchmark(frame, config)


def run_reg(frame, **options):
    return run_benchmark(frame, {"task": "regression", "roles": {"x": "num", "target": "target_reg"},
                                 "algorithms": ["linear_regression"], "evaluation_method": "kfold",
                                 "n_splits": 5, "random_state": 17, **options})


class EvaluationConfigurationTests(unittest.TestCase):
    def test_stratified_balanced_imbalanced_and_multiclass_oof_coverage(self):
        frames = [
            pd.DataFrame({"x": np.arange(50), "target": ["a", "b"] * 25}),
            pd.DataFrame({"x": np.arange(55), "target": ["major"] * 50 + ["minor"] * 5}),
            pd.DataFrame({"x": np.arange(60), "target": np.arange(60) % 3}),
        ]
        for frame in frames:
            with self.subTest(classes=frame.target.nunique()):
                result = run_clf(frame)
                self.assertEqual(result["evaluation_method"], "stratified_kfold")
                self.assertEqual(result["n_splits"], 5)
                self.assertEqual(result["evaluated_samples"], len(frame))
                test_rows = [r for fold in result["fold_distribution"] for r in fold["test_row_indices"]]
                self.assertEqual(sorted(test_rows), list(range(1, len(frame) + 1)))
                self.assertEqual(len(test_rows), len(set(test_rows)))
                model = result["models"][0]
                self.assertEqual(model["metrics"]["evaluated_samples"], len(frame))
                self.assertEqual(np.asarray(model["details"]["confusion_matrix"]).sum(), len(frame))

    def test_fold_count_validation_and_deterministic_random_state(self):
        frame = pd.DataFrame({"x": np.arange(40), "target": ["a"] * 20 + ["b"] * 20})
        first = run_clf(frame, n_splits=5, random_state=3)
        repeated = run_clf(frame, n_splits=5, random_state=3)
        changed = run_clf(frame, n_splits=5, random_state=4)
        self.assertEqual(first["fold_distribution"], repeated["fold_distribution"])
        self.assertNotEqual(first["fold_distribution"], changed["fold_distribution"])
        self.assertEqual(first["models"][0]["details"], repeated["models"][0]["details"])
        with self.assertRaisesRegex(ValueError, "Number of folds"):
            run_clf(frame, n_splits=1)
        with self.assertRaisesRegex(ValueError, "smallest class has 2"):
            run_clf(pd.DataFrame({"x": range(12), "target": ["a"] * 10 + ["b"] * 2}), n_splits=3)
        with self.assertRaisesRegex(ValueError, "requires at least 5 rows"):
            run_clf(pd.DataFrame({"x": range(4), "target": ["a", "a", "b", "b"]}))

    def test_regression_kfold_covers_every_row_and_is_deterministic(self):
        frame = pd.DataFrame({"x": np.arange(31, dtype=float), "target": np.arange(31) * 1.5 + 2})
        first = run_reg(frame)
        repeated = run_reg(frame)
        self.assertEqual(first["evaluation_method"], "kfold")
        self.assertEqual(first["fold_distribution"], repeated["fold_distribution"])
        self.assertEqual(first["evaluated_samples"], len(frame))
        self.assertEqual(first["models"][0]["metrics"]["evaluated_samples"], len(frame))
        self.assertEqual(first["models"][0]["metrics"], repeated["models"][0]["metrics"])

    def test_auc_modes_match_independent_sklearn_and_report_valid_fold_count(self):
        records = [
            ("Sunny", "Hot", "High", "Weak", "No"), ("Sunny", "Hot", "High", "Strong", "No"),
            ("Overcast", "Hot", "High", "Weak", "Yes"), ("Rain", "Mild", "High", "Weak", "Yes"),
            ("Rain", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Cool", "Normal", "Strong", "No"),
            ("Overcast", "Cool", "Normal", "Strong", "Yes"), ("Sunny", "Mild", "High", "Weak", "No"),
            ("Sunny", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Mild", "Normal", "Weak", "Yes"),
            ("Sunny", "Mild", "Normal", "Strong", "Yes"), ("Overcast", "Mild", "High", "Strong", "Yes"),
            ("Overcast", "Hot", "Normal", "Weak", "Yes"), ("Rain", "Mild", "High", "Strong", "No"),
        ]
        frame = pd.DataFrame(records, columns=["outlook", "temperature", "humidity", "wind", "target"])
        results = {}
        for method in ("pooled_oof", "mean_valid_folds"):
            results[method] = run_clf(frame, algorithms=("categorical_naive_bayes",), auc_aggregation=method)
        pooled = results["pooled_oof"]["models"][0]
        meaned = results["mean_valid_folds"]["models"][0]
        labels = pooled["details"]["labels"]
        ordered = sorted(pooled["debug_predictions"], key=lambda item: item["row_index"])
        actual = [item["actual"] for item in ordered]
        positive = np.asarray([item["probabilities"][labels[1]] for item in ordered])
        expected_pooled = roc_auc_score(actual, positive)
        self.assertAlmostEqual(pooled["metrics"]["auc"], expected_pooled)

        fold_scores = []
        for fold_number in range(1, 6):
            fold_rows = [item for item in ordered if item["fold"] == fold_number]
            fold_scores.append(roc_auc_score(
                [item["actual"] for item in fold_rows],
                [item["probabilities"][labels[1]] for item in fold_rows],
            ))
        expected_mean = float(np.mean(fold_scores))
        self.assertAlmostEqual(meaned["metrics"]["auc"], expected_mean)
        self.assertNotAlmostEqual(expected_pooled, expected_mean)
        self.assertEqual(meaned["metrics"]["auc_valid_folds"], len(fold_scores))
        self.assertEqual(meaned["metrics"]["auc_total_folds"], 5)

    def test_auc_unavailable_is_null_when_estimator_has_no_scores(self):
        frame = pd.DataFrame({"x": np.arange(20), "target": ["a", "b"] * 10})
        with patch("benchmark.get_classifier", return_value=(NoScoreClassifier(), False)):
            result = run_clf(frame, algorithms=("decision_tree_clf",))["models"][0]
        self.assertIsNone(result["metrics"]["auc"])
        self.assertEqual(result["metrics"]["auc_valid_folds"], 0)
        self.assertIsNotNone(result["details"]["auc_unavailable_reason"])

    def test_catnb_alpha_reaches_estimator_changes_probabilities_and_not_other_models(self):
        frame = pd.DataFrame({"color": ["red", "red", "red", "blue", "blue", "green"] * 5,
                              "shape": ["round", "round", "square", "round", "square", "square"] * 5,
                              "target": ["yes", "yes", "no", "no", "no", "yes"] * 5})
        roles = {"color": "cat", "shape": "cat", "target": "target_clf"}
        estimator_probabilities = {}
        benchmark_probabilities = {}
        for alpha in (0.5, 1.0, 2.0):
            estimator = CategoricalNaiveBayes(alpha=alpha).fit(frame[["color", "shape"]], frame.target)
            estimator_probabilities[alpha] = estimator.predict_proba(pd.DataFrame({"color": ["red"], "shape": ["round"]}))[0]
            result = run_benchmark(frame, {"task": "classification", "roles": roles,
                                           "algorithms": ["categorical_naive_bayes"],
                                           "algorithm_params": {"categorical_naive_bayes": {"alpha": alpha}},
                                           "evaluation_method": "stratified_kfold", "n_splits": 5,
                                           "debug_details": True})["models"][0]
            self.assertEqual(result["status"], "success", result.get("error"))
            self.assertEqual(result["algorithm"], "categorical_naive_bayes")
            self.assertTrue(np.isfinite(result["debug_predictions"][0]["probabilities"]["yes"]))
            benchmark_probabilities[alpha] = result["debug_predictions"][0]["probabilities"]
        self.assertFalse(np.allclose(estimator_probabilities[0.5], estimator_probabilities[1.0]))
        self.assertFalse(np.allclose(estimator_probabilities[1.0], estimator_probabilities[2.0]))
        self.assertNotEqual(benchmark_probabilities[0.5], benchmark_probabilities[1.0])
        self.assertNotEqual(benchmark_probabilities[1.0], benchmark_probabilities[2.0])
        for bad_alpha in (0, -1, float("inf"), float("nan")):
            with self.subTest(alpha=bad_alpha):
                with self.assertRaisesRegex(ValueError, "finite positive"):
                    CategoricalNaiveBayes(alpha=bad_alpha).fit(frame[["color", "shape"]], frame.target)
        invalid_result = run_benchmark(frame, {"task": "classification", "roles": roles,
            "algorithms": ["categorical_naive_bayes"], "algorithm_params": {"categorical_naive_bayes": {"alpha": 0}},
            "evaluation_method": "stratified_kfold", "n_splits": 5})["models"][0]
        self.assertEqual(invalid_result["status"], "error")
        self.assertIn("finite positive", invalid_result["error"])

        tree_results = []
        numeric = pd.DataFrame({"x": np.arange(30), "target": ["a", "b"] * 15})
        for alpha in (0.5, 2.0):
            tree_results.append(run_benchmark(numeric, {"task": "classification",
                "roles": {"x": "num", "target": "target_clf"}, "algorithms": ["decision_tree_clf"],
                "algorithm_params": {"categorical_naive_bayes": {"alpha": alpha}},
                "evaluation_method": "stratified_kfold", "n_splits": 5, "random_state": 7})["models"][0])
        self.assertEqual(tree_results[0]["details"], tree_results[1]["details"])

    def test_debug_flag_preserves_predictions_metrics_and_folds(self):
        frame = pd.DataFrame({"x": np.arange(40), "target": ["a", "b"] * 20})
        enabled = run_clf(frame, debug_details=True)
        disabled = run_clf(frame, debug_details=False)
        enabled_folds = [{k: v for k, v in fold.items() if k not in {"train_row_indices", "test_row_indices"}}
                         for fold in enabled["fold_distribution"]]
        self.assertEqual(enabled_folds, disabled["fold_distribution"])
        self.assertEqual(enabled["models"][0]["metrics"], disabled["models"][0]["metrics"])
        self.assertEqual(enabled["models"][0]["details"], disabled["models"][0]["details"])
        self.assertIn("debug_predictions", enabled["models"][0])
        self.assertNotIn("debug_predictions", disabled["models"][0])
        self.assertTrue(enabled["debug_details_enabled"])
        self.assertFalse(disabled["debug_details_enabled"])

    def test_all_rows_and_numeric_limit_use_consistent_selected_subset(self):
        frame = pd.DataFrame({"x": np.arange(1200), "target": ["a", "b"] * 600})
        all_rows = run_clf(frame, algorithms=("decision_tree_clf",), max_rows="All rows")
        limited = run_clf(frame, algorithms=("decision_tree_clf",), max_rows="1000")
        self.assertEqual(all_rows["rows_used"], 1200)
        self.assertEqual(all_rows["evaluated_samples"], 1200)
        self.assertEqual(all_rows["models"][0]["metrics"]["evaluated_samples"], 1200)
        self.assertEqual(limited["rows_used"], 1000)
        self.assertEqual(limited["evaluated_samples"], 1000)
        self.assertEqual(limited["models"][0]["metrics"]["evaluated_samples"], 1000)
        test_rows = [r for fold in limited["fold_distribution"] for r in fold["test_row_indices"]]
        self.assertEqual(len(test_rows), 1000)
        self.assertEqual(len(set(test_rows)), 1000)

    def test_row_limit_defaults_to_all_rows_and_presets_select_reproducible_samples(self):
        frame = pd.DataFrame({"x": np.arange(1200), "target": ["a", "b"] * 600})
        original = frame.copy(deep=True)
        all_rows = run_clf(frame)
        self.assertEqual(all_rows["rows_used"], len(frame))
        for limit in (100, 200, 500, 1000):
            with self.subTest(limit=limit):
                result = run_clf(frame, max_rows=str(limit), random_state=13)
                same_seed = run_clf(frame, max_rows=str(limit), random_state=13)
                self.assertEqual(result["rows_used"], limit)
                row_indices = {
                    row
                    for fold in result["fold_distribution"]
                    for row in fold["test_row_indices"]
                }
                same_seed_indices = {
                    row
                    for fold in same_seed["fold_distribution"]
                    for row in fold["test_row_indices"]
                }
                self.assertEqual(len(row_indices), limit)
                self.assertEqual(row_indices, same_seed_indices)
                self.assertEqual(result["sampling"]["strategy"], "stratified")
                self.assertEqual(result["sampling"]["rows_used"], limit)
        pd.testing.assert_frame_equal(frame, original)

    def test_custom_row_limit_and_validation(self):
        frame = pd.DataFrame({"x": np.arange(120), "target": ["a", "b"] * 60})
        result = run_clf(frame, max_rows="Custom", custom_max_rows=73)
        self.assertEqual(result["rows_used"], 73)
        for options, message in (({"custom_max_rows": None}, "positive whole number"),
                                 ({"custom_max_rows": 0}, "positive whole number"),
                                 ({"custom_max_rows": -2}, "positive whole number"),
                                 ({"custom_max_rows": 10.5}, "positive whole number")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                run_clf(frame, max_rows="Custom", **options)

    def test_preset_and_custom_limits_larger_than_dataset_use_all_rows_without_changing_config(self):
        frame = pd.DataFrame({"x": np.arange(14), "target": ["a", "b"] * 7})
        for config in ({"max_rows": "100"}, {"max_rows": "Custom", "custom_max_rows": 100}):
            with self.subTest(config=config):
                original_config = dict(config)
                result = run_clf(frame, **config)
                self.assertEqual(result["rows_used"], 14)
                self.assertEqual(result["evaluated_samples"], 14)
                self.assertEqual(config, original_config)

    def test_limit_above_dataset_size_does_not_bypass_evaluation_validation(self):
        frame = pd.DataFrame({"x": np.arange(4), "target": ["a", "b"] * 2})
        with self.assertRaisesRegex(ValueError, "K-Fold with 5 folds requires at least 5 rows; found 4"):
            run_clf(frame, max_rows="100", evaluation_method="kfold", n_splits=5)

    def test_row_limit_presets_also_apply_to_regression(self):
        frame = pd.DataFrame({"x": np.arange(1200, dtype=float), "target": np.arange(1200, dtype=float) * 2})
        for limit in (100, 200, 500, 1000):
            with self.subTest(limit=limit):
                result = run_reg(frame, max_rows=str(limit))
                self.assertEqual(result["rows_used"], limit)

    def test_row_limit_is_applied_before_every_classification_evaluation_strategy(self):
        frame = pd.DataFrame({"x": np.arange(120), "target": ["a", "b"] * 60})
        for method in ("holdout", "kfold", "stratified_kfold", "repeated_random_split", "repeated_kfold"):
            with self.subTest(method=method):
                result = run_clf(frame, max_rows="Custom", custom_max_rows=40,
                                 evaluation_method=method, repeats=2)
                self.assertEqual(result["rows_used"], 40)
                if method in ("repeated_random_split", "repeated_kfold"):
                    for repeat in result["models"][0]["repeat_results"]:
                        indices = {index for fold in repeat["fold_distribution"]
                                   for key in ("train_row_indices", "test_row_indices")
                                   for index in fold.get(key, [])}
                        self.assertEqual(len(indices), 40)
                        self.assertTrue(all(1 <= index <= len(frame) for index in indices))
                else:
                    indices = {index for fold in result["fold_distribution"]
                               for key in ("train_row_indices", "test_row_indices")
                               for index in fold.get(key, [])}
                    self.assertEqual(len(indices), 40)
                    self.assertTrue(all(1 <= index <= len(frame) for index in indices))

    def test_row_limit_is_applied_before_every_regression_evaluation_strategy(self):
        frame = pd.DataFrame({"x": np.arange(120, dtype=float), "target": np.arange(120, dtype=float) * 2})
        for method in ("holdout", "kfold", "repeated_random_split", "repeated_kfold"):
            with self.subTest(method=method):
                result = run_reg(frame, max_rows="Custom", custom_max_rows=40,
                                 evaluation_method=method, repeats=2, debug_details=True)
                self.assertEqual(result["rows_used"], 40)
                if method in ("repeated_random_split", "repeated_kfold"):
                    for repeat in result["models"][0]["repeat_results"]:
                        indices = {index for fold in repeat["fold_distribution"]
                                   for key in ("train_row_indices", "test_row_indices")
                                   for index in fold.get(key, [])}
                        self.assertEqual(len(indices), 40)
                        self.assertTrue(all(1 <= index <= len(frame) for index in indices))
                else:
                    indices = {index for fold in result["fold_distribution"]
                               for key in ("train_row_indices", "test_row_indices")
                               for index in fold.get(key, [])}
                    self.assertEqual(len(indices), 40)
                    self.assertTrue(all(1 <= index <= len(frame) for index in indices))

    def test_row_limit_rejects_values_that_cannot_support_evaluation(self):
        frame = pd.DataFrame({"x": np.arange(20), "target": ["a", "b"] * 10})
        with self.assertRaisesRegex(ValueError, "requires at least 5 rows"):
            run_clf(frame, max_rows="Custom", custom_max_rows=4)
        rare_prefix = pd.DataFrame({"x": np.arange(20), "target": ["a", "a", "a", "b"] + ["a", "b"] * 8})
        with self.assertRaisesRegex(ValueError, "preserve at least 2 rows per class"):
            run_clf(rare_prefix, max_rows="Custom", custom_max_rows=3, evaluation_method="holdout")

    def test_frontend_row_limit_control_is_configured_and_persisted(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        index = (root / "static/index.html").read_text(encoding="utf-8")
        app_js = (root / "static/js/app.js").read_text(encoding="utf-8")
        for value in ("All rows", "100", "200", "500", "1000", "Custom"):
            self.assertIn(f'value="{value}"', index)
        self.assertIn('id="customMaxRows"', index)
        self.assertIn('Using ${selected.toLocaleString()} of ${available.toLocaleString()} rows', app_js)
        self.assertIn('Using all ${available.toLocaleString()} available rows (limit: ${selected.toLocaleString()})', app_js)
        self.assertIn('Using all ${available.toLocaleString()} rows', app_js)
        self.assertIn('max_rows: $("maxRows").value', app_js)
        self.assertIn('custom_max_rows: $("customMaxRows").value', app_js)
        self.assertIn('$("customMaxRows").value = cfg.custom_max_rows', app_js)


if __name__ == "__main__":
    unittest.main()
