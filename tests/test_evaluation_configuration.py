import unittest
import re
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, MaxAbsScaler, StandardScaler, TargetEncoder
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.feature_selection import f_classif, mutual_info_classif, SelectKBest, SelectPercentile
from scipy import sparse
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss,
    r2_score, mean_squared_error, mean_absolute_error, median_absolute_error,
    max_error, explained_variance_score, mean_squared_log_error,
    mean_absolute_percentage_error, mean_pinball_loss,
)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from benchmark import SUPPORTED_EVALUATION_METHODS, run_benchmark, _finite_metric_value, _safe_cohen_kappa, _multiclass_decision_auc, _sample_benchmark_rows
from algorithms.supervised.classification.categorical_naive_bayes import CategoricalNaiveBayes
from algorithms.supervised.classification import get_classifier
from core.common.preprocessing import (
    BoundedIterativeImputer, BoundedKNNImputer, BoundedOneHotEncoder, BoundedRFE, FeatureSpaceGuard,
    make_feature_selector, make_preprocessor,
)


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
    def test_ui_evaluation_protocols_match_backend_supported_inventory(self):
        template = (Path(__file__).resolve().parents[1] / "static" / "index.html").read_text(encoding="utf-8")
        selector = template.split('<select id="evaluationMethod"', 1)[1].split("</select>", 1)[0]
        ui_methods = set(re.findall(r'<option\b[^>]*\bvalue="([^"]+)"', selector))
        self.assertEqual(len(SUPPORTED_EVALUATION_METHODS), 17)
        self.assertEqual(ui_methods, set(SUPPORTED_EVALUATION_METHODS))

    def test_undefined_metric_values_are_serialized_as_null(self):
        self.assertIsNone(_finite_metric_value(float("nan")))
        self.assertEqual(_finite_metric_value(0.75), 0.75)

    def test_time_series_nested_search_matches_direct_sklearn_on_identical_splits(self):
        count = 60
        frame = pd.DataFrame({
            "signal": np.where(np.arange(count) % 2 == 0, -1.0, 1.0),
            "trend": np.arange(count, dtype=float),
            "when": np.arange(count),
            "target": np.where(np.arange(count) % 2 == 0, "a", "b"),
        })
        config = {
            "task": "classification",
            "roles": {"signal": "num", "trend": "num", "when": "time", "target": "target_clf"},
            "algorithms": ["logistic_regression"],
            "evaluation_method": "time_series_split",
            "n_splits": 3,
            "time_gap": 1,
            "random_state": 17,
            "debug_details": True,
            "optimization": {
                "method": "grid_search", "cv": 2, "scoring": "accuracy",
                "parameter_spaces": {"logistic_regression": {"C": [0.1, 1.0, 10.0]}},
            },
        }
        result = run_benchmark(frame, config)
        self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))
        outer = TimeSeriesSplit(n_splits=3, gap=1)
        inner = TimeSeriesSplit(n_splits=2, gap=1)
        rows = frame[["signal", "trend"]]
        labels = frame["target"]
        expected_actual, expected_predicted = [], []
        model = result["models"][0]
        self.assertEqual(result["estimated_fit_units"], 21)
        for (train, test), fold in zip(outer.split(rows), model["fold_results"]):
            direct = GridSearchCV(
                Pipeline([
                    ("preprocessor", make_preprocessor(["signal", "trend"], [], True)),
                    ("model", LogisticRegression(max_iter=2000)),
                ]), {"model__C": [0.1, 1.0, 10.0]},
                cv=inner, scoring="accuracy", n_jobs=1, refit=True,
            )
            direct.fit(rows.iloc[train], labels.iloc[train])
            self.assertEqual(fold["optimization"]["best_parameters"]["C"], direct.best_params_["model__C"])
            expected_actual.extend(labels.iloc[test].tolist())
            expected_predicted.extend(direct.predict(rows.iloc[test]).tolist())
        self.assertEqual(model["metrics"]["accuracy"], float(np.mean(np.asarray(expected_actual) == np.asarray(expected_predicted))))
        self.assertEqual(result["split_count"], 3)

    def test_inner_cv_rejects_outer_folds_without_enough_class_rows(self):
        frame = pd.DataFrame({
            "x": np.arange(18),
            "target": ["a"] * 9 + ["b"] * 9,
        })
        with self.assertRaisesRegex(ValueError, "Inner stratified CV.*outer fold"):
            run_benchmark(frame, {
                "task": "classification",
                "roles": {"x": "num", "target": "target_clf"},
                "algorithms": ["logistic_regression"],
                "evaluation_method": "stratified_kfold", "n_splits": 3,
                "optimization": {
                    "method": "grid_search", "cv": 7,
                    "parameter_spaces": {"logistic_regression": {"C": [1.0]}},
                },
            })

    def test_search_rejects_scorer_for_the_wrong_learning_task(self):
        frame = pd.DataFrame({"x": np.arange(18), "target": ["a", "b"] * 9})
        with self.assertRaisesRegex(ValueError, "regression scorer"):
            run_benchmark(frame, {
                "task": "classification",
                "roles": {"x": "num", "target": "target_clf"},
                "algorithms": ["logistic_regression"],
                "evaluation_method": "stratified_kfold", "n_splits": 3,
                "optimization": {
                    "method": "grid_search", "cv": 2, "scoring": "r2",
                    "parameter_spaces": {"logistic_regression": {"C": [1.0]}},
                },
            })

    def test_multiclass_binary_search_scorer_is_rejected_before_fitting(self):
        frame = pd.DataFrame({"x": np.arange(30), "target": np.repeat(["a", "b", "c"], 10)})
        with self.assertRaisesRegex(ValueError, "requires binary classification"):
            run_benchmark(frame, {
                "task": "classification",
                "roles": {"x": "num", "target": "target_clf"},
                "algorithms": ["logistic_regression"],
                "evaluation_method": "stratified_kfold", "n_splits": 3,
                "optimization": {
                    "method": "grid_search", "cv": 2, "scoring": "roc_auc",
                    "parameter_spaces": {"logistic_regression": {"C": [1.0]}},
                },
            })

    def test_inner_group_cv_validates_each_outer_training_group_count(self):
        groups = np.repeat(np.arange(6), 2)
        frame = pd.DataFrame({
            "x": np.arange(12), "group": groups,
            "target": np.tile(["a", "b"], 6),
        })
        with self.assertRaisesRegex(ValueError, "Inner group CV.*outer fold"):
            run_benchmark(frame, {
                "task": "classification",
                "roles": {"x": "num", "group": "group", "target": "target_clf"},
                "algorithms": ["logistic_regression"],
                "evaluation_method": "group_kfold", "n_splits": 3,
                "optimization": {
                    "method": "grid_search", "cv": 5,
                    "parameter_spaces": {"logistic_regression": {"C": [1.0]}},
                },
            })

    def test_regression_search_validates_scorer_target_domain(self):
        frame = pd.DataFrame({"x": np.arange(12), "target": np.linspace(-2, 2, 12)})
        for scoring in ("neg_mean_squared_log_error", "neg_mean_poisson_deviance"):
            with self.subTest(scoring=scoring):
                with self.assertRaisesRegex(ValueError, "requires non-negative"):
                    run_benchmark(frame, {
                        "task": "regression",
                        "roles": {"x": "num", "target": "target_reg"},
                        "algorithms": ["linear_regression"],
                        "evaluation_method": "kfold", "n_splits": 3,
                        "optimization": {
                            "method": "grid_search", "cv": 2, "scoring": scoring,
                            "parameter_spaces": {"linear_regression": {"fit_intercept": [True]}},
                        },
                    })


    def test_configurable_preprocessing_strategies_and_fold_local_fit(self):
        train = pd.DataFrame({"x": [0.0, 2.0, np.nan], "kind": ["a", "b", None]})
        held_out = pd.DataFrame({"x": [100.0], "kind": ["unseen"]})
        transformer = make_preprocessor(
            ["x"], ["kind"], True,
            options={"numeric_imputation": "mean", "categorical_imputation": "constant",
                     "scaling": "minmax", "encoding": "ordinal"},
        )
        train_values = transformer.fit_transform(train)
        test_values = transformer.transform(held_out)
        self.assertEqual(train_values.shape, (3, 2))
        self.assertGreater(test_values[0, 0], 1.0)
        self.assertEqual(test_values[0, 1], -1.0)
        self.assertTrue(np.isfinite(train_values).all())
        mixed_category = pd.DataFrame({"kind": [1, 2, None, 1]})
        mixed_preprocessor = make_preprocessor(
            [], ["kind"], True,
            options={"categorical_imputation": "constant", "encoding": "onehot"},
        )
        mixed_encoded = mixed_preprocessor.fit_transform(mixed_category)
        self.assertEqual(mixed_encoded.shape[0], 4)

    def test_feature_selection_runs_inside_each_outer_fold(self):
        rng = np.random.RandomState(21)
        signal = np.r_[np.full(30, -2.0), np.full(30, 2.0)]
        frame = pd.DataFrame({"signal": signal, "noise_a": rng.normal(size=60),
                              "noise_b": rng.normal(size=60),
                              "target": np.r_[np.zeros(30, dtype=int), np.ones(30, dtype=int)]})
        result = run_clf(
            frame, algorithms=("logistic_regression",),
            feature_selection={"method": "k_best", "k": 1, "score": "f"},
            preprocessing={"numeric_imputation": "median", "scaling": "robust"},
            optimization={"method": "grid_search", "cv": 3,
                          "parameter_spaces": {"logistic_regression": {"C": [0.1, 1.0]}}},
        )
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertEqual(model["metrics"]["evaluated_samples"], len(frame))
        self.assertEqual(len(model["fold_results"]), 5)
        self.assertTrue(all("optimization" in fold for fold in model["fold_results"]))
        self.assertTrue(all(fold["feature_selection"]["selected_features_total"] == 1
                            for fold in model["fold_results"]))

    def test_feature_selection_and_preprocessing_reject_invalid_options(self):
        frame = pd.DataFrame({"x": np.arange(20), "target": [0, 1] * 10})
        with self.assertRaisesRegex(ValueError, "must be an integer from 1 to 500"):
            run_clf(frame, feature_selection={"method": "k_best", "k": 0})
        with self.assertRaisesRegex(ValueError, "scaling must be"):
            run_clf(frame, preprocessing={"scaling": "unitary"})

    def test_all_scalers_and_imputers_match_direct_sklearn(self):
        values = np.array([[0.0, 2.0], [2.0, np.nan], [8.0, 6.0], [4.0, 4.0]])
        scaler_types = {
            "standard": StandardScaler, "minmax": MinMaxScaler,
            "robust": RobustScaler, "maxabs": MaxAbsScaler,
        }
        for name, scaler_type in scaler_types.items():
            with self.subTest(scaling=name):
                options = {"numeric_imputation": "median", "scaling": name}
                actual = make_preprocessor(["x", "z"], [], True, options=options).fit_transform(
                    pd.DataFrame(values, columns=["x", "z"])
                )
                filled = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
                expected = scaler_type().fit_transform(filled)
                np.testing.assert_allclose(actual, expected)

        from sklearn.impute import IterativeImputer
        for name, direct in (("knn", KNNImputer(n_neighbors=2)),
                             ("iterative", IterativeImputer(max_iter=2, random_state=17, skip_complete=True))):
            with self.subTest(imputation=name):
                options = {"numeric_imputation": name, "imputation_neighbors": 2,
                           "imputation_max_iter": 2, "scaling": "none"}
                direct_result = direct.fit_transform(values)
                actual = make_preprocessor(["x", "z"], [], True, options=options).fit_transform(
                    pd.DataFrame(values, columns=["x", "z"])
                )
                np.testing.assert_allclose(actual, direct_result)

    def test_target_encoding_cross_fits_training_rows_and_matches_sklearn(self):
        frame = pd.DataFrame({"category": ["a", "a", "a", "b", "b", "b", "c", "c", "c"]})
        target = np.array([0., 0., 1., 0., 1., 1., 0., 1., 1.])
        options = {"encoding": "target", "target_encoder_cv": 3,
                   "categorical_imputation": "constant", "scaling": "none"}
        actual = make_preprocessor([], ["category"], False, options=options,
                                   random_state=19).fit_transform(frame, target)
        direct = TargetEncoder(cv=3, shuffle=True, random_state=19).fit_transform(
            frame[["category"]].astype(str), target
        )
        np.testing.assert_allclose(actual, direct)
        full_fit = TargetEncoder(cv=3, shuffle=True, random_state=19).fit(
            frame[["category"]].astype(str), target
        ).transform(frame[["category"]].astype(str))
        self.assertFalse(np.allclose(actual, full_fit))

    def test_sparse_unknown_categories_and_feature_names_are_preserved(self):
        train = pd.DataFrame({"kind": [f"category-{i}" for i in range(30)]})
        preprocessor = make_preprocessor([], ["kind"], False, options={
            "encoding": "onehot", "max_categories": 100, "scaling": "none",
        })
        encoded = preprocessor.fit_transform(train)
        self.assertTrue(sparse.issparse(encoded))
        unknown = preprocessor.transform(pd.DataFrame({"kind": ["not-seen"]}))
        self.assertTrue(sparse.issparse(unknown))
        self.assertEqual(unknown.nnz, 0)
        names = preprocessor.get_feature_names_out()
        self.assertEqual(len(names), encoded.shape[1])
        self.assertIn("category-0", " ".join(names))

    def test_discretizers_and_constant_columns_match_direct_sklearn(self):
        values = np.array([[0.0, 4.0], [1.0, 4.0], [2.0, 4.0], [3.0, 4.0], [8.0, 4.0]])
        for strategy in ("uniform", "quantile", "kmeans"):
            with self.subTest(strategy=strategy):
                options = {"numeric_imputation": "median", "scaling": "none",
                           "discretization": strategy, "discretization_bins": 3}
                actual = make_preprocessor(["x", "constant"], [], False, options=options,
                                           random_state=13).fit_transform(
                    pd.DataFrame(values, columns=["x", "constant"])
                )
                direct = KBinsDiscretizer(
                    n_bins=3, encode="ordinal", strategy=strategy,
                    subsample=200_000, random_state=13,
                ).fit_transform(values)
                np.testing.assert_allclose(actual, direct)

    def test_onehot_feature_limit_is_checked_before_encoder_fit(self):
        values = np.array([[f"v{row}_{column}" for column in range(21)] for row in range(1000)], dtype=object)
        with self.assertRaisesRegex(ValueError, "One-hot encoding would produce at most 21000 features"):
            BoundedOneHotEncoder(handle_unknown="ignore", max_categories=1000).fit(values)

    def test_target_encoder_cv_cannot_exceed_smallest_training_fold(self):
        frame = pd.DataFrame({"kind": ["a", "b"] * 10, "target": [0, 1] * 10})
        with self.assertRaisesRegex(ValueError, "target_encoder_cv cannot exceed the smallest class count"):
            run_benchmark(frame, {
                "task": "classification", "roles": {"kind": "cat", "target": "target_clf"},
                "algorithms": ["decision_tree_clf"], "evaluation_method": "stratified_kfold",
                "n_splits": 5, "preprocessing": {"encoding": "target", "target_encoder_cv": 10},
            })

    def test_feature_selectors_match_direct_sklearn_and_keep_selected_names(self):
        rng = np.random.RandomState(31)
        values = rng.normal(size=(40, 5))
        target = (values[:, 0] + values[:, 1] > 0).astype(int)
        for score, direct_score in (("f", f_classif), ("mutual_info", mutual_info_classif)):
            for method in ("k_best", "percentile"):
                with self.subTest(method=method, score=score):
                    settings = {"method": method, "score": score,
                                "k": 2} if method == "k_best" else {
                                    "method": method, "score": score, "percentile": 40,
                                }
                    selector = make_feature_selector(settings, "classification", random_state=17)
                    direct_function = direct_score if score == "f" else lambda x, y: mutual_info_classif(x, y, random_state=17)
                    reference = (SelectKBest(direct_function, k=2) if method == "k_best"
                                 else SelectPercentile(direct_function, percentile=40))
                    expected = reference.fit(values, target).get_support()
                    actual = selector.fit(values, target).get_support()
                    np.testing.assert_array_equal(actual, expected)
        for method in ("select_from_model", "rfe"):
            settings = {"method": method, "max_features": 2} if method == "select_from_model" else {
                "method": method, "max_features": 2, "step": 0.5,
            }
            selector = make_feature_selector(settings,
                                             "classification", random_state=17)
            selector.fit(values, target)
            self.assertEqual(int(selector.get_support().sum()), 2)

    def test_expensive_transformations_and_selectors_fail_before_unbounded_work(self):
        with self.assertRaisesRegex(ValueError, "limited to 2500 training rows"):
            BoundedKNNImputer(n_neighbors=2).fit(np.ones((2501, 1)))
        with self.assertRaisesRegex(ValueError, "bounded work limit"):
            BoundedIterativeImputer(max_iter=5).fit(np.ones((100, 100)))
        with self.assertRaisesRegex(ValueError, "limited to 200 transformed features"):
            BoundedRFE(LogisticRegression(), n_features_to_select=1).fit(np.ones((2, 201)), [0, 1])
        with self.assertRaisesRegex(ValueError, "the limit is 20000"):
            FeatureSpaceGuard().fit(np.zeros((2, 20_001)))

    def test_target_encoding_rejects_unsupervised_group_and_temporal_use(self):
        with self.assertRaisesRegex(ValueError, "requires supervised training labels"):
            make_preprocessor([], ["kind"], False, options={"encoding": "target"}, target_available=False)
        with self.assertRaisesRegex(ValueError, "unavailable for group or time-ordered"):
            make_preprocessor([], ["kind"], False, options={"encoding": "target"},
                              evaluation_method="group_kfold")

    def test_permutation_importance_is_bounded_and_uses_held_out_folds(self):
        rng = np.random.RandomState(23)
        frame = pd.DataFrame({
            "signal": np.r_[np.full(30, -2.0), np.full(30, 2.0)],
            "noise": rng.normal(size=60),
            "target": [0] * 30 + [1] * 30,
        })
        result = run_clf(frame, algorithms=("logistic_regression",),
                         explainability={"permutation_importance": True})
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertEqual(model["explainability"]["method"], "permutation_importance")
        self.assertEqual(model["explainability"]["folds_used"], 5)
        self.assertTrue(any("signal" in item["feature"] for item in model["explainability"]["features"]))

    def test_native_importance_and_linear_coefficients_preserve_fitted_feature_and_class_mapping(self):
        signal = np.r_[np.linspace(-3, -1, 20), np.linspace(1, 3, 20)]
        frame = pd.DataFrame({"signal": signal, "noise": np.sin(np.arange(40)),
                              "target": ["no"] * 20 + ["yes"] * 20})
        result = run_clf(frame, algorithms=("logistic_regression", "random_forest_clf"))
        models = {model["algorithm"]: model for model in result["models"]}
        linear = models["logistic_regression"]
        forest = models["random_forest_clf"]
        self.assertTrue(linear["explainability"]["linear_coefficients"]["available"])
        self.assertFalse(linear["explainability"]["native_importance"]["available"])
        self.assertTrue(forest["explainability"]["native_importance"]["available"])
        self.assertFalse(forest["explainability"]["linear_coefficients"]["available"])
        output = linear["explainability"]["linear_coefficients"]["outputs"][0]
        self.assertEqual(output["output"], "yes")

        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=17)
        direct_coefficients = []
        for train_indices, _ in splits.split(frame[["signal", "noise"]], frame["target"]):
            preprocessor = make_preprocessor(["signal", "noise"], [], True)
            train_values = preprocessor.fit_transform(frame.iloc[train_indices][["signal", "noise"]])
            estimator, _ = get_classifier("logistic_regression", {})
            estimator.fit(train_values, frame.iloc[train_indices]["target"])
            direct_coefficients.append(estimator.coef_[0])
        direct_mean = np.mean(direct_coefficients, axis=0)
        by_name = {item["feature"]: item["mean_coefficient"] for item in output["features"]}
        names = make_preprocessor(["signal", "noise"], [], True).fit(
            frame[["signal", "noise"]]
        ).get_feature_names_out()
        for feature, value in zip(names, direct_mean):
            self.assertAlmostEqual(by_name[feature], float(value), places=9)
        self.assertTrue(any(item["feature"] == "numeric__signal" for item in forest["explainability"]["native_importance"]["features"]))

    def test_class_weight_balancing_is_exposed_on_svm(self):
        frame = pd.DataFrame({"x": np.r_[np.arange(40), np.arange(5) + 100],
                              "target": ["major"] * 40 + ["minor"] * 5})
        result = run_clf(frame, algorithms=("svm",), algorithm_params={
            "svm": {"class_weight": "balanced", "kernel": "linear"},
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))

    def test_grouped_stacking_uses_group_disjoint_inner_folds(self):
        group_ids = np.repeat(np.arange(24), 2)
        labels = np.repeat(np.arange(24) % 2, 2)
        frame = pd.DataFrame({"x": labels * 4 + np.linspace(0, 0.2, len(labels)),
                              "group": group_ids, "target": labels})
        roles = {"x": "num", "group": "group", "target": "target_clf"}
        result = run_clf(
            frame, algorithms=("stacking_clf",), roles=roles,
            evaluation_method="group_kfold", n_splits=3,
            algorithm_params={"stacking_clf": {"cv": 3, "n_estimators": 5}},
        )
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        for fold in result["fold_distribution"]:
            train_groups = {int(frame.iloc[row - 1]["group"]) for row in fold["train_row_indices"]}
            test_groups = {int(frame.iloc[row - 1]["group"]) for row in fold["test_row_indices"]}
            self.assertFalse(train_groups & test_groups)

    def test_shuffle_splitters_and_group_shuffle_split_use_native_sklearn_folds(self):
        labels = np.tile([0, 1], 30)
        frame = pd.DataFrame({"x": labels * 3 + np.linspace(0, 1, len(labels)),
                              "group": np.repeat(np.arange(30), 2), "target": labels})
        for method in ("shuffle_split", "stratified_shuffle_split"):
            with self.subTest(method=method):
                result = run_clf(frame, algorithms=("logistic_regression",),
                                 evaluation_method=method, n_splits=4, test_size=0.25)
                self.assertEqual(result["split_count"], 4)
                self.assertGreater(result["models"][0]["metrics"]["evaluated_samples"], 0)
                self.assertEqual(result["models"][0]["status"], "success")
        grouped = run_clf(
            frame, algorithms=("logistic_regression",), roles={
                "x": "num", "group": "group", "target": "target_clf",
            }, evaluation_method="group_shuffle_split", repeats=5, test_size=0.25,
        )
        self.assertEqual(grouped["split_count"], 5)
        for fold in grouped["fold_distribution"]:
            train_groups = {int(frame.iloc[row - 1]["group"]) for row in fold["train_row_indices"]}
            test_groups = {int(frame.iloc[row - 1]["group"]) for row in fold["test_row_indices"]}
            self.assertFalse(train_groups & test_groups)

    def test_leave_one_group_out_and_leave_p_groups_out_aggregate_predictions(self):
        group_ids = np.repeat(np.arange(10), 2)
        labels = np.repeat(np.arange(10) % 2, 2)
        frame = pd.DataFrame({"x": labels * 4 + np.linspace(0, 0.1, len(labels)),
                              "group": group_ids, "target": labels})
        roles = {"x": "num", "group": "group", "target": "target_clf"}
        for method, p_out in (("leave_one_group_out", 1), ("leave_p_groups_out", 2)):
            with self.subTest(method=method):
                result = run_clf(frame, algorithms=("logistic_regression",), roles=roles,
                                 evaluation_method=method, group_p_out=p_out)
                self.assertEqual(result["models"][0]["status"], "success")
                self.assertEqual(result["models"][0]["metrics"]["evaluated_samples"], len(frame))
                self.assertEqual(result["split_count"], 10 if p_out == 1 else 45)

    def test_binary_auc_probability_column_alignment_unit_cases(self):
        cases = [
            (np.array([0, 0, 1, 1]), np.array([[.9, .1], [.8, .2], [.2, .8], [.1, .9]]), 1.0),
            (np.array([0, 0, 1, 1]), np.array([[.6, .4], [.3, .7], [.4, .6], [.8, .2]]), .25),
            (np.array([0, 0, 1, 1]), np.array([[.1, .9], [.2, .8], [.8, .2], [.9, .1]]), 0.0),
        ]
        # Explicit estimator order is [2, 10]; application label order is [10, 2].
        estimator_classes = np.array([2, 10])
        app_labels = [10, 2]
        for actual, estimator_probabilities, expected in cases:
            by_app_label = estimator_probabilities[:, [list(estimator_classes).index(label) for label in app_labels]]
            positive_index = app_labels.index(10)
            observed = roc_auc_score(actual, by_app_label[:, positive_index])
            direct = roc_auc_score(actual, estimator_probabilities[:, list(estimator_classes).index(10)])
            self.assertAlmostEqual(observed, direct)
            self.assertAlmostEqual(observed, expected)

    def test_binary_auc_uses_probability_for_sklearn_positive_label_across_label_orders(self):
        cases = [([-1, 1], 1), ([-2, -1], -1), (["a", "z"], "z"), ([2, 10], 10)]
        for labels, positive in cases:
            with self.subTest(labels=labels):
                y = [labels[i % 2] for i in range(40)]
                x = np.where(np.asarray(y) == labels[0], -2.0, 2.0)
                frame = pd.DataFrame({"x": x, "target": y})
                result = run_clf(frame, algorithms=("logistic_regression",))
                model = result["models"][0]
                ordered = sorted(model["debug_predictions"], key=lambda item: item["row_index"])
                expected = roc_auc_score(
                    [item["actual"] for item in ordered],
                    [item["probabilities"][str(positive)] for item in ordered],
                )
                self.assertAlmostEqual(model["metrics"]["auc"], expected)
                self.assertAlmostEqual(model["metrics"]["auc"], 1.0)

    def test_binary_auc_lexical_numeric_order_regression(self):
        frame = pd.DataFrame({"x": np.repeat([-2.0, 2.0], 20), "target": [-2] * 20 + [-1] * 20})
        result = run_clf(frame, algorithms=("logistic_regression",))
        self.assertAlmostEqual(result["models"][0]["metrics"]["auc"], 1.0)

    def test_multiclass_auc_remains_weighted_ovr(self):
        frame = pd.DataFrame({"x": np.repeat([-2.0, 0.0, 2.0], 20), "target": np.repeat([0, 1, 2], 20)})
        result = run_clf(frame, algorithms=("logistic_regression",))["models"][0]
        ordered = sorted(result["debug_predictions"], key=lambda item: item["row_index"])
        direct = roc_auc_score([item["actual"] for item in ordered],
                               [list(item["probabilities"].values()) for item in ordered],
                               labels=[0, 1, 2], multi_class="ovr", average="weighted")
        self.assertAlmostEqual(result["metrics"]["auc"], direct)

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
        first = run_benchmark(frame, {"task": "regression", "roles": {"x": "num", "target": "target_reg"},
                                      "algorithms": ["linear_regression"], "evaluation_method": "kfold",
                                      "n_splits": 5, "random_state": 17, "debug_details": True})
        repeated = run_benchmark(frame, {"task": "regression", "roles": {"x": "num", "target": "target_reg"},
                                         "algorithms": ["linear_regression"], "evaluation_method": "kfold",
                                         "n_splits": 5, "random_state": 17, "debug_details": True})
        self.assertEqual(first["evaluation_method"], "kfold")
        self.assertEqual(first["fold_distribution"], repeated["fold_distribution"])
        self.assertEqual(first["evaluated_samples"], len(frame))
        self.assertEqual(first["models"][0]["metrics"]["evaluated_samples"], len(frame))
        self.assertEqual(first["models"][0]["metrics"], repeated["models"][0]["metrics"])
        model = first["models"][0]
        actual = np.asarray(model["details"]["actual"], dtype=float)
        predicted = np.asarray(model["details"]["predicted"], dtype=float)
        metrics = model["metrics"]
        mse = mean_squared_error(actual, predicted)
        self.assertAlmostEqual(metrics["r2"], r2_score(actual, predicted))
        self.assertAlmostEqual(metrics["mae"], mean_absolute_error(actual, predicted))
        self.assertAlmostEqual(metrics["mse"], mse)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(mse))
        self.assertAlmostEqual(metrics["median_absolute_error"], median_absolute_error(actual, predicted))
        self.assertAlmostEqual(metrics["max_error"], max_error(actual, predicted))
        self.assertAlmostEqual(metrics["explained_variance"], explained_variance_score(actual, predicted))
        self.assertAlmostEqual(metrics["mean_squared_log_error"], mean_squared_log_error(actual, predicted))
        self.assertAlmostEqual(metrics["mean_absolute_percentage_error"], mean_absolute_percentage_error(actual, predicted))
        self.assertAlmostEqual(metrics["mean_pinball_loss"], mean_pinball_loss(actual, predicted))
        self.assertAlmostEqual(metrics["mape"], mean_absolute_percentage_error(actual, predicted) * 100)

    def test_group_and_stratified_group_splits_keep_groups_disjoint(self):
        groups = np.repeat(np.arange(12), 2)
        frame = pd.DataFrame({
            "x": np.arange(24), "group_id": groups,
            "target": np.tile(["a", "b"], 12),
        })
        for method in ("group_kfold", "stratified_group_kfold"):
            result = run_clf(
                frame, evaluation_method=method, n_splits=3,
                roles={"x": "num", "group_id": "group", "target": "target_clf"},
            )
            self.assertEqual(result["evaluation_method"], method)
            for fold in result["fold_distribution"]:
                train = {groups[index - 1] for index in fold["train_row_indices"]}
                test = {groups[index - 1] for index in fold["test_row_indices"]}
                self.assertFalse(train & test)

    def test_time_series_split_preserves_time_order_and_allows_initial_training_only_rows(self):
        timestamps = pd.date_range("2026-01-01", periods=18, freq="D")
        order = np.random.RandomState(4).permutation(len(timestamps))
        frame = pd.DataFrame({
            "x": np.arange(len(order)), "when": timestamps[order],
            "target": np.tile(["a", "b"], len(order) // 2),
        })
        result = run_clf(
            frame, evaluation_method="time_series_split", n_splits=3,
            time_gap=1, time_test_size=3,
            roles={"x": "num", "when": "time", "target": "target_clf"},
        )
        self.assertLess(result["evaluated_samples"], len(frame))
        for fold in result["fold_distribution"]:
            train_times = frame.loc[[index - 1 for index in fold["train_row_indices"]], "when"]
            test_times = frame.loc[[index - 1 for index in fold["test_row_indices"]], "when"]
            self.assertLess(train_times.max(), test_times.min())

    def test_leave_one_out_and_leave_p_out_aggregate_row_predictions(self):
        frame = pd.DataFrame({"x": np.r_[np.arange(-6, 0), np.arange(1, 7)],
                              "target": ["a"] * 6 + ["b"] * 6})
        loo = run_clf(frame, evaluation_method="leave_one_out")
        self.assertEqual(loo["models"][0]["metrics"]["evaluated_samples"], len(frame))
        self.assertEqual(len(loo["fold_distribution"]), len(frame))
        lpo = run_clf(frame, evaluation_method="leave_p_out", p_out=2)
        self.assertEqual(lpo["models"][0]["metrics"]["evaluated_samples"], len(frame))
        self.assertEqual(len(lpo["fold_distribution"]), 66)

    def test_predefined_split_uses_fold_role_and_leaves_minus_one_rows_training_only(self):
        frame = pd.DataFrame({
            "x": np.arange(14),
            "fold": [-1, -1] + [index // 2 for index in range(12)],
            "target": ["a", "b"] * 7,
        })
        result = run_clf(
            frame, evaluation_method="predefined_split",
            roles={"x": "num", "fold": "split", "target": "target_clf"},
        )
        self.assertEqual(len(result["fold_distribution"]), 6)
        self.assertEqual(result["models"][0]["metrics"]["evaluated_samples"], 12)

    def test_external_test_dataset_is_evaluated_without_training_on_its_rows(self):
        train = pd.DataFrame({
            "x": np.r_[np.linspace(-3, -1, 20), np.linspace(1, 3, 20)],
            "target": ["a"] * 20 + ["b"] * 20,
        })
        external = pd.DataFrame({
            "x": [-2.5, -1.5, 1.5, 2.5],
            "target": ["a", "a", "b", "b"],
        })
        result = run_benchmark(train, {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["logistic_regression"],
            "evaluation_method": "external_test",
            "random_state": 17,
            "debug_details": True,
        }, external_test_frame=external)
        self.assertEqual(result["training_rows"], 40)
        self.assertEqual(result["external_test_rows"], 4)
        self.assertEqual(result["models"][0]["metrics"]["evaluated_samples"], 4)
        self.assertEqual(result["models"][0]["metrics"]["accuracy"], 1.0)
        self.assertEqual(result["fold_distribution"][0]["train_rows"], 40)
        self.assertEqual(result["fold_distribution"][0]["test_rows"], 4)

    def test_grid_random_and_successive_halving_search_fit_inside_outer_folds(self):
        frame = pd.DataFrame({
            "x": np.r_[np.linspace(-3, -1, 24), np.linspace(1, 3, 24)],
            "z": np.sin(np.arange(48)),
            "target": ["a"] * 24 + ["b"] * 24,
        })
        for method in (
            "grid_search", "random_search", "successive_halving_grid",
            "successive_halving_random",
        ):
            with self.subTest(method=method):
                fit_count = 0
                original_fit = LogisticRegression.fit

                def counted_fit(estimator, *args, **kwargs):
                    nonlocal fit_count
                    fit_count += 1
                    return original_fit(estimator, *args, **kwargs)

                with patch.object(LogisticRegression, "fit", counted_fit):
                    result = run_benchmark(frame, {
                        "task": "classification",
                        "roles": {"x": "num", "z": "num", "target": "target_clf"},
                        "algorithms": ["logistic_regression"],
                        "evaluation_method": "stratified_kfold",
                        "n_splits": 3,
                        "random_state": 13,
                        "optimization": {
                            "method": method,
                            "cv": 2,
                            "n_iter": 2,
                            "scoring": "accuracy",
                            "parameter_spaces": {"logistic_regression": {"C": [0.1, 1.0]}},
                        },
                    })
                model = result["models"][0]
                self.assertEqual(model["status"], "success", model.get("error"))
                self.assertTrue(result["optimization"]["nested_cross_validation"])
                self.assertEqual(len(model["fold_results"]), 3)
                self.assertTrue(all("optimization" in fold for fold in model["fold_results"]))
                self.assertEqual(result["optimization"]["method"], method)
                self.assertEqual(fit_count, 15)

    def test_probability_search_scorer_rejects_incompatible_svc_before_any_fit(self):
        frame = pd.DataFrame({
            "x": np.r_[np.linspace(-2, -1, 12), np.linspace(1, 2, 12)],
            "target": ["a"] * 12 + ["b"] * 12,
        })
        fit_count = 0
        original_fit = SVC.fit

        def counted_fit(estimator, *args, **kwargs):
            nonlocal fit_count
            fit_count += 1
            return original_fit(estimator, *args, **kwargs)

        with patch.object(SVC, "fit", counted_fit):
            result = run_benchmark(frame, {
                "task": "classification",
                "roles": {"x": "num", "target": "target_clf"},
                "algorithms": ["svm"],
                "evaluation_method": "stratified_kfold",
                "n_splits": 3,
                "random_state": 17,
                "optimization": {
                    "method": "grid_search", "cv": 2, "n_iter": 1,
                    "scoring": "neg_log_loss",
                    "parameter_spaces": {"svm": {"C": [1.0]}},
                },
            })

        model = result["models"][0]
        self.assertEqual(model["status"], "error")
        self.assertIn("requires predict_proba", model["error"])
        self.assertEqual(fit_count, 0)

        compatible = run_benchmark(frame, {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["svm"],
            "evaluation_method": "stratified_kfold",
            "n_splits": 3,
            "random_state": 17,
            "optimization": {
                "method": "grid_search", "cv": 2, "n_iter": 1,
                "scoring": "roc_auc",
                "parameter_spaces": {"svm": {"C": [1.0]}},
            },
        })
        self.assertEqual(compatible["models"][0]["status"], "success", compatible["models"][0].get("error"))

    def test_probability_search_scorer_api_rejects_before_any_fit(self):
        from app import app

        csv_text = "x,target\n" + "\n".join(
            [*(f"{value},a" for value in np.linspace(-2, -1, 12)),
             *(f"{value},b" for value in np.linspace(1, 2, 12))]
        )
        fit_count = 0
        original_fit = SVC.fit

        def counted_fit(estimator, *args, **kwargs):
            nonlocal fit_count
            fit_count += 1
            return original_fit(estimator, *args, **kwargs)

        with patch.object(SVC, "fit", counted_fit):
            response = app.test_client().post(
                "/api/benchmark",
                data={
                    "dataset": (io.BytesIO(csv_text.encode("utf-8")), "search.csv"),
                    "config": json.dumps({
                        "task": "classification",
                        "roles": {"x": "num", "target": "target_clf"},
                        "algorithms": ["svm"],
                        "evaluation_method": "stratified_kfold",
                        "n_splits": 3,
                        "random_state": 17,
                        "optimization": {
                            "method": "grid_search", "cv": 2, "n_iter": 1,
                            "scoring": "neg_log_loss",
                            "parameter_spaces": {"svm": {"C": [1.0]}},
                        },
                    }),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200, response.get_json())
        model = response.get_json()["models"][0]
        self.assertEqual(model["status"], "error")
        self.assertIn("requires predict_proba", model["error"])
        self.assertEqual(fit_count, 0)

    def test_group_search_uses_group_aware_inner_folds(self):
        groups = np.repeat(np.arange(12), 4)
        frame = pd.DataFrame({
            "x": np.repeat(np.linspace(-2, 2, 12), 4),
            "group_id": groups,
            "target": np.tile(["a", "b", "a", "b"], 12),
        })
        result = run_benchmark(frame, {
            "task": "classification",
            "roles": {"x": "num", "group_id": "group", "target": "target_clf"},
            "algorithms": ["decision_tree_clf"],
            "evaluation_method": "group_kfold",
            "n_splits": 3,
            "random_state": 9,
            "optimization": {
                "method": "grid_search", "cv": 2, "scoring": "accuracy",
                "parameter_spaces": {"decision_tree_clf": {"max_depth": [1, 2]}},
            },
        })
        self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))
        self.assertEqual(len(result["models"][0]["fold_results"]), 3)

    def test_macro_micro_weighted_and_binary_metric_averaging(self):
        frame = pd.DataFrame({
            "x": np.r_[np.linspace(-3, -1, 30), np.linspace(1, 3, 30)],
            "z": np.cos(np.arange(60)),
            "target": ["negative"] * 30 + ["positive"] * 30,
        })
        for averaging in ("macro", "micro", "weighted"):
            result = run_clf(frame, algorithms=("logistic_regression",), metric_average=averaging)
            model = result["models"][0]
            records = sorted(model["debug_predictions"], key=lambda record: record["row_index"])
            actual = [record["actual"] for record in records]
            predicted = [record["predicted"] for record in records]
            self.assertAlmostEqual(model["metrics"]["precision"], precision_score(actual, predicted, average=averaging, zero_division=0))
            self.assertAlmostEqual(model["metrics"]["recall"], recall_score(actual, predicted, average=averaging, zero_division=0))
            self.assertAlmostEqual(model["metrics"]["f1_score"], f1_score(actual, predicted, average=averaging, zero_division=0))

        result = run_clf(
            frame, algorithms=("logistic_regression",), metric_average="binary",
            positive_class="negative",
        )
        model = result["models"][0]
        records = sorted(model["debug_predictions"], key=lambda record: record["row_index"])
        actual = np.asarray([record["actual"] for record in records])
        scores = [record["probabilities"]["negative"] for record in records]
        self.assertEqual(model["metrics"]["positive_class"], "negative")
        self.assertAlmostEqual(model["metrics"]["auc"], roc_auc_score(actual == "negative", scores))
        self.assertAlmostEqual(model["metrics"]["brier_score"], brier_score_loss(actual == "negative", scores))
        self.assertAlmostEqual(model["metrics"]["precision"], precision_score(actual, [record["predicted"] for record in records], average="binary", pos_label="negative", zero_division=0))

        multiclass = pd.DataFrame({"x": np.arange(30), "target": np.arange(30) % 3})
        with self.assertRaisesRegex(ValueError, "only for two-class"):
            run_clf(multiclass, metric_average="binary")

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
        self.assertEqual(result["status"], "success")
        self.assertIsNone(result["metrics"]["auc"])
        self.assertEqual(result["metrics"]["auc_valid_folds"], 0)
        self.assertIsNotNone(result["details"]["auc_unavailable_reason"])

    def test_undefined_constant_cohen_kappa_is_null_without_fatal_metric_failure(self):
        self.assertIsNone(_safe_cohen_kappa(["No"] * 6, ["No"] * 6))
        self.assertEqual(_safe_cohen_kappa(["No", "Yes"], ["No", "No"]), 0.0)

    def test_multiclass_decision_auc_matches_weighted_one_vs_rest_sklearn(self):
        labels = ["class_b", "class_a", "class_c"]
        actual = np.asarray(["class_b", "class_a", "class_c", "class_b", "class_a", "class_c"])
        scores = np.asarray([
            [0.9, 0.1, 0.2], [0.2, 0.8, 0.1], [0.1, 0.2, 0.9],
            [0.7, 0.3, 0.1], [0.1, 0.9, 0.2], [0.3, 0.1, 0.8],
        ])
        class_auc = [roc_auc_score(actual == label, scores[:, index]) for index, label in enumerate(labels)]
        expected = float(np.average(class_auc, weights=[2, 2, 2]))
        self.assertAlmostEqual(_multiclass_decision_auc(actual, scores, labels), expected)
        represented = actual != "class_c"
        self.assertIsNone(_multiclass_decision_auc(actual[represented], scores[represented], labels))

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

    def test_stratified_row_limit_preserves_rare_class_and_reports_before_after_counts(self):
        frame = pd.DataFrame({"x": np.arange(100), "target": ["rare"] * 8 + ["common"] * 92})
        sampled, report = _sample_benchmark_rows(
            frame, "target", "classification", 20, 17, "stratified_kfold", 5,
        )
        again, again_report = _sample_benchmark_rows(
            frame, "target", "classification", 20, 17, "stratified_kfold", 5,
        )
        self.assertEqual(sampled.index.tolist(), again.index.tolist())
        self.assertEqual(report, again_report)
        self.assertEqual(report["class_distribution_before"]["classes"], [
            {"label": "common", "count": 92}, {"label": "rare", "count": 8},
        ])
        self.assertEqual(sampled.target.value_counts().to_dict(), {"common": 15, "rare": 5})
        self.assertEqual(report["class_distribution_after"]["rows"], 20)

    def test_sampling_distinguishes_genuinely_rare_class_and_maximum_feasible_folds(self):
        frame = pd.DataFrame({"x": range(21), "target": ["rare"] + ["a"] * 10 + ["b"] * 10})
        with self.assertRaisesRegex(ValueError, "Maximum feasible stratified folds.*1.*genuinely rare classes"):
            _sample_benchmark_rows(frame, "target", "classification", 20, 17, "stratified_kfold", 5)

    def test_row_limits_remain_disabled_for_group_and_temporal_evaluation(self):
        frame = pd.DataFrame({"x": range(20), "target": ["a", "b"] * 10, "group": [f"g{i // 2}" for i in range(20)], "time": range(20)})
        for evaluation in ("group_kfold", "time_series_split"):
            with self.subTest(evaluation=evaluation):
                with self.assertRaisesRegex(ValueError, "Row limits are disabled"):
                    run_benchmark(frame, {
                        "task": "classification", "roles": {"x": "num", "target": "target_clf", "group": "group", "time": "time"},
                        "algorithms": ["decision_tree_clf"], "evaluation_method": evaluation,
                        "n_splits": 2, "max_rows": "10",
                    })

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
