import io
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from app import app
from benchmark import run_benchmark
import dataset_store
from core.common.preprocessing import make_preprocessor
from core.discovery import discover
from core.parameter_validation import validate_algorithm_parameters
import tree_visualization


class ForestRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = pd.DataFrame({
            "x": np.tile(np.arange(16, dtype=float), 3),
            "z": np.tile(np.arange(16, dtype=float)[::-1], 3),
            "category": ["a" if index % 3 else "b" for index in range(48)],
            "class_target": ["yes" if index % 4 in (0, 1) else "no" for index in range(48)],
            "multiclass_target": [f"class-{index % 3}" for index in range(48)],
            "reg_target": [float(index * 0.7 + index % 5) for index in range(48)],
        })
        cls.frame.loc[0, "x"] = np.nan
        cls.frame.loc[1, "category"] = None
        cls.client = app.test_client()
        payload = cls.frame.to_csv(index=False).encode()
        response = cls.client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(payload), "forest-runtime.csv")},
            content_type="multipart/form-data",
        )
        if response.status_code != 200:
            raise AssertionError(response.get_json())
        cls.dataset_id = response.get_json()["dataset_id"]
        cls.metadata = {item["id"]: item for item in discover()["algorithms"]}

    @classmethod
    def tearDownClass(cls):
        dataset_store.remove_dataset(cls.dataset_id)
        tree_visualization.clear()

    def _run(self, task, algorithms, parameters, evaluation="holdout", optimization=None, target_column=None):
        target = target_column or ("class_target" if task == "classification" else "reg_target")
        roles = {"x": "num", "z": "num", "category": "cat", target: "target_clf" if task == "classification" else "target_reg"}
        config = {
            "task": task,
            "roles": roles,
            "algorithms": algorithms,
            "algorithm_params": parameters,
            "evaluation_method": evaluation,
            "n_splits": 3,
            "test_size": 0.25,
            "random_state": 17,
            "debug_details": True,
        }
        if optimization:
            config["optimization"] = optimization
        response = self.client.post(
            "/api/benchmark",
            data={"dataset_id": self.dataset_id, "config": json.dumps(config)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json(), config

    def _direct_preprocessor(self):
        return make_preprocessor(["x", "z"], ["category"], False, options={})

    def test_forest_holdout_predictions_probabilities_and_metrics_match_sklearn(self):
        kinds = {
            "random_forest_clf": RandomForestClassifier,
            "extra_trees_clf": ExtraTreesClassifier,
            "random_forest_reg": RandomForestRegressor,
            "extra_trees_reg": ExtraTreesRegressor,
        }
        for task, names, settings in (
            ("classification", ["random_forest_clf", "extra_trees_clf"], {
                "n_estimators": 9, "max_depth": 4, "max_features": "sqrt",
                "bootstrap": True, "criterion": "entropy", "class_weight": "balanced",
                "max_samples": 0.8, "random_state": 17,
            }),
            ("regression", ["random_forest_reg", "extra_trees_reg"], {
                "n_estimators": 9, "max_depth": 4, "max_features": 1.0,
                "bootstrap": True, "criterion": "squared_error", "max_samples": 0.8,
                "random_state": 17,
            }),
        ):
            with self.subTest(task=task):
                parameter_map = {name: dict(settings) for name in names}
                result, _ = self._run(task, names, parameter_map)
                models = {model["algorithm"]: model for model in result["models"]}
                target = "class_target" if task == "classification" else "reg_target"
                X = self.frame[["x", "z", "category"]]
                y = self.frame[target]
                indices = np.arange(len(y))
                train_idx, test_idx = train_test_split(
                    indices, test_size=0.25, random_state=17,
                    stratify=y if task == "classification" else None,
                )
                preprocessor = self._direct_preprocessor()
                X_train = preprocessor.fit_transform(X.iloc[train_idx], y.iloc[train_idx])
                X_test = preprocessor.transform(X.iloc[test_idx])
                for name in names:
                    model = models[name]
                    self.assertEqual(model["status"], "success", model.get("error"))
                    direct_settings = dict(settings, n_jobs=1)
                    direct = kinds[name](**direct_settings).fit(X_train, y.iloc[train_idx])
                    sorted_test = np.sort(test_idx)
                    aligned = {row: value for row, value in zip(test_idx, direct.predict(X_test))}
                    predicted = [aligned[row] for row in sorted_test]
                    if task == "classification":
                        actual = [str(value) for value in y.iloc[sorted_test].tolist()]
                        self.assertEqual(model["details"]["actual"], actual)
                        self.assertEqual(model["details"]["predicted"], [str(value) for value in predicted])
                        self.assertAlmostEqual(model["metrics"]["accuracy"], accuracy_score(actual, predicted))
                        probabilities_by_row = {
                            int(item["row_index"]) - 1: item["probabilities"]
                            for item in model["debug_predictions"]
                        }
                        probability_by_class = {str(label): column for column, label in enumerate(direct.classes_)}
                        direct_probabilities = direct.predict_proba(X_test)
                        for position, row in enumerate(test_idx):
                            for label in direct.classes_:
                                self.assertAlmostEqual(
                                    probabilities_by_row[int(row)][str(label)],
                                    float(direct_probabilities[position, probability_by_class[str(label)]]),
                                )
                    else:
                        expected = np.asarray([aligned[row] for row in sorted_test], dtype=float)
                        np.testing.assert_allclose(model["details"]["predicted"], expected, rtol=0, atol=1e-12)
                        self.assertAlmostEqual(
                            model["metrics"]["mse"],
                            mean_squared_error(y.iloc[sorted_test], expected),
                        )
                    self.assertTrue(model["explainability"]["native_importance"]["available"])
                    with self.client.session_transaction() as session_data:
                        owner = session_data.get("mlbench_model_owner")
                    artifact = tree_visualization.get(result["run_id"], name, 0, 1, owner=owner)
                    self.assertIsNotNone(artifact)
                    self.assertEqual(artifact["tree_count"], settings["n_estimators"])
                    self.assertEqual(json.loads(json.dumps(model))["algorithm"], name)

    def test_random_forest_cross_validation_matches_direct_fold_fits(self):
        settings = {"n_estimators": 7, "max_depth": 3, "random_state": 17}
        result, _ = self._run(
            "classification", ["random_forest_clf"], {"random_forest_clf": settings},
            evaluation="stratified_kfold",
        )
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        X = self.frame[["x", "z", "category"]]
        y = self.frame["class_target"]
        expected = np.empty(len(y), dtype=object)
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=17)
        for train_idx, test_idx in splitter.split(X, y):
            preprocessor = self._direct_preprocessor()
            X_train = preprocessor.fit_transform(X.iloc[train_idx], y.iloc[train_idx])
            X_test = preprocessor.transform(X.iloc[test_idx])
            expected[test_idx] = RandomForestClassifier(**dict(settings, n_jobs=1)).fit(
                X_train, y.iloc[train_idx]
            ).predict(X_test)
        self.assertEqual(model["details"]["predicted"], [str(value) for value in expected])
        self.assertEqual(len(model["fold_results"]), 3)

    def test_random_forests_handle_multiclass_probabilities_with_aligned_classes(self):
        names = ["random_forest_clf", "extra_trees_clf"]
        settings = {
            "n_estimators": 7, "max_depth": 4, "criterion": "log_loss",
            "class_weight": "balanced_subsample", "random_state": 29,
        }
        result, _ = self._run(
            "classification", names, {name: dict(settings) for name in names},
            target_column="multiclass_target",
        )
        X = self.frame[["x", "z", "category"]]
        y = self.frame["multiclass_target"]
        _, test_idx = train_test_split(
            np.arange(len(y)), test_size=0.25, random_state=17, stratify=y,
        )
        preprocessor = self._direct_preprocessor()
        train_idx, _ = train_test_split(
            np.arange(len(y)), test_size=0.25, random_state=17, stratify=y,
        )
        X_train = preprocessor.fit_transform(X.iloc[train_idx], y.iloc[train_idx])
        X_test = preprocessor.transform(X.iloc[test_idx])
        for name in names:
            model = next(item for item in result["models"] if item["algorithm"] == name)
            self.assertEqual(model["status"], "success", model.get("error"))
            estimator_type = RandomForestClassifier if name == "random_forest_clf" else ExtraTreesClassifier
            direct = estimator_type(**dict(settings, n_jobs=1)).fit(X_train, y.iloc[train_idx])
            probabilities = {
                int(item["row_index"]) - 1: item["probabilities"]
                for item in model["debug_predictions"]
            }
            matrix = direct.predict_proba(X_test)
            for position, row in enumerate(test_idx):
                for column, label in enumerate(direct.classes_):
                    self.assertAlmostEqual(probabilities[int(row)][str(label)], float(matrix[position, column]))
            self.assertEqual(len(model["details"]["confusion_matrix"]), 3)

    def test_random_forest_grid_and_random_search_match_direct_sklearn(self):
        X = self.frame[["x", "z", "category"]]
        y = self.frame["class_target"]
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=0.25, random_state=17, stratify=y,
        )
        base = {"n_estimators": 5, "max_depth": 3, "random_state": 17}
        space = {"max_depth": [2, 3], "n_estimators": [4, 6]}
        for method, search_type in (("grid_search", GridSearchCV), ("random_search", RandomizedSearchCV)):
            with self.subTest(method=method):
                optimization = {
                    "method": method, "cv": 3, "n_iter": 3, "scoring": "accuracy",
                    "parameter_spaces": {"random_forest_clf": space},
                }
                result, _ = self._run(
                    "classification", ["random_forest_clf"], {"random_forest_clf": base},
                    optimization=optimization,
                )
                model = result["models"][0]
                self.assertEqual(model["status"], "success", model.get("error"))
                pipeline = Pipeline([
                    ("preprocessor", self._direct_preprocessor()),
                    ("model", RandomForestClassifier(**dict(base, n_jobs=1))),
                ])
                direct_options = {
                    "estimator": pipeline, "cv": 3, "scoring": "accuracy",
                    "n_jobs": 1, "refit": True, "error_score": "raise",
                }
                if method == "grid_search":
                    direct_search = search_type(
                        **direct_options,
                        param_grid={f"model__{name}": values for name, values in space.items()},
                    )
                else:
                    direct_search = search_type(
                        **direct_options,
                        param_distributions={f"model__{name}": values for name, values in space.items()},
                        n_iter=3, random_state=17,
                    )
                direct_search.fit(X.iloc[train_idx], y.iloc[train_idx])
                direct_predictions = direct_search.predict(X.iloc[test_idx])
                sorted_test = np.sort(test_idx)
                by_row = {row: prediction for row, prediction in zip(test_idx, direct_predictions)}
                self.assertEqual(
                    model["details"]["predicted"],
                    [str(by_row[row]) for row in sorted_test],
                )
                reported = model["fold_results"][0]["optimization"]["best_parameters"]
                expected = {
                    key.removeprefix("model__"): value
                    for key, value in direct_search.best_params_.items()
                }
                self.assertEqual(reported, expected)

    def test_random_forest_factories_preserve_selected_seed_and_default(self):
        from algorithms.supervised.classification.random_forest_clf import create_model as create_classifier
        from algorithms.supervised.regression.random_forest_reg import create_model as create_regressor

        for factory in (create_classifier, create_regressor):
            with self.subTest(factory=factory.__module__):
                selected, _ = factory(random_state=23)
                default, _ = factory()
                self.assertEqual(selected.random_state, 23)
                self.assertEqual(default.random_state, 42)
                self.assertEqual(default.n_estimators, 100)
                self.assertIsNone(default.max_samples)

    def test_random_forest_regressor_count_fraction_semantics_and_defaults(self):
        metadata = self.metadata["random_forest_reg"]
        defaults = validate_algorithm_parameters(metadata, {})
        self.assertEqual(defaults["n_estimators"], 100)
        self.assertIsNone(defaults["max_samples"])
        self.assertIs(type(defaults["max_features"]), float)
        self.assertEqual(defaults["max_features"], 1.0)
        none_features = validate_algorithm_parameters(metadata, {
            "max_features": {"__mlbench_numeric_mode__": "none", "value": None},
        }, {"training_samples": 72, "features": 7})
        self.assertIsNone(none_features["max_features"])
        self.assertEqual(defaults["min_samples_split"], 2)
        self.assertIs(type(defaults["min_samples_split"]), int)
        self.assertEqual(defaults["min_samples_leaf"], 1)
        self.assertIs(type(defaults["min_weight_fraction_leaf"]), float)

        marker = "__mlbench_numeric_mode__"
        count = validate_algorithm_parameters(metadata, {
            "max_samples": {marker: "count", "value": 1},
            "max_features": {marker: "fraction", "value": 1},
        }, {"training_samples": 72, "features": 7})
        fraction = validate_algorithm_parameters(metadata, {
            "max_samples": {marker: "fraction", "value": 1},
        }, {"training_samples": 72, "features": 7})
        self.assertIs(type(count["max_samples"]), int)
        self.assertEqual(count["max_samples"], 1)
        self.assertIs(type(count["max_features"]), float)
        self.assertEqual(count["max_features"], 1.0)
        self.assertIs(type(fraction["max_samples"]), float)
        self.assertEqual(fraction["max_samples"], 1.0)
        from benchmark import _normalize_estimator_search_grid
        normalized = _normalize_estimator_search_grid("random_forest_reg", {
            "max_samples": [
                {"__mlbench_numeric_mode__": "count", "value": 1},
                {"__mlbench_numeric_mode__": "fraction", "value": 1},
            ],
        }, metadata)
        self.assertEqual(type(normalized["max_samples"][0]), int)
        self.assertEqual(type(normalized["max_samples"][1]), float)

    def test_count_fraction_types_reach_forest_and_bagging_estimators(self):
        marker = "__mlbench_numeric_mode__"
        for algorithm_id, task, estimator_type in (
            ("random_forest_reg", "regression", RandomForestRegressor),
            ("random_forest_clf", "classification", RandomForestClassifier),
            ("extra_trees_reg", "regression", ExtraTreesRegressor),
            ("extra_trees_clf", "classification", ExtraTreesClassifier),
        ):
            metadata = self.metadata[algorithm_id]
            supplied = {"bootstrap": True, "max_samples": {marker: "count", "value": 3},
                        "max_features": {marker: "count", "value": 1}}
            effective = validate_algorithm_parameters(metadata, supplied, {"training_samples": 48, "features": 7})
            estimator = estimator_type(**effective)
            self.assertIs(type(estimator.max_samples), int)
            self.assertEqual(estimator.max_samples, 3)
            self.assertIs(type(estimator.max_features), int)
            self.assertEqual(estimator.max_features, 1)
        for algorithm_id, task, estimator_type in (
            ("bagging_reg", "regression", BaggingRegressor),
            ("bagging_clf", "classification", BaggingClassifier),
        ):
            metadata = self.metadata[algorithm_id]
            effective = validate_algorithm_parameters(metadata, {
                "max_samples": {marker: "fraction", "value": 1},
                "max_features": {marker: "fraction", "value": 1},
            }, {"training_samples": 48, "features": 7})
            estimator = estimator_type(**effective)
            self.assertIs(type(estimator.max_samples), float)
            self.assertIs(type(estimator.max_features), float)

    def test_reported_one_row_random_forest_configuration_reproduces_stump(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(100, 7))
        y = 4 * X[:, 0] - 2 * X[:, 1] + 0.15 * rng.normal(size=100)
        stump_forest = RandomForestRegressor(
            n_estimators=200, max_samples=1, max_features=1, bootstrap=True,
            max_depth=None, min_samples_split=2, min_samples_leaf=1,
            min_weight_fraction_leaf=0.0, random_state=42, n_jobs=1,
        ).fit(X, y)
        self.assertEqual(stump_forest.estimators_[0].tree_.node_count, 1)
        np.testing.assert_array_equal(stump_forest.feature_importances_, np.zeros(7))

        default_forest = RandomForestRegressor(random_state=42, n_jobs=1).fit(X, y)
        self.assertTrue(any(tree.tree_.node_count > 1 for tree in default_forest.estimators_))
        self.assertGreater(float(default_forest.feature_importances_.sum()), 0)

    def test_tagged_forest_parameters_reach_api_and_retained_visualization(self):
        marker = "__mlbench_numeric_mode__"
        result, _ = self._run("regression", ["random_forest_reg"], {
            "random_forest_reg": {
                "n_estimators": 20,
                "max_samples": {marker: "fraction", "value": 1},
                "max_features": {marker: "fraction", "value": 1},
            },
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        with self.client.session_transaction() as session_data:
            owner = session_data.get("mlbench_model_owner")
        artifact = tree_visualization.get(result["run_id"], "random_forest_reg", 0, 1, owner=owner)
        self.assertIsNotNone(artifact)
        self.assertEqual(artifact["tree_count"], 20)
        self.assertGreater(artifact["trees"][0]["nodes"][-1]["id"], 0)
        self.assertGreater(artifact["trees"][1]["nodes"][-1]["id"], 0)
        single_row, _ = self._run("regression", ["random_forest_reg"], {
            "random_forest_reg": {
                "n_estimators": 20,
                "max_samples": {marker: "count", "value": 1},
                "max_features": {marker: "count", "value": 1},
            },
        })
        single_artifact = tree_visualization.get(single_row["run_id"], "random_forest_reg", 0, 1, owner=owner)
        self.assertIsNotNone(single_artifact)
        self.assertEqual(single_artifact["tree_count"], 20)
        self.assertTrue(all(len(tree["nodes"]) == 1 for tree in single_artifact["trees"]))

    def test_random_forest_regressor_search_passes_leaf_weight_candidates(self):
        frame = pd.DataFrame({
            "x": np.arange(24, dtype=float),
            "z": np.arange(24, dtype=float) % 5,
            "target": np.arange(24, dtype=float) * 1.5 + 2,
        })
        result = run_benchmark(frame, {
            "task": "regression",
            "roles": {"x": "num", "z": "num", "target": "target_reg"},
            "algorithms": ["random_forest_reg"],
            "algorithm_params": {"random_forest_reg": {"n_estimators": 2}},
            "evaluation_method": "holdout",
            "test_size": 0.25,
            "random_state": 42,
            "optimization": {
                "method": "grid_search",
                "cv": 2,
                "parameter_spaces": {
                    "random_forest_reg": {"min_weight_fraction_leaf": [0.0, 0.25]},
                },
            },
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertIn(model["fold_results"][0]["optimization"]["best_parameters"]["min_weight_fraction_leaf"], {0.0, 0.25})


if __name__ == "__main__":
    unittest.main()
