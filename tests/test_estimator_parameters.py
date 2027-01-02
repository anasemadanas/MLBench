import unittest

from core.discovery import discover, load_algorithm
from core.execution.supervised_factory import create_builtin_model
from core.parameter_catalog import PARAMETER_CATALOG
from core.parameter_validation import validate_algorithm_parameters
from core.parameter_validation import validate_parameter_grid


def _changed_value(schema, current):
    if schema["type"] == "choice_list":
        selected = list(current)
        alternatives = [option for option in schema["options"] if option not in selected]
        return [selected[0], alternatives[0]]
    if schema["type"] == "json":
        if "weight" in schema.get("label", "").lower():
            return [0.25, 0.5, 0.75]
        if "shrinkage" in schema.get("label", "").lower():
            return 0.25
        return {"V": [1.0, 2.0]} if "metric" in schema.get("label", "").lower() else [0.25, 0.75]
    if schema["type"] == "count_fraction":
        marker = "__mlbench_numeric_mode__"
        return ({marker: "fraction", "value": 0.5}
                if schema.get("default_mode") == "count"
                else {marker: "count", "value": 2})
    if schema["type"] == "integer_or_auto":
        return 2 if current == "auto" else "auto"
    if current is None and schema.get("nullable"):
        minimum = schema.get("minimum", 0)
        return minimum if schema["type"] == "integer" else minimum + 0.01
    if schema["type"] == "checkbox":
        return not current
    if "options" in schema:
        return next(value for value in schema["options"] if value != current)
    if schema["type"] == "integer":
        if current == -1:
            return 100
        minimum = schema.get("minimum", 0)
        return current - 1 if current > minimum else current + 1
    minimum = schema.get("minimum", 0)
    maximum = schema.get("maximum")
    candidate = max(minimum + (0.01 if schema.get("exclusive_minimum") else 0), current + 0.01)
    if isinstance(maximum, (int, float)) and candidate > maximum:
        candidate = (minimum + maximum) / 2
    if candidate == current:
        candidate = current / 2 if current > minimum else current + 0.01
    return candidate


class EstimatorParameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.algorithms = {item["id"]: item for item in discover(refresh=True)["algorithms"]}

    def _estimator(self, metadata, parameters):
        paradigm = metadata["learning_paradigm"]
        if paradigm == "supervised":
            if metadata["id"] in {"stacking_clf", "stacking_reg"}:
                _, module = load_algorithm(metadata["id"])
                return module.create_model_with_context(
                    parameters, ["feature_a", "feature_b"], [], {},
                )[0]
            if not metadata.get("built_in", True):
                _, module = load_algorithm(metadata["id"])
                return module.create_estimator(parameters)
            return create_builtin_model(metadata["id"], metadata["task_type"], parameters)[0]
        _, module = load_algorithm(metadata["id"])
        return module.create_estimator(parameters)

    def test_supplemental_parameters_reach_their_estimators(self):
        mapped = {
            ("self_training", "base_n_estimators"): "estimator__n_estimators",
            ("self_training", "base_max_features"): "estimator__max_features",
            ("polynomial_reg", "fit_intercept"): "regression__fit_intercept",
            ("polynomial_reg", "positive"): "regression__positive",
        }
        count = 0
        for algorithm_id in PARAMETER_CATALOG:
            metadata = self.algorithms[algorithm_id]
            extra = set(metadata["parameters"]) - set(metadata["default_parameters"])
            for name in sorted(extra):
                schema = metadata["parameter_schema"][name]
                supplied = {}
                for controller, allowed in schema.get("requires", {}).items():
                    supplied[controller] = allowed[0]
                for controller, allowed in schema.get("requires_any", {}).items():
                    fallback = metadata["parameters"].get(controller, [])
                    supplied[controller] = [allowed[0], next(item for item in fallback if item != allowed[0])]
                if algorithm_id in {"gradient_boosting_clf", "gradient_boosting_reg"} and name == "tol":
                    supplied["n_iter_no_change"] = 10
                supplied[name] = _changed_value(schema, metadata["parameters"][name])
                effective = validate_algorithm_parameters(metadata, supplied)
                estimator = self._estimator(metadata, effective)
                actual_name = mapped.get((algorithm_id, name), name)
                expected = supplied[name]
                if isinstance(expected, dict) and "__mlbench_numeric_mode__" in expected:
                    expected = expected["value"]
                if name == "base_estimators":
                    self.assertEqual([component_name for component_name, _ in estimator.estimators], expected)
                    count += 1
                    continue
                if name == "final_estimator":
                    expected_class = {
                        "logistic_regression": "LogisticRegression",
                        "decision_tree_clf": "DecisionTreeClassifier",
                        "naive_bayes": "GaussianNB",
                        "ridge_regression": "Ridge",
                        "linear_regression": "LinearRegression",
                        "decision_tree_reg": "DecisionTreeRegressor",
                    }[expected]
                    self.assertEqual(type(estimator.final_estimator).__name__, expected_class)
                    count += 1
                    continue
                if name in {"n_estimators", "n_neighbors"} and metadata["id"] in {
                    "voting_clf", "voting_reg", "stacking_clf", "stacking_reg",
                }:
                    suffix = f"__{name}"
                    actual_values = [value for _, component in estimator.estimators
                                     for key, value in component.get_params(deep=True).items()
                                     if key.endswith(suffix)]
                    if actual_values:
                        self.assertTrue(all(value == expected for value in actual_values),
                                        f"{algorithm_id}.{name}: expected {expected}, got {actual_values}")
                    count += 1
                    continue
                actual = estimator.get_params(deep=True)[actual_name]
                if algorithm_id == "isolation_forest" and name == "max_samples":
                    expected = int(expected)
                elif algorithm_id == "isolation_forest" and name == "contamination":
                    expected = float(expected)
                elif algorithm_id == "local_outlier_factor" and name == "contamination" and expected != "auto":
                    expected = float(expected)
                elif name == "covariance_estimator":
                    expected = {"none": None, "ledoit_wolf": "LedoitWolf", "oas": "OAS", "empirical": "EmpiricalCovariance"}[expected]
                    actual = actual if expected is None else type(actual).__name__
                    self.assertEqual(actual, expected, f"{algorithm_id}.{name} did not reach its estimator")
                    count += 1
                    continue
                elif algorithm_id == "pca" and name == "iterated_power" and expected != "auto":
                    expected = int(expected)
                elif algorithm_id == "kernel_pca" and name == "iterated_power" and expected != "auto":
                    expected = int(expected)
                elif algorithm_id == "kernel_pca" and name == "gamma" and expected != "auto":
                    expected = float(expected)
                elif algorithm_id == "optics" and name == "max_eps" and expected != "auto":
                    expected = float(expected)
                elif algorithm_id == "mean_shift" and name == "bandwidth" and expected != "auto":
                    expected = float(expected)
                elif algorithm_id == "tsne" and name == "learning_rate" and expected != "auto":
                    expected = float(expected)
                elif algorithm_id == "minibatch_kmeans" and name == "n_init" and expected != "auto":
                    expected = int(expected)
                elif algorithm_id == "kmeans" and name == "n_init" and expected != "auto":
                    expected = int(expected)
                elif algorithm_id == "spectral_clustering" and name == "eigen_tol" and expected != "auto":
                    expected = float(expected)
                elif algorithm_id in {"hist_gradient_boosting_clf", "hist_gradient_boosting_reg"} and name == "early_stopping":
                    expected = expected == "True"
                elif algorithm_id in {"linear_svc", "linear_svr"} and name == "dual" and expected in {"True", "False"}:
                    expected = expected == "True"
                elif algorithm_id == "fast_ica" and name == "whiten" and expected == "False":
                    expected = False
                if algorithm_id in {"knn", "knn_reg"} and name == "metric_params":
                    self.assertEqual(set(actual), set(expected))
                    for metric_name, metric_value in expected.items():
                        import numpy as np
                        np.testing.assert_array_equal(actual[metric_name], metric_value)
                    count += 1
                    continue
                self.assertEqual(actual, expected, f"{algorithm_id}.{name} did not reach its estimator")
                count += 1
        self.assertGreater(count, 200)

    def test_existing_metadata_defaults_are_unchanged(self):
        for metadata in self.algorithms.values():
            self.assertIsInstance(metadata["default_parameters"], dict)
            self.assertTrue(set(metadata["default_parameters"]).issubset(metadata["parameters"]))
        self.assertEqual(self.algorithms["kmeans"]["default_parameters"]["n_clusters"], 8)
        self.assertEqual(self.algorithms["logistic_regression"]["default_parameters"]["solver"], "auto")

    def test_kmeans_n_init_accepts_native_auto_and_positive_integer_values(self):
        metadata = self.algorithms["kmeans"]
        self.assertEqual(metadata["parameter_schema"]["n_init"]["type"], "integer_or_auto")
        for value, expected in (("auto", "auto"), (2, 2), (37, 37), ("2", 2)):
            with self.subTest(value=value):
                parameters = validate_algorithm_parameters(metadata, {"n_init": value})
                self.assertEqual(parameters["n_init"], expected)
                estimator = self._estimator(metadata, parameters)
                self.assertEqual(estimator.n_init, expected)
        for value in (0, -1, 2.0, True, "invalid"):
            with self.subTest(invalid=value):
                with self.assertRaisesRegex(ValueError, "n_init"):
                    validate_algorithm_parameters(metadata, {"n_init": value})

    def test_names_distinguish_smoothing_id3_and_cart(self):
        categorical_nb = self.algorithms["categorical_naive_bayes"]
        categorical_id3 = self.algorithms["categorical_id3"]
        sklearn_tree = self.algorithms["decision_tree_clf"]
        legacy_alias = self.algorithms["decision_tree_id3"]
        self.assertNotIn("Laplace", categorical_nb["name"])
        self.assertIn("smoothing", categorical_nb["description"])
        self.assertIn("ID3", categorical_id3["name"])
        self.assertIn("CART", sklearn_tree["name"])
        self.assertIn("not ID3", legacy_alias["description"])
        self.assertEqual(legacy_alias["compatibility_alias_of"], "decision_tree_clf")

    def test_discovery_exposes_complete_implementation_provenance(self):
        self.assertEqual(len(self.algorithms), 139)
        for algorithm_id, metadata in self.algorithms.items():
            with self.subTest(algorithm=algorithm_id):
                provenance = metadata["implementation_metadata"]
                self.assertTrue({"library", "module", "class", "implementation", "implementation_id", "installed_versions"}.issubset(provenance))
                self.assertIsInstance(provenance["installed_versions"], dict)
                self.assertTrue(provenance["implementation_id"])
                self.assertTrue(provenance["library"])
                self.assertTrue(provenance["module"])
                self.assertTrue(provenance["class"])
                self.assertIn(provenance["implementation"], {"native", "custom", "adapter"})
        self.assertEqual(self.algorithms["svm"]["implementation_metadata"]["class"], "SVC")
        self.assertEqual(self.algorithms["categorical_id3"]["implementation_metadata"]["implementation"], "custom")

    def test_all_registered_factory_defaults_construct(self):
        for metadata in self.algorithms.values():
            algorithm_id = metadata["id"]
            if metadata.get("availability") == "unavailable":
                continue
            paradigm = metadata["learning_paradigm"]
            if paradigm not in {"supervised", "unsupervised", "semi_supervised"}:
                continue
            if algorithm_id in {"stacking_clf", "stacking_reg"}:
                with self.subTest(algorithm=algorithm_id):
                    _, module = load_algorithm(algorithm_id)
                    params = validate_algorithm_parameters(metadata, {})
                    estimator, _ = module.create_model_with_context(params, ["x1", "x2"], [], {})
                    self.assertTrue(callable(getattr(estimator, "fit", None)))
                continue
            with self.subTest(algorithm=algorithm_id):
                estimator = self._estimator(metadata, validate_algorithm_parameters(metadata, {}))
                self.assertTrue(callable(getattr(estimator, "fit", None)))

    def test_sentinel_defaults_preserve_native_estimator_defaults(self):
        for algorithm_id, expected in [
            ("mean_shift", {"bandwidth": None}),
            ("kernel_pca", {"gamma": None, "iterated_power": "auto"}),
            ("optics", {"max_eps": float("inf")}),
            ("bagging_clf", {"max_samples": None}),
            ("bagging_reg", {"max_samples": None}),
            ("extra_trees_clf", {"max_samples": None}),
        ]:
            metadata = self.algorithms[algorithm_id]
            estimator = self._estimator(metadata, validate_algorithm_parameters(metadata, {}))
            actual = estimator.get_params(deep=True)
            for name, value in expected.items():
                with self.subTest(algorithm=algorithm_id, parameter=name):
                    self.assertEqual(actual[name], value)

    def test_random_forest_regressor_leaf_weight_default_and_bounds_reach_estimator(self):
        metadata = self.algorithms["random_forest_reg"]
        parameter = "min_weight_fraction_leaf"
        schema = metadata["parameter_schema"][parameter]
        self.assertEqual(metadata["parameters"][parameter], 0.0)
        self.assertEqual((schema["minimum"], schema["maximum"]), (0.0, 0.5))

        for value in (0.0, 0.5):
            with self.subTest(value=value):
                effective = validate_algorithm_parameters(metadata, {parameter: value})
                estimator = create_builtin_model("random_forest_reg", "regression", effective)[0]
                self.assertEqual(estimator.get_params()[parameter], value)

        with self.assertRaisesRegex(ValueError, "at most 0.5"):
            validate_algorithm_parameters(metadata, {parameter: 0.500001})

        self.assertIsNone(metadata["parameters"]["max_samples"])
        default_estimator = create_builtin_model("random_forest_reg", "regression")[0]
        self.assertEqual(default_estimator.n_estimators, 100)
        self.assertIsNone(default_estimator.max_samples)
        self.assertEqual(default_estimator.min_weight_fraction_leaf, 0.0)

    def test_incompatible_configurations_are_rejected_before_fit(self):
        cases = [
            ("logistic_regression", {"solver": "lbfgs", "penalty": "elasticnet"}),
            ("random_forest_clf", {"bootstrap": False, "oob_score": True}),
            ("svm", {"kernel": "linear", "coef0": 1.0}),
            ("agglomerative", {"linkage": "ward", "metric": "manhattan"}),
            ("linear_svc", {"penalty": "l1", "loss": "hinge"}),
            ("knn", {"algorithm": "kd_tree", "metric": "cosine"}),
            ("nmf", {"solver": "cd", "beta_loss": "kullback-leibler"}),
        ]
        for algorithm_id, parameters in cases:
            with self.subTest(algorithm=algorithm_id):
                with self.assertRaises(ValueError):
                    validate_algorithm_parameters(self.algorithms[algorithm_id], parameters)

    def test_resource_ranges_reject_excessive_settings(self):
        for algorithm_id, parameters in [
            ("random_forest_clf", {"n_estimators": 1001}),
            ("svm", {"cache_size": 513}),
            ("mlp_clf", {"max_iter": 5001}),
            ("stacking_clf", {"cv": 11}),
        ]:
            with self.subTest(algorithm=algorithm_id):
                with self.assertRaises(ValueError):
                    validate_algorithm_parameters(self.algorithms[algorithm_id], parameters)

    def test_schemas_include_labels_help_and_numeric_bounds(self):
        for metadata in self.algorithms.values():
            for name, schema in metadata["parameter_schema"].items():
                with self.subTest(algorithm=metadata["id"], parameter=name):
                    self.assertTrue(schema.get("label"))
                    self.assertTrue(schema.get("help"))
                    if schema["type"] in {"integer", "number"} and name != "binarize" and not schema.get("nullable"):
                        self.assertTrue("minimum" in schema or "maximum" in schema)
        worker_help = self.algorithms["bagging_clf"]["parameter_schema"]["n_jobs"]["help"].lower()
        self.assertIn("clamps the effective worker count", worker_help)

    def test_supervised_modes_match_installed_native_api(self):
        self.assertEqual(self.algorithms["linear_svc"]["parameter_schema"]["loss"]["options"], ["hinge", "squared_hinge"])
        self.assertEqual(self.algorithms["logistic_regression"]["parameter_schema"]["solver"]["options"], ["auto", "lbfgs", "liblinear", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "sag", "saga"])
        self.assertEqual(self.algorithms["sgd_clf"]["parameter_schema"]["loss"]["options"], ["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"])
        self.assertEqual(self.algorithms["gradient_boosting_clf"]["parameter_schema"]["loss"]["options"], ["log_loss", "exponential"])
        self.assertIn("deprecated", self.algorithms["logistic_regression"]["parameter_schema"]["solver"]["help"])
        self.assertNotIn("criterion", self.algorithms["gradient_boosting_clf"]["parameter_schema"])
        self.assertIn("log_loss", self.algorithms["decision_tree_clf"]["parameter_schema"]["criterion"]["options"])
        self.assertEqual(self.algorithms["hist_gradient_boosting_reg"]["parameter_schema"]["loss"]["options"], ["squared_error", "absolute_error", "gamma", "poisson", "quantile"])
        self.assertEqual(self.algorithms["mlp_reg"]["parameter_schema"]["loss"]["options"], ["squared_error", "poisson"])
        self.assertIn("learning_rate", self.algorithms["mlp_clf"]["parameter_schema"])
        self.assertIn("power_t", self.algorithms["mlp_reg"]["parameter_schema"])
        self.assertEqual(self.algorithms["ridge_regression"]["parameter_schema"]["solver"]["options"], ["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"])
        self.assertIsNone(self.algorithms["ridge_regression"]["parameters"]["max_iter"])
        self.assertIn("ridge_classifier", self.algorithms)
        self.assertIn("ridge_classifier_cv", self.algorithms)
        self.assertEqual(self.algorithms["ridge_classifier"]["parameter_schema"]["solver"]["options"], ["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"])
        self.assertEqual(self.algorithms["ridge_classifier_cv"]["parameter_schema"]["class_weight"]["options"], ["none", "balanced"])
        isotonic = self.algorithms["isotonic_reg"]["parameter_schema"]["increasing"]
        self.assertEqual(isotonic["options"], [True, False, "auto"])
        self.assertEqual(validate_algorithm_parameters(self.algorithms["isotonic_reg"], {"increasing": "auto"})["increasing"], "auto")
        for algorithm_id in ("random_forest_clf", "random_forest_reg", "extra_trees_clf", "extra_trees_reg"):
            self.assertNotIn("warm_start", self.algorithms[algorithm_id]["parameter_schema"])

    def test_incompatible_solver_and_loss_modes_are_rejected(self):
        cases = [
            ("linear_svc", {"penalty": "l1", "dual": "True"}),
            ("linear_svc", {"loss": "hinge", "dual": "False"}),
            ("linear_svr", {"loss": "epsilon_insensitive", "dual": "False"}),
            ("ridge_regression", {"solver": "lbfgs", "positive": False}),
            ("ridge_regression", {"solver": "svd", "max_iter": 40}),
            ("lda", {"solver": "svd", "shrinkage": "auto"}),
            ("mlp_clf", {"solver": "adam", "learning_rate": "adaptive"}),
            ("mlp_reg", {"solver": "sgd", "beta_1": 0.8}),
            ("linear_svc", {"multi_class": "crammer_singer", "penalty": "l1"}),
            ("hist_gradient_boosting_reg", {"loss": "squared_error", "quantile": 0.6}),
            ("knn", {"algorithm": "kd_tree", "metric": "cosine"}),
            ("knn_reg", {"metric": "mahalanobis", "metric_params": {"V": [1.0, 1.0]}}),
        ]
        for algorithm_id, parameters in cases:
            with self.subTest(algorithm=algorithm_id, parameters=parameters):
                with self.assertRaises(ValueError):
                    validate_algorithm_parameters(self.algorithms[algorithm_id], parameters, {"training_samples": 30, "features": 2, "classes_minus_one": 1})

        qda = validate_algorithm_parameters(self.algorithms["qda"], {"solver": "eigen", "shrinkage": "auto", "reg_param": 0.2})
        self.assertEqual(qda["solver"], "eigen")
        self.assertEqual(qda["reg_param"], 0.2)

    def test_search_parameter_combinations_are_validated_before_fitting(self):
        logistic = self.algorithms["logistic_regression"]
        with self.assertRaisesRegex(ValueError, "L1 penalty"):
            validate_parameter_grid(logistic, {"solver": ["lbfgs"], "penalty": ["l1"]})
        self.assertEqual(validate_parameter_grid(logistic, {"solver": ["saga"], "penalty": ["elasticnet"], "l1_ratio": [0.25]}), 1)
        with self.assertRaisesRegex(ValueError, "100 candidates"):
            validate_parameter_grid(logistic, {"solver": ["saga"] * 11, "penalty": ["l1"] * 10})

    def test_native_bayesian_ridge_and_optimization_controls_fit(self):
        import numpy as np

        metadata = self.algorithms["bayesian_ridge"]
        configured = validate_algorithm_parameters(metadata, {
            "alpha_1": 2e-6, "lambda_2": 3e-6, "max_iter": 30,
            "compute_score": True, "fit_intercept": False,
        })
        estimator = self._estimator(metadata, configured)
        self.assertEqual(estimator.alpha_1, 2e-6)
        self.assertEqual(estimator.lambda_2, 3e-6)
        self.assertEqual(estimator.max_iter, 30)
        X = np.asarray([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 2.0], [4.0, 1.0], [5.0, 2.0]])
        y = X[:, 0] * 1.5 - X[:, 1] * 0.4
        estimator.fit(X, y)
        self.assertEqual(len(estimator.predict(X)), len(y))

    def test_each_logistic_solver_and_native_penalty_translation_fits(self):
        import numpy as np

        rng = np.random.RandomState(42)
        X = rng.normal(size=(72, 4))
        y = (X[:, 0] - 0.7 * X[:, 1] + 0.15 * rng.normal(size=len(X)) > 0).astype(int)
        metadata = self.algorithms["logistic_regression"]
        for solver in metadata["parameter_schema"]["solver"]["options"]:
            with self.subTest(solver=solver):
                parameters = validate_algorithm_parameters(metadata, {"solver": solver, "max_iter": 1000})
                estimator = self._estimator(metadata, parameters)
                estimator.fit(X, y)
                self.assertEqual(len(estimator.predict(X)), len(y))
        for solver, penalty, extra in (
            ("liblinear", "l1", {}),
            ("saga", "elasticnet", {"l1_ratio": 0.35}),
            ("newton-cd", "elasticnet", {"l1_ratio": 0.35}),
            ("newton-cd-gram", "l1", {}),
            ("auto", "none", {}),
        ):
            with self.subTest(solver=solver, penalty=penalty):
                parameters = validate_algorithm_parameters(metadata, {"solver": solver, "penalty": penalty, "max_iter": 1000, **extra})
                estimator = self._estimator(metadata, parameters)
                estimator.fit(X, y)
                self.assertEqual(len(estimator.predict(X)), len(y))

    def test_sklearn_110_linear_svc_and_histogram_modes_fit(self):
        import numpy as np

        X = np.asarray([[-2.0, -1.0], [-1.0, -2.0], [-1.5, -1.0], [1.0, 2.0], [2.0, 1.0], [1.5, 1.0],
                        [-2.1, -1.1], [-1.1, -2.1], [-1.6, -1.1], [1.1, 2.1], [2.1, 1.1], [1.6, 1.1]])
        y = np.asarray([0, 0, 0, 1, 1, 1] * 2)
        linear = self.algorithms["linear_svc"]
        self.assertEqual(linear["parameter_schema"]["multi_class"]["options"], ["ovr", "crammer_singer"])
        parameters = validate_algorithm_parameters(linear, {"multi_class": "crammer_singer", "max_iter": 100})
        estimator = self._estimator(linear, parameters)
        estimator.fit(X, y)
        self.assertEqual(estimator.multi_class, "crammer_singer")

        hgb = self.algorithms["hist_gradient_boosting_clf"]
        self.assertEqual(hgb["parameter_schema"]["scoring"]["options"][0], "loss")
        parameters = validate_algorithm_parameters(hgb, {
            "early_stopping": "True", "scoring": "accuracy", "max_iter": 5,
            "min_samples_leaf": 2,
        })
        estimator = self._estimator(hgb, parameters)
        estimator.fit(X, y)
        self.assertEqual(estimator.scoring, "accuracy")

    def test_new_parameter_options_fit_representative_estimators(self):
        import numpy as np

        X = np.asarray([[-2.0, -1.0], [-1.0, -2.0], [-1.5, -1.0], [1.0, 2.0], [2.0, 1.0], [1.5, 1.0],
                        [-2.1, -1.1], [-1.1, -2.1], [-1.6, -1.1], [1.1, 2.1], [2.1, 1.1], [1.6, 1.1]])
        y_class = np.asarray([0, 0, 0, 1, 1, 1] * 2)
        y_reg = X[:, 0] * 1.7 - X[:, 1] * 0.4
        examples = [
            ("lda", {"solver": "lsqr", "shrinkage": "auto"}, y_class),
            ("qda", {"solver": "eigen", "shrinkage": "auto", "reg_param": 0.1}, y_class),
            ("linear_svr", {"loss": "squared_epsilon_insensitive", "dual": "False"}, y_reg),
            ("hist_gradient_boosting_reg", {"loss": "quantile", "quantile": 0.5, "max_depth": 2, "max_iter": 5}, y_reg),
            ("knn", {"metric": "mahalanobis", "metric_params": {"VI": [[1.0, 0.0], [0.0, 1.0]]}}, y_class),
        ]
        for algorithm_id, parameters, target in examples:
            with self.subTest(algorithm=algorithm_id):
                estimator = self._estimator(self.algorithms[algorithm_id], validate_algorithm_parameters(self.algorithms[algorithm_id], parameters, {"training_samples": len(y_class), "features": 2, "classes_minus_one": 1}))
                estimator.fit(X, target)
                self.assertEqual(len(estimator.predict(X)), len(target))

    def test_knn_distance_metric_options_execute_with_public_estimator(self):
        import numpy as np

        metadata = self.algorithms["knn"]
        X = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0], [0.2, 0.3], [2.7, 0.8]])
        y = np.asarray([0, 0, 1, 1, 0, 1])
        for metric in metadata["parameter_schema"]["metric"]["options"]:
            params = {"metric": metric, "algorithm": "brute", "n_neighbors": 2}
            if metric == "mahalanobis":
                params["metric_params"] = {"VI": [[1.0, 0.0], [0.0, 1.0]]}
            elif metric == "seuclidean":
                params["metric_params"] = {"V": [1.0, 1.0]}
            with self.subTest(metric=metric):
                estimator = self._estimator(metadata, validate_algorithm_parameters(metadata, params, {"training_samples": len(y)}))
                estimator.fit(X, y)
                self.assertEqual(len(estimator.predict(X)), len(y))


if __name__ == "__main__":
    unittest.main()
