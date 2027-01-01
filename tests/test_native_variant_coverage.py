import unittest

import sklearn
from core.discovery import discover
from core.execution.supervised_factory import create_builtin_model
from core.parameter_validation import validate_algorithm_parameters


class NativeVariantCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.algorithms = {item["id"]: item for item in discover(refresh=True)["algorithms"]}

    def construct(self, algorithm_id, **parameters):
        metadata = self.algorithms[algorithm_id]
        effective = validate_algorithm_parameters(metadata, parameters)
        return create_builtin_model(algorithm_id, metadata["task_type"], effective)[0]

    def assert_option_reaches(self, algorithm_id, parameter, options, estimator_parameter=None, **extra):
        estimator_parameter = estimator_parameter or parameter
        metadata = self.algorithms[algorithm_id]
        self.assertEqual(set(metadata["parameter_schema"][parameter]["options"]), set(options))
        for option in options:
            with self.subTest(algorithm=algorithm_id, parameter=parameter, value=option):
                option_extra = dict(extra)
                if algorithm_id == "ridge_regression" and parameter == "solver":
                    if option == "lbfgs":
                        option_extra["positive"] = True
                    else:
                        option_extra.pop("positive", None)
                if algorithm_id == "knn" and parameter == "metric":
                    if option == "mahalanobis": option_extra["metric_params"] = {"VI": [[1, 0], [0, 1]]}
                    if option == "seuclidean": option_extra["metric_params"] = {"V": [1, 1]}
                model = self.construct(algorithm_id, **option_extra, **{parameter: option})
                if estimator_parameter in model.get_params(deep=False):
                    expected = option
                    if isinstance(option, str) and option in {"True", "False"}:
                        expected = option == "True"
                    if algorithm_id in {"sgd_clf", "sgd_reg"} and parameter == "penalty" and option == "none":
                        expected = None
                    actual = model.get_params(deep=False)[estimator_parameter]
                    if parameter == "covariance_estimator":
                        if option == "none":
                            self.assertIsNone(actual)
                        else:
                            expected_class = {"ledoit_wolf": "LedoitWolf", "oas": "OAS", "empirical": "EmpiricalCovariance"}[option]
                            self.assertEqual(type(actual).__name__, expected_class)
                            self.assertTrue(callable(actual.fit))
                    else:
                        self.assertEqual(actual, expected)

    def test_installed_sklearn_variant_choices_reach_native_factories(self):
        self.assertEqual(sklearn.__version__, "1.10.0")
        cases = [
            ("nearest_centroid", "priors", ["uniform", "empirical"]),
            ("logistic_regression", "solver", ["auto", "lbfgs", "liblinear", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "sag", "saga"]),
            ("logistic_regression", "penalty", ["l1", "l2", "elasticnet", "none"], {"solver": "saga"}),
            ("ridge_regression", "solver", ["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"]),
            ("lasso", "selection", ["cyclic", "random"]), ("elastic_net", "selection", ["cyclic", "random"]),
            ("svm", "kernel", ["linear", "poly", "rbf", "sigmoid", "precomputed"]),
            ("nu_svc", "kernel", ["linear", "poly", "rbf", "sigmoid", "precomputed"]),
            ("svr", "kernel", ["linear", "poly", "rbf", "sigmoid", "precomputed"]),
            ("nu_svr", "kernel", ["linear", "poly", "rbf", "sigmoid", "precomputed"]),
            ("linear_svc", "loss", ["hinge", "squared_hinge"]),
            ("linear_svc", "penalty", ["l1", "l2"], {"dual": "False"}),
            ("linear_svc", "dual", ["auto", "True", "False"]),
            ("linear_svc", "multi_class", ["ovr", "crammer_singer"]),
            ("linear_svr", "loss", ["epsilon_insensitive", "squared_epsilon_insensitive"]),
            ("linear_svr", "dual", ["auto", "True", "False"], {"loss": "squared_epsilon_insensitive"}),
            ("sgd_clf", "loss", ["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"]),
            ("sgd_clf", "penalty", ["l2", "l1", "elasticnet", "none"]),
            ("sgd_clf", "learning_rate", ["constant", "optimal", "invscaling", "adaptive"]),
            ("sgd_reg", "loss", ["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"]),
            ("mlp_clf", "solver", ["lbfgs", "sgd", "adam"]),
            ("mlp_clf", "activation", ["identity", "logistic", "tanh", "relu"]),
            ("mlp_reg", "solver", ["lbfgs", "sgd", "adam"]),
            ("mlp_reg", "activation", ["identity", "logistic", "tanh", "relu"]),
            ("lda", "solver", ["svd", "lsqr", "eigen"]),
            ("lda", "covariance_estimator", ["none", "ledoit_wolf", "oas", "empirical"], {"solver": "eigen"}),
            ("qda", "solver", ["svd", "eigen"]),
            ("qda", "covariance_estimator", ["none", "ledoit_wolf", "oas", "empirical"], {"solver": "eigen"}),
            ("decision_tree_clf", "criterion", ["gini", "entropy", "log_loss"]),
            ("decision_tree_clf", "splitter", ["best", "random"]),
            ("decision_tree_reg", "criterion", ["squared_error", "absolute_error", "poisson"]),
            ("random_forest_clf", "criterion", ["gini", "entropy", "log_loss"]),
            ("extra_tree_clf", "criterion", ["gini", "entropy", "log_loss"]),
            ("extra_tree_clf", "splitter", ["best", "random"]),
            ("extra_tree_reg", "criterion", ["squared_error", "absolute_error", "poisson"]),
            ("extra_tree_reg", "splitter", ["best", "random"]),
            ("extra_trees_clf", "criterion", ["gini", "entropy", "log_loss"]),
            ("extra_trees_reg", "criterion", ["squared_error", "absolute_error", "poisson"]),
            ("random_forest_reg", "criterion", ["squared_error", "absolute_error", "poisson"]),
            ("knn", "algorithm", ["auto", "ball_tree", "kd_tree", "brute"]),
            ("knn", "metric", ["minkowski", "euclidean", "manhattan", "chebyshev", "cosine", "cityblock", "braycurtis", "canberra", "correlation", "dice", "hamming", "jaccard", "mahalanobis", "rogerstanimoto", "russellrao", "seuclidean", "sokalsneath", "sqeuclidean", "yule"]),
            ("knn", "weights", ["uniform", "distance"]),
            ("gradient_boosting_clf", "loss", ["log_loss", "exponential"]),
            ("gradient_boosting_reg", "loss", ["squared_error", "absolute_error", "huber", "quantile"]),
            ("hist_gradient_boosting_reg", "loss", ["squared_error", "absolute_error", "gamma", "poisson", "quantile"]),
            ("adaboost_reg", "loss", ["linear", "square", "exponential"]),
            ("quantile_reg", "solver", ["highs", "highs-ds", "highs-ipm"]),
            ("gaussian_process_clf", "kernel", ["native", "rbf", "matern", "rational_quadratic", "dot_product", "constant", "white", "exp_sine_squared"]),
            ("gaussian_process_reg", "optimizer", ["fmin_l_bfgs_b", "none"]),
        ]
        for entry in cases:
            algorithm_id, parameter, options, *rest = entry
            extra = rest[0] if rest else {}
            with self.subTest(algorithm=algorithm_id, parameter=parameter):
                self.assert_option_reaches(algorithm_id, parameter, options, **extra)

    def test_nearest_centroid_priors_expose_safe_native_modes_and_restrict_arrays(self):
        metadata = self.algorithms["nearest_centroid"]
        self.assertEqual(metadata["implementation_metadata"]["native_constructor_defaults"]["priors"], "uniform")
        self.assertEqual(metadata["parameters"]["priors"], "uniform")
        model = self.construct("nearest_centroid", priors="empirical")
        self.assertEqual(model.get_params(deep=False)["priors"], "empirical")
        with self.assertRaisesRegex(ValueError, "parameter 'priors'"):
            self.construct("nearest_centroid", priors=[0.5, 0.5])

    def test_extra_tree_catalog_controls_preserve_module_native_defaults(self):
        for algorithm_id, criterion, splitter in (
            ("extra_tree_clf", "gini", "random"),
            ("extra_tree_reg", "squared_error", "random"),
        ):
            metadata = self.algorithms[algorithm_id]
            self.assertEqual(metadata["parameters"]["criterion"], criterion)
            self.assertEqual(metadata["parameters"]["splitter"], splitter)
            self.assertIn("options", metadata["parameter_schema"]["criterion"])
            model = self.construct(algorithm_id)
            self.assertEqual(model.criterion, criterion)
            self.assertEqual(model.splitter, splitter)

    def test_native_defaults_and_documented_overrides_are_constructible_without_fit(self):
        for algorithm_id in ("logistic_regression", "ridge_regression", "elastic_net", "lasso", "svm", "linear_svc", "linear_svr", "sgd_clf", "mlp_clf", "lda", "qda", "knn", "gradient_boosting_reg", "adaboost_reg", "gaussian_process_clf", "gaussian_process_reg"):
            with self.subTest(algorithm=algorithm_id):
                model = self.construct(algorithm_id)
                self.assertTrue(callable(model.fit))
        gp = self.construct("gaussian_process_reg")
        self.assertEqual(gp.get_params(deep=False)["random_state"], 42)  # documented reproducibility override

    def test_installed_adaboost_surface_excludes_removed_algorithm_selector(self):
        for algorithm_id in ("adaboost_clf", "adaboost_reg"):
            metadata = self.algorithms[algorithm_id]
            model = self.construct(algorithm_id)
            self.assertNotIn("algorithm", metadata["parameter_schema"])
            self.assertNotIn("algorithm", model.get_params(deep=False))
            self.assertIn("learning_rate", metadata["parameter_schema"])

    def test_conditional_parameter_combinations_are_rejected_before_fit(self):
        invalid = [
            ("logistic_regression", {"solver": "lbfgs", "penalty": "elasticnet"}),
            ("ridge_regression", {"solver": "svd", "positive": True}),
            ("linear_svc", {"penalty": "l1", "loss": "hinge"}),
            ("knn", {"algorithm": "kd_tree", "metric": "cosine"}),
            ("lda", {"solver": "svd", "shrinkage": 0.1}),
            ("hist_gradient_boosting_reg", {"loss": "squared_error", "quantile": 0.5}),
        ]
        for algorithm_id, parameters in invalid:
            with self.subTest(algorithm=algorithm_id, parameters=parameters):
                with self.assertRaises(ValueError):
                    validate_algorithm_parameters(self.algorithms[algorithm_id], parameters)


if __name__ == "__main__":
    unittest.main()
