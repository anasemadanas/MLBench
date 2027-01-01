import unittest

import numpy as np
import pandas as pd

from core.discovery import discover
from core.unsupervised import run_unsupervised
from core.execution.supervised_factory import create_builtin_model
from benchmark import run_benchmark


class PhaseOneNativeExtensionsTests(unittest.TestCase):
    def test_native_estimators_are_discovered_without_diagnostics(self):
        result = discover(refresh=True)
        ids = {item["id"] for item in result["algorithms"]}
        expected = {
            "multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb",
            "extra_trees_clf", "adaboost_clf", "gradient_boosting_clf",
            "hist_gradient_boosting_clf", "bagging_clf", "mlp_clf", "sgd_clf",
            "linear_svc", "nu_svc", "lda", "qda", "dummy_clf",
            "extra_trees_reg", "adaboost_reg", "gradient_boosting_reg",
            "hist_gradient_boosting_reg", "bagging_reg", "mlp_reg", "lasso",
            "elastic_net", "bayesian_ridge", "huber_reg", "sgd_reg", "svr",
            "linear_svr", "nu_svr", "knn_reg", "dummy_reg", "minibatch_kmeans",
            "hdbscan", "optics", "birch", "mean_shift", "spectral_clustering",
            "gaussian_mixture", "bayesian_gaussian_mixture", "fast_ica", "nmf",
            "truncated_svd", "kernel_pca", "isolation_forest", "local_outlier_factor",
            "one_class_svm",
            "polynomial_reg", "voting_clf", "voting_reg", "stacking_clf", "stacking_reg",
        }
        self.assertTrue(expected <= ids, sorted(expected - ids))
        self.assertEqual(result["diagnostics"], [])

    def test_advanced_estimator_parameters_and_combinations(self):
        logistic, _ = create_builtin_model("logistic_regression", "classification", {
            "solver": "saga", "penalty": "elasticnet", "l1_ratio": 0.35, "C": 2.0,
        })
        self.assertEqual(logistic.get_params()["solver"], "saga")
        self.assertAlmostEqual(logistic.get_params()["l1_ratio"], 0.35)
        with self.assertRaisesRegex(ValueError, "requires solver"):
            create_builtin_model("logistic_regression", "classification", {
                "solver": "lbfgs", "penalty": "elasticnet",
            })

        tree, _ = create_builtin_model("decision_tree_clf", "classification", {
            "criterion": "entropy", "max_depth": 4, "min_samples_leaf": 2,
            "max_features": "sqrt", "ccp_alpha": 0.02,
        })
        self.assertEqual(tree.max_depth, 4)
        self.assertEqual(tree.min_samples_leaf, 2)
        self.assertEqual(tree.max_features, "sqrt")

        forest, _ = create_builtin_model("random_forest_clf", "classification", {
            "n_estimators": 17, "max_depth": 3, "max_features": "log2", "bootstrap": False,
        })
        self.assertEqual(forest.n_estimators, 17)
        self.assertEqual(forest.max_depth, 3)
        self.assertFalse(forest.bootstrap)

        knn, _ = create_builtin_model("knn", "classification", {
            "n_neighbors": 3, "weights": "distance", "metric": "manhattan", "p": 1,
        })
        self.assertEqual(knn.weights, "distance")
        self.assertEqual(knn.metric, "manhattan")

        mlp, _ = create_builtin_model("mlp_clf", "classification", {
            "hidden_layer_sizes": "24,12", "activation": "tanh",
        })
        self.assertEqual(mlp.hidden_layer_sizes, (24, 12))

    def test_voting_stacking_and_polynomial_models_run_end_to_end(self):
        rng = np.random.RandomState(29)
        x = rng.normal(size=60)
        z = rng.normal(size=60)
        frame = pd.DataFrame({
            "x": x,
            "z": z,
            "category": np.where(x > 0, "positive", "negative"),
            "class": np.where(x + z > 0, "yes", "no"),
            "value": 2 * x - x * z + rng.normal(scale=0.1, size=60),
        })
        for algorithm_id in ("voting_clf", "stacking_clf"):
            result = run_benchmark(frame, {
                "task": "classification",
                "roles": {"x": "num", "z": "num", "category": "cat", "class": "target_clf"},
                "algorithms": [algorithm_id],
                "evaluation_method": "stratified_kfold",
                "n_splits": 3,
                "random_state": 29,
            })
            self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))

        for algorithm_id in ("polynomial_reg", "voting_reg", "stacking_reg"):
            result = run_benchmark(frame, {
                "task": "regression",
                "roles": {"x": "num", "z": "num", "category": "cat", "value": "target_reg"},
                "algorithms": [algorithm_id],
                "evaluation_method": "kfold",
                "n_splits": 3,
                "random_state": 29,
            })
            self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))

    def test_anomaly_detection_returns_labels_and_counts(self):
        frame = pd.DataFrame({
            "x": np.r_[np.linspace(-1, 1, 39), 25.0],
            "y": np.r_[np.linspace(-1, 1, 39), -25.0],
        })
        result = run_unsupervised(frame, {
            "task_type": "anomaly_detection",
            "algorithms": ["isolation_forest"],
            "roles": {"x": "num", "y": "num"},
            "random_state": 7,
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertEqual(len(model["details"]["labels"]), len(frame))
        self.assertGreaterEqual(model["metrics"]["outlier_count"], 1)
        self.assertGreater(model["details"]["anomaly_scores"][-1], np.median(model["details"]["anomaly_scores"][:-1]))

    def test_nmf_applies_nonnegative_preprocessing(self):
        frame = pd.DataFrame({
            "x": np.linspace(-10, 10, 40),
            "y": np.linspace(10, -10, 40) ** 2,
        })
        result = run_unsupervised(frame, {
            "task_type": "dimensionality_reduction",
            "algorithms": ["nmf"],
            "roles": {"x": "num", "y": "num"},
            "random_state": 7,
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        transformed = np.asarray(model["details"]["transformed_values"])
        self.assertEqual(transformed.shape, (len(frame), 2))
        self.assertTrue(np.isfinite(transformed).all())


if __name__ == "__main__":
    unittest.main()
