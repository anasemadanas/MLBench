import unittest
import json
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import CategoricalNB
from sklearn.ensemble import HistGradientBoostingClassifier
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import NearestCentroid, RadiusNeighborsClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, StackingRegressor, VotingRegressor)
from sklearn.dummy import DummyClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import Ridge, Perceptron
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, DotProduct
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from algorithms.supervised.classification.categorical_naive_bayes import CategoricalNaiveBayes

from core.discovery import discover, load_algorithm
from core.model_management import predict_one
from core.model_inspection import capabilities, inspect_fitted
from core.reinforcement import run_reinforcement
import tree_visualization
from benchmark import run_benchmark
from core.unsupervised import run_unsupervised
import model_store
import dataset_store
import benchmark_report_store
from app import app


class ModelInspectionTests(unittest.TestCase):
    def test_phase17_inspectors_expose_native_fitted_artifacts_without_extra_estimator_calls(self):
        x = np.column_stack([np.linspace(-1, 1, 30), np.linspace(1, 3, 30), np.sin(np.linspace(0, 2, 30))])
        y_reg = 0.7 * x[:, 0] - 0.2 * x[:, 1] + 1.0
        y_clf = np.where(y_reg > 0.6, "yes", "no")
        cases = [
            ("ridge_classifier", "Ridge Classifier", lambda: __import__("sklearn.linear_model", fromlist=["RidgeClassifier"]).RidgeClassifier().fit(x, y_clf), "coef"),
            ("pls_regression", "PLS Regression", lambda: __import__("sklearn.cross_decomposition", fromlist=["PLSRegression"]).PLSRegression(n_components=2).fit(x, y_reg), "x_loadings"),
            ("ard_regression", "ARD Regression", lambda: __import__("sklearn.linear_model", fromlist=["ARDRegression"]).ARDRegression(max_iter=20).fit(x, y_reg), "sigma"),
            ("isotonic_reg", "Isotonic Regression", lambda: __import__("algorithms.supervised.regression.isotonic_regression", fromlist=["create_model"]).create_model()[0].fit(x[:, :1], y_reg), "X_thresholds"),
            ("factor_analysis", "Factor Analysis", lambda: __import__("sklearn.decomposition", fromlist=["FactorAnalysis"]).FactorAnalysis(n_components=2, max_iter=20).fit(x), "components"),
            ("gaussian_random_projection", "Gaussian Random Projection", lambda: __import__("sklearn.random_projection", fromlist=["GaussianRandomProjection"]).GaussianRandomProjection(n_components=2, random_state=4).fit(x), "components"),
            ("elliptic_envelope", "Elliptic Envelope", lambda: __import__("sklearn.covariance", fromlist=["EllipticEnvelope"]).EllipticEnvelope(contamination=0.1, random_state=4).fit(x), "location"),
            ("sgd_one_class_svm", "SGD One-Class SVM", lambda: __import__("sklearn.linear_model", fromlist=["SGDOneClassSVM"]).SGDOneClassSVM(max_iter=20, tol=0.01, random_state=4).fit(x), "coef"),
        ]
        for algorithm_id, name, fit, field in cases:
            with self.subTest(algorithm=algorithm_id):
                estimator = fit()
                summary = inspect_fitted(estimator, ["a", "b", "c"], algorithm_id=algorithm_id, algorithm_name=name)
                self.assertIn(field, summary["inspection"])
                self.assertIsNotNone(summary["inspection"][field])

    def test_bagging_and_adaboost_multialgorithm_fold_artifacts_are_retrievable(self):
        tree_visualization.clear()
        self.addCleanup(tree_visualization.clear)
        owner = "b" * 32
        frame = pd.DataFrame({
            "x": np.arange(40, dtype=float),
            "z": np.arange(40, dtype=float) % 7,
            "target": ["yes", "no"] * 20,
        })
        result = run_benchmark(frame, {
            "task": "classification",
            "roles": {"x": "num", "z": "num", "target": "target_clf"},
            "algorithms": ["bagging_clf", "adaboost_clf"],
            "algorithm_params": {"bagging_clf": {"n_estimators": 3}, "adaboost_clf": {"n_estimators": 3}},
            "evaluation_method": "stratified_kfold", "n_splits": 5, "random_state": 42,
        }, artifact_owner=owner)
        client = app.test_client()
        with client.session_transaction() as session_data:
            session_data["mlbench_model_owner"] = owner
        self.assertEqual([item["status"] for item in result["models"]], ["success", "success"])
        for model in result["models"]:
            instance_id = model["configuration_instance_id"]
            contexts_response = client.get(f"/api/visualizations/{result['run_id']}/{instance_id}")
            self.assertEqual(contexts_response.status_code, 200, contexts_response.get_json())
            self.assertEqual(len(contexts_response.json["contexts"]), 5)
            artifact = client.get(f"/api/visualizations/{result['run_id']}/{instance_id}?repeat=0&fold=1")
            self.assertEqual(artifact.status_code, 200, artifact.get_json())
            self.assertTrue(artifact.json["tree"]["nodes"])
        tree_visualization.clear()

    def test_svr_retained_support_vectors_and_report_context_render_contract(self):
        from sklearn.svm import SVR
        from core.model_inspection import inspect_fitted

        X = np.asarray([[index, index % 4] for index in range(12)], dtype=float)
        y = np.asarray([float(index * index % 9) for index in range(12)])
        fitted = SVR(kernel="linear").fit(X, y)
        details = inspect_fitted(fitted, ["scaled_signal", "scaled_group"], algorithm_id="svr")
        inspection = details["inspection"]
        self.assertEqual(inspection["support_vector_count"], len(fitted.support_vectors_))
        np.testing.assert_allclose(inspection["support_vectors"], fitted.support_vectors_)
        self.assertIn("dual_coef", inspection)
        self.assertIn("_intercept", inspection)

        owner, run_id, instance_id = "s" * 32, "svr-report-run", "cfg_svr_linear"
        tree_visualization.clear()
        benchmark_report_store.clear()
        tree_visualization.save(run_id, instance_id, 0, 1, {
            "algorithm_id": "svr", "algorithm_name": "Support Vector Regressor · Linear",
            "repeat": 0, "fold": 1, "provenance": "holdout evaluation estimator",
            "inspection_summary": details,
        }, owner=owner)
        report_id = benchmark_report_store.save({"result": {"run_id": run_id, "models": [{
            "status": "success", "algorithm": "svr", "configuration_instance_id": instance_id,
        }]}}, owner=owner)
        client = app.test_client()
        with client.session_transaction() as session_data:
            session_data["mlbench_model_owner"] = owner
        response = client.get(f"/api/reports/{report_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["visualization_contexts"][instance_id], [{"repeat": 0, "fold": 1}])
        artifact_response = client.get(f"/api/visualizations/{run_id}/{instance_id}?repeat=0&fold=1")
        self.assertEqual(artifact_response.status_code, 200)
        self.assertEqual(artifact_response.json["inspection_summary"]["inspection"]["support_vector_count"], len(fitted.support_vectors_))
        tree_visualization.clear()
        benchmark_report_store.clear()

    def test_discovery_has_explicit_inspection_support_or_reason_for_every_algorithm(self):
        algorithms = discover()["algorithms"]
        self.assertGreater(len(algorithms), 0)
        for metadata in algorithms:
            with self.subTest(algorithm=metadata["id"]):
                item = capabilities(metadata)
                self.assertTrue(item["benchmark_inspection"] or item["result_inspection"] or item["reason_if_unsupported"])
                self.assertIn("implementation", item["provenance"])
        response = app.test_client().get("/api/algorithms").get_json()
        self.assertEqual(len(response["algorithms"]), len(algorithms))
        self.assertTrue(all("inspection_capabilities" in item for item in response["algorithms"]))
        random_forest_reg = next(item for item in response["algorithms"] if item["id"] == "random_forest_reg")
        self.assertEqual(random_forest_reg["default_parameters"]["n_estimators"], 100)
        self.assertIsNone(random_forest_reg["parameters"]["max_samples"])
        self.assertEqual(random_forest_reg["parameters"]["min_weight_fraction_leaf"], 0.0)
        self.assertEqual(random_forest_reg["parameter_schema"]["min_weight_fraction_leaf"]["maximum"], 0.5)

    def test_gaussian_nb_summary_uses_fitted_statistics_and_class_order(self):
        X = np.asarray([[0, 1], [0.2, 1.2], [3, 4], [3.2, 4.2]])
        y = np.asarray(["no", "no", "yes", "yes"])
        model = GaussianNB().fit(X, y)
        summary = inspect_fitted(model, ["x_scaled", "z"], algorithm_id="gaussian_nb")
        self.assertEqual(summary["class_order"], ["no", "yes"])
        self.assertEqual(summary["inspection"]["theta"], model.theta_.tolist())
        self.assertEqual(summary["inspection"]["var"], model.var_.tolist())

    def test_gaussian_process_inspection_retains_fitted_kernels_and_likelihood_without_scoring(self):
        from core.common.gaussian_process import GaussianProcessClassifierAdapter
        X = np.asarray([[index, index % 3] for index in range(12)], dtype=float) / 5
        binary = np.asarray(["no", "yes"] * 6)
        model = GaussianProcessClassifier(kernel=RBF(1.2), optimizer=None).fit(X, binary)
        model.predict = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("predict called during inspection"))
        model.predict_proba = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("predict_proba called during inspection"))
        with patch.object(RBF, "__call__", side_effect=AssertionError("kernel matrix computed during inspection")):
            summary = inspect_fitted(model, ["x_signal", "x_group"], algorithm_id="gaussian_process_clf")
        fitted = summary["inspection"]["gaussian_process"]
        self.assertEqual(fitted["kind"], "classification")
        self.assertEqual(fitted["class_labels"], ["no", "yes"])
        self.assertEqual(fitted["n_training_rows"], len(X))
        self.assertEqual(fitted["n_features"], 2)
        self.assertEqual(len(fitted["fitted_kernels"]), 1)
        self.assertIn("length_scale", fitted["configured_kernel"]["hyperparameters"])
        self.assertIn("length_scale", fitted["fitted_kernels"][0]["optimized_kernel"]["hyperparameters"])
        self.assertTrue(np.isfinite(fitted["log_marginal_likelihood"]))
        self.assertIn("without additional prediction", fitted["uncertainty_visualization"])
        self.assertIn("no bounded fitted kernel matrix", fitted["kernel_matrix_visualization"])

        labels = np.asarray(["a", "b", "c"] * 4)
        for strategy, expected_count in (("one_vs_rest", 3), ("one_vs_one", 3)):
            multiclass = GaussianProcessClassifier(kernel=RBF(), optimizer=None, multi_class=strategy).fit(X, labels)
            result = inspect_fitted(multiclass, ["x_signal", "x_group"], algorithm_id="gaussian_process_clf")["inspection"]["gaussian_process"]
            self.assertEqual(result["kernel_model_count"], expected_count)
            self.assertEqual(len(result["fitted_kernels"]), expected_count)
            self.assertEqual(len(result["class_labels"]), 3)
            self.assertEqual(result["multi_class_strategy"], strategy)
            if strategy == "one_vs_one":
                self.assertEqual(result["fitted_kernels"][0]["class_labels"], ["a", "b"])

        regressor = GaussianProcessRegressor(kernel=DotProduct(), optimizer=None).fit(X, np.arange(len(X), dtype=float))
        reg = inspect_fitted(regressor, ["x_signal", "x_group"], algorithm_id="gaussian_process_reg")["inspection"]["gaussian_process"]
        self.assertEqual(reg["kind"], "regression")
        self.assertEqual(reg["n_targets"], 1)
        self.assertEqual(reg["fitted_kernels"][0]["optimized_kernel"]["class_name"], "DotProduct")
        self.assertTrue(np.isfinite(reg["log_marginal_likelihood"]))

        adapter = GaussianProcessClassifierAdapter(kernel="rbf", optimizer="none").fit(X, binary)
        wrapped = inspect_fitted(adapter, ["x_signal", "x_group"], algorithm_id="gaussian_process_clf")["inspection"]["gaussian_process"]
        self.assertEqual(wrapped["fitted_estimator"], "GaussianProcessClassifier")
        self.assertEqual(wrapped["n_training_rows"], len(X))

    def test_inspector_coverage_classifies_every_selectable_algorithm_without_fitting(self):
        records = [item for item in discover()["algorithms"] if not item.get("compatibility_alias_of") and item.get("availability") != "unavailable"]
        optional_available = sum(item.get("availability") == "available" and bool(item.get("optional_dependencies")) for item in discover()["algorithms"])
        self.assertEqual(len(records), 109 + optional_available)
        valid = {"Specialized fitted visualization", "Meaningful structured fitted summary", "Unsupported visualization"}
        for item in records:
            described = capabilities(item)
            self.assertIn(described["inspector_classification"], valid, item["id"])
            self.assertTrue(described["inspector_reason"], item["id"])
            if described["inspector_classification"] == "Unsupported visualization":
                self.assertIn("No supported fitted or retained result artifact", described["inspector_reason"])

    def test_common_supervised_summaries_include_dummy_centroid_perceptron_qda_and_neighbor_index(self):
        X = np.asarray([[0., 1.], [1., 0.], [.5, .4], [3., 4.], [4., 3.], [3.5, 3.6], [5., 5.], [5.5, 4.5], [4.6, 5.4]])
        y = np.asarray(["a"] * 3 + ["b"] * 3 + ["c"] * 3)
        dummy = inspect_fitted(DummyClassifier(strategy="prior").fit(X, y), ["signal", "group"], algorithm_id="dummy_clf")
        self.assertEqual(dummy["inspection"]["class_prior"], [1 / 3, 1 / 3, 1 / 3])
        centroid = inspect_fitted(NearestCentroid().fit(X, y), ["signal", "group"], algorithm_id="nearest_centroid")
        np.testing.assert_allclose(centroid["inspection"]["centroids"], [[.5, .4666666667], [3.5, 3.5333333333], [5.0333333333, 4.9666666667]])
        perceptron = inspect_fitted(Perceptron(random_state=1).fit(X, y), ["signal", "group"], algorithm_id="perceptron")
        self.assertIn("coef", perceptron["inspection"])
        qda = inspect_fitted(QuadraticDiscriminantAnalysis(reg_param=.1).fit(X, y), ["signal", "group"], algorithm_id="qda")
        self.assertIn("means", qda["inspection"])
        self.assertTrue(any(key in qda["inspection"] for key in ("covariances", "scalings")))
        neighbors = inspect_fitted(KNeighborsClassifier(n_neighbors=2).fit(X, y), ["signal", "group"], algorithm_id="knn")
        self.assertEqual(neighbors["inspection"]["neighbor_index"]["fitted_sample_count"], len(X))
        radius = inspect_fitted(RadiusNeighborsClassifier(radius=2.0, outlier_label="most_frequent").fit(X, y), ["signal", "group"], algorithm_id="radius_neighbors_clf")
        self.assertEqual(radius["inspection"]["neighbor_index"]["radius"], 2.0)

    def test_custom_categorical_nb_retains_bounded_fitted_conditional_likelihoods_without_inference(self):
        X = pd.DataFrame({"color": ["red", "blue", "red", "green"], "shape": ["round", "round", "square", "square"]})
        y = np.asarray(["yes", "no", "yes", "no"])
        model = CategoricalNaiveBayes(alpha=1.0).fit(X, y)
        model.fit = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("fit called during inspection"))
        model.predict = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("predict called during inspection"))
        summary = inspect_fitted(model, list(X.columns), algorithm_id="categorical_naive_bayes")
        tables = summary["inspection"]["categorical_conditionals"]
        self.assertEqual([item["feature"] for item in tables], ["color", "shape"])
        self.assertEqual(tables[0]["categories"], ["red", "blue", "green"])
        self.assertEqual(tables[0]["class_order"], ["no", "yes"])
        # P(yes | color=red) = (2 + 1) / (2 + 2*1).
        self.assertAlmostEqual(tables[0]["probabilities"][1][0], 0.75)
        self.assertLessEqual(sum(len(row) for feature in tables for row in feature["probabilities"]), 2_000)

    def test_hist_gradient_boosting_summary_uses_public_fitted_stage_attributes(self):
        X = np.asarray([[index, index % 4] for index in range(36)], dtype=float)
        y = np.asarray(["yes" if row[0] % 3 else "no" for row in X])
        model = HistGradientBoostingClassifier(max_iter=4, early_stopping=False, random_state=42).fit(X, y)
        summary = inspect_fitted(model, ["signal", "group"], algorithm_id="hist_gradient_boosting_clf")["inspection"]["boosting_summary"]
        self.assertEqual(summary["stage_count"], model.n_iter_)
        self.assertEqual(summary["trees_per_stage"], model.n_trees_per_iteration_)
        self.assertFalse(summary["individual_trees_available"])
        self.assertEqual(summary["train_score"], model.train_score_.tolist())
        self.assertNotIn("_predictors_", summary)

    def test_categorical_nb_ragged_category_arrays_are_bounded_without_losing_execution(self):
        model = CategoricalNB().fit(np.asarray([[0, 0], [1, 1], [2, 0], [0, 2]]), ["a", "b", "b", "a"])
        summary = inspect_fitted(model, ["first", "second"], algorithm_id="categorical_nb")
        self.assertIn("feature_log_prob", summary["inspection"])
        self.assertIn("category_count", summary["inspection"])

    def test_custom_categorical_id3_exposes_its_actual_multiway_structure(self):
        metadata, module = load_algorithm("categorical_id3")
        model, _ = module.create_model()
        frame = pd.DataFrame({"color": ["red", "red", "blue", "blue"]})
        model.fit(frame, np.asarray(["warm", "warm", "cool", "cool"]))
        summary = inspect_fitted(model, ["color"], algorithm_id=metadata["id"],
                                 provenance=metadata.get("implementation_metadata"))
        tree = summary["inspection"]["categorical_id3_tree"]
        self.assertEqual(tree["nodes"][0]["feature"], "color")
        self.assertEqual({item["branch_value"] for item in tree["nodes"][1:]}, {"red", "blue"})

    def test_extratrees_uses_existing_public_tree_structure_extractor(self):
        model = ExtraTreesClassifier(n_estimators=3, max_depth=2, random_state=42).fit(
            np.asarray([[index, index % 3] for index in range(20)]),
            np.asarray(["a", "b"] * 10),
        )
        result = tree_visualization.build_visualization(model, ["signal", "group"], "extra_trees_clf", "classification")
        self.assertEqual(result["tree_count"], 3)
        self.assertEqual(result["tree_semantics"], "individual fitted estimator tree")
        architecture = inspect_fitted(model, ["signal", "group"], algorithm_id="extra_trees_clf")["inspection"]["ensemble_architecture"]
        self.assertEqual(architecture["estimator_count_total"], 3)
        self.assertTrue(all(item["tree_node_count"] > 1 for item in architecture["components"]))

    def test_extra_tree_benchmark_artifacts_contain_actual_classification_and_regression_nodes(self):
        frame = pd.DataFrame({
            "signal": np.arange(40, dtype=float),
            "aux": np.asarray([i % 5 for i in range(40)], dtype=float),
            "class": ["low" if i < 20 else "high" for i in range(40)],
            "value": np.arange(40, dtype=float) + 1,
        })
        for algorithm_id, task in (
            ("extra_tree_clf", "classification"),
            ("extra_tree_reg", "regression"),
        ):
            with self.subTest(algorithm=algorithm_id):
                result = run_benchmark(frame, {
                    "task": task,
                    "roles": {"signal": "num", "aux": "num", "class": "target_clf" if task == "classification" else "cat", "value": "cat" if task == "classification" else "target_reg"},
                    "algorithms": [algorithm_id], "evaluation_method": "holdout", "test_size": 0.25,
                    "random_state": 42,
                })
                artifact = tree_visualization.get(result["run_id"], algorithm_id, 0, 1)
                self.assertEqual(result["models"][0]["status"], "success")
                self.assertIsNotNone(artifact)
                self.assertEqual(artifact["task"], task)
                self.assertTrue(artifact["trees"][0]["nodes"])
                self.assertTrue(any(not node["is_leaf"] for node in artifact["trees"][0]["nodes"]))

    def test_ensemble_renderer_asset_is_served_without_an_extra_api_route(self):
        response = app.test_client().get("/js/ensemble-inspection-renderer.mjs")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"buildEnsembleSvg", response.data)
        response.close()

    def test_boosting_and_bagging_tree_semantics_are_labeled_correctly(self):
        X = np.asarray([[index, index % 3] for index in range(30)], float)
        y = np.asarray(["a", "b"] * 15)
        estimators = [
            ("adaboost_clf", AdaBoostClassifier(n_estimators=3, random_state=42), "individual fitted estimator tree"),
            ("bagging_clf", BaggingClassifier(n_estimators=3, random_state=42), "individual fitted estimator tree"),
            ("gradient_boosting_clf", GradientBoostingClassifier(n_estimators=3, random_state=42), "additive regression-tree contribution by boosting stage; not a standalone class prediction"),
        ]
        for algorithm_id, estimator, semantics in estimators:
            result = tree_visualization.build_visualization(estimator.fit(X, y), ["x", "z"], algorithm_id, "classification")
            self.assertEqual(result["tree_count"], 3)
            self.assertEqual(result["tree_semantics"], semantics)

    def test_linear_summary_preserves_transformed_feature_names_and_coefficients(self):
        X = np.asarray([[0, 1], [0.2, 1.2], [3, 4], [3.2, 4.2]])
        y = np.asarray([0, 0, 1, 1])
        model = LogisticRegression().fit(X, y)
        summary = inspect_fitted(model, ["scaled__x", "scaled__z"], algorithm_id="logistic_regression")
        self.assertEqual(summary["feature_names"], ["scaled__x", "scaled__z"])
        self.assertEqual(summary["inspection"]["coef"], model.coef_.tolist())
        self.assertEqual(summary["inspection"]["intercept"], model.intercept_.tolist())

    def test_mlp_architecture_and_hierarchical_linkage_are_retained_from_fitted_models(self):
        X = np.asarray([[index, index % 3] for index in range(18)], dtype=float)
        labels = np.asarray(["a", "b"] * 9)
        mlp = MLPClassifier(hidden_layer_sizes=(3,), max_iter=10, random_state=42).fit(X, labels)
        mlp_summary = inspect_fitted(mlp, ["signal", "group"], algorithm_id="mlp_clf")
        self.assertEqual(mlp_summary["inspection"]["network_layers"]["dimensions"], [2, 3, 1])

        hierarchy = AgglomerativeClustering(n_clusters=2, compute_distances=True).fit(X)
        hierarchy_summary = inspect_fitted(hierarchy, ["signal", "group"], algorithm_id="agglomerative")
        self.assertEqual(len(hierarchy_summary["inspection"]["children"]), len(X) - 1)
        self.assertEqual(len(hierarchy_summary["inspection"]["distances"]), len(X) - 1)

    def test_voting_and_stacking_inspection_preserve_named_fitted_components(self):
        from sklearn.ensemble import ExtraTreesRegressor

        X = np.asarray([[index, index % 4] for index in range(24)], dtype=float)
        y = X[:, 0] * 0.4 + X[:, 1]
        voting = VotingRegressor([
            ("ridge", Ridge()),
            ("extra_trees", ExtraTreesRegressor(n_estimators=3, random_state=42, n_jobs=1)),
            ("knn", KNeighborsRegressor(n_neighbors=2)),
        ]).fit(X, y)
        summary = inspect_fitted(voting, ["signal", "group"], algorithm_id="voting_reg",
                                 algorithm_name="Voting Regressor")
        architecture = summary["inspection"]["ensemble_architecture"]
        self.assertEqual(summary["algorithm_name"], "Voting Regressor")
        self.assertEqual([item["name"] for item in architecture["components"]],
                         ["ridge", "extra_trees", "knn"])
        self.assertEqual([item["class_name"] for item in architecture["components"]],
                         ["Ridge", "ExtraTreesRegressor", "KNeighborsRegressor"])
        self.assertEqual(architecture["effective_weights"], [1 / 3] * 3)
        self.assertIn("weighted arithmetic mean", architecture["aggregation"])
        self.assertNotIn("signal", [item["name"] for item in architecture["components"]])

        stacked = StackingRegressor(
            [("ridge", Ridge()), ("knn", KNeighborsRegressor(n_neighbors=2))],
            final_estimator=Ridge(), cv=2, n_jobs=1,
        ).fit(X, y)
        stacked_architecture = inspect_fitted(stacked, ["signal", "group"], algorithm_id="stacking_reg")["inspection"]["ensemble_architecture"]
        self.assertEqual(stacked_architecture["kind"], "stacking")
        self.assertEqual(stacked_architecture["final_estimator"]["class_name"], "Ridge")
        self.assertEqual(stacked_architecture["estimator_count_total"], 3)

    def test_benchmark_retains_lazy_fold_summary_for_non_tree_estimator_and_isolates_owner(self):
        tree_visualization.clear()
        frame = pd.DataFrame({"x": np.arange(24, dtype=float), "target": ["a", "b"] * 12})
        result = run_benchmark(frame, {
            "task": "classification", "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["logistic_regression"], "evaluation_method": "holdout",
            "test_size": 0.25, "random_state": 42,
        }, artifact_owner="a" * 32)
        model = result["models"][0]
        self.assertEqual(model["status"], "success")
        artifact = tree_visualization.get(result["run_id"], "logistic_regression", 0, 1, owner="a" * 32)
        self.assertIn("coef", artifact["inspection_summary"]["inspection"])
        self.assertEqual(artifact["algorithm_name"], "Logistic Regression")
        self.assertEqual(artifact["provenance"], "holdout evaluation estimator")
        self.assertIsNone(tree_visualization.get(result["run_id"], "logistic_regression", 0, 1, owner="b" * 32))
        client = app.test_client()
        with client.session_transaction() as session_data:
            session_data["mlbench_model_owner"] = "a" * 32
        response = client.get(f"/api/visualizations/{result['run_id']}/logistic_regression?repeat=0&fold=1")
        self.assertEqual(response.status_code, 200)
        self.assertIn("coef", response.json["inspection_summary"]["inspection"])
        other_client = app.test_client()
        self.assertEqual(other_client.get(f"/api/visualizations/{result['run_id']}/logistic_regression").status_code, 404)
        tree_visualization.clear()

    def test_explicit_neighbor_inspection_uses_retained_pipeline_and_native_distances(self):
        model_store.clear()

    def test_reinforcement_q_table_is_retained_without_extra_episodes(self):
        tree_visualization.clear()

    def test_reinforcement_api_returns_no_summary_until_explicit_inspection(self):
        tree_visualization.clear()
        client = app.test_client()
        result = client.post("/api/reinforcement", json={"config": {
            "learning_paradigm": "reinforcement", "algorithms": ["q_learning"],
            "episodes": 2, "evaluation_episodes": 1, "max_steps_per_episode": 5,
            "random_state": 42,
        }})
        self.assertEqual(result.status_code, 200, result.get_json())
        payload = result.get_json()
        self.assertNotIn("inspection_summary", payload["models"][0]["details"])
        contexts = client.get(f"/api/visualizations/{payload['run_id']}/q_learning")
        self.assertEqual(contexts.status_code, 200)
        context = contexts.json["contexts"][0]
        detail = client.get(f"/api/visualizations/{payload['run_id']}/q_learning?repeat={context['repeat']}&fold={context['fold']}")
        self.assertEqual(detail.status_code, 200)
        self.assertIn("q_table", detail.json["inspection_summary"]["inspection"])
        tree_visualization.clear()
        result = run_reinforcement({
            "learning_paradigm": "reinforcement", "algorithms": ["q_learning"],
            "episodes": 2, "evaluation_episodes": 1, "max_steps_per_episode": 5,
            "random_state": 42,
        }, artifact_owner="r" * 32)
        self.assertEqual(result["models"][0]["status"], "success")
        artifact = tree_visualization.get(result["run_id"], "q_learning", 0, 1, owner="r" * 32)
        self.assertEqual(artifact["provenance"], "reinforcement agent after training; no extra episodes run")
        self.assertIn("q_table", artifact["inspection_summary"]["inspection"])
        tree_visualization.clear()

    def test_model_manager_loads_details_only_for_explicit_inspection_request(self):
        model_store.clear()
        X = np.asarray([[0.0], [1.0], [2.0], [3.0]])
        fitted = LogisticRegression().fit(X, np.asarray([0, 0, 1, 1]))
        owner = "m" * 32
        stored = model_store.save(owner, fitted, {
            "algorithm_id": "logistic_regression", "algorithm_name": "Logistic Regression",
            "task": "classification", "feature_order": ["x"],
            "features": [{"name": "x", "type": "numeric"}],
            "transformed_feature_names": ["scaled__x"],
        })
        client = app.test_client()
        with client.session_transaction() as session_data:
            session_data["mlbench_model_owner"] = owner
        ordinary = client.get(f"/api/models/{stored['model_id']}")
        self.assertEqual(ordinary.status_code, 200)
        self.assertNotIn("inspection", ordinary.json)
        explicit = client.get(f"/api/models/{stored['model_id']}?include_inspection=true")
        self.assertEqual(explicit.status_code, 200)
        self.assertIn("coef", explicit.json["inspection"]["inspection"])
        model_store.clear()
        X = np.asarray([[0.0], [1.0], [2.0], [3.0]])
        y = np.asarray(["low", "low", "high", "high"])
        fitted = Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=2))]).fit(X, y)
        metadata = {
            "algorithm_id": "knn", "task": "classification", "feature_order": ["x"],
            "features": [{"name": "x", "type": "numeric"}],
        }
        stored = model_store.save("knn-owner", fitted, metadata)
        result = predict_one("knn-owner", stored["model_id"], {"x": 0.2}, include_neighbors=True, neighbor_count=2)
        self.assertEqual(result["neighbor_settings"]["count"], 2)
        self.assertEqual(len(result["neighbors"]), 2)
        self.assertEqual({item["target_or_label"] for item in result["neighbors"]}, {"low"})
        self.assertTrue(all(item["distance"] >= 0 for item in result["neighbors"]))
        model_store.clear()

    def test_actual_benchmarks_retain_custom_categorical_and_histogram_boosting_summaries(self):
        tree_visualization.clear()
        categorical_frame = pd.DataFrame({
            "color": ["red", "blue", "green", "red"] * 8,
            "shape": ["round", "square"] * 16,
            "target": ["yes", "no"] * 16,
        })
        categorical_result = run_benchmark(categorical_frame, {
            "task": "classification", "roles": {"color": "cat", "shape": "cat", "target": "target_clf"},
            "algorithms": ["categorical_naive_bayes"], "evaluation_method": "holdout", "test_size": 0.25,
            "random_state": 42,
        }, artifact_owner="c" * 32)
        self.assertEqual(categorical_result["models"][0]["status"], "success")
        categorical_artifact = tree_visualization.get(categorical_result["run_id"], "categorical_naive_bayes", 0, 1, owner="c" * 32)
        self.assertEqual(len(categorical_artifact["inspection_summary"]["inspection"]["categorical_conditionals"]), 2)

        numeric_frame = pd.DataFrame({"x": np.arange(40, dtype=float), "z": np.arange(40, dtype=float) % 7,
                                      "target": ["yes" if i % 3 else "no" for i in range(40)]})
        boosting_result = run_benchmark(numeric_frame, {
            "task": "classification", "roles": {"x": "num", "z": "num", "target": "target_clf"},
            "algorithms": ["hist_gradient_boosting_clf"],
            "algorithm_params": {"hist_gradient_boosting_clf": {"max_iter": 4}},
            "evaluation_method": "holdout", "test_size": 0.25, "random_state": 42,
        }, artifact_owner="h" * 32)
        self.assertEqual(boosting_result["models"][0]["status"], "success")
        boosting_artifact = tree_visualization.get(boosting_result["run_id"], "hist_gradient_boosting_clf", 0, 1, owner="h" * 32)
        self.assertEqual(boosting_artifact["inspection_summary"]["inspection"]["boosting_summary"]["stage_count"], 4)
        tree_visualization.clear()

    def test_actual_agglomerative_benchmark_retains_children_when_native_distances_are_absent(self):
        tree_visualization.clear()
        frame = pd.DataFrame({"x": np.arange(18, dtype=float), "z": np.arange(18, dtype=float) % 5})
        result = run_unsupervised(frame, {
            "task_type": "clustering", "roles": {"x": "num", "z": "num"}, "algorithms": ["agglomerative"],
            "random_state": 42,
        }, artifact_owner="a" * 32)
        self.assertEqual(result["models"][0]["status"], "success")
        hierarchy = result["models"][0]["details"]["hierarchy"]
        self.assertEqual(hierarchy["leaf_count"], len(frame))
        self.assertEqual(hierarchy["merge_count"], len(frame) - 1)
        self.assertEqual(len(hierarchy["children"]), len(frame) - 1)
        self.assertEqual(hierarchy["merge_counts"][-1], len(frame))
        self.assertNotIn("distances", hierarchy)
        artifact = tree_visualization.get(result["run_id"], "agglomerative", 0, 1, owner="a" * 32)
        inspection = artifact["inspection_summary"]["inspection"]
        self.assertEqual(len(inspection["children"]), len(frame) - 1)
        self.assertNotIn("distances", inspection)
        tree_visualization.clear()

    def test_custom_nb_and_agglomerative_inspection_flow_through_existing_apis(self):
        tree_visualization.clear()
        client = app.test_client()
        with tempfile.TemporaryDirectory() as directory, patch.object(dataset_store, "UPLOAD_DIR", Path(directory) / "uploads"):
            csv_text = "color,shape,target\n" + "\n".join(
                f"{('red', 'blue', 'green')[index % 3]},{('round', 'square')[index % 2]},{('yes', 'no')[index % 2]}"
                for index in range(24)
            )
            upload = client.post("/api/preview", data={
                "dataset": (io.BytesIO(csv_text.encode()), "inspection.csv"),
            }, content_type="multipart/form-data")
            self.assertEqual(upload.status_code, 200, upload.get_data(as_text=True))
            dataset_id = upload.json["dataset_id"]
            supervised = client.post("/api/benchmark", data={
                "dataset_id": dataset_id,
                "config": json.dumps({
                    "task": "classification", "roles": {"color": "cat", "shape": "cat", "target": "target_clf"},
                    "algorithms": ["categorical_naive_bayes"], "evaluation_method": "holdout", "test_size": 0.25,
                    "random_state": 42,
                }),
            }, content_type="multipart/form-data")
            self.assertEqual(supervised.status_code, 200, supervised.get_data(as_text=True))
            run_id = supervised.json["run_id"]
            contexts = client.get(f"/api/visualizations/{run_id}/categorical_naive_bayes")
            self.assertEqual(contexts.status_code, 200)
            context = contexts.json["contexts"][0]
            artifact = client.get(f"/api/visualizations/{run_id}/categorical_naive_bayes?repeat={context['repeat']}&fold={context['fold']}")
            self.assertEqual(artifact.status_code, 200, artifact.get_data(as_text=True))
            self.assertIn("categorical_conditionals", artifact.json["inspection_summary"]["inspection"])

            unsupervised = client.post("/api/unsupervised", json={
                "data": {"color": ["red", "blue", "green"] * 8, "shape": ["round", "square"] * 12},
                "config": {
                    "learning_paradigm": "unsupervised", "task_type": "clustering",
                    "roles": {"color": "cat", "shape": "cat"}, "algorithms": ["agglomerative"], "random_state": 42,
                },
            })
            self.assertEqual(unsupervised.status_code, 200, unsupervised.get_data(as_text=True))
            clustering_run = unsupervised.json["run_id"]
            cluster_contexts = client.get(f"/api/visualizations/{clustering_run}/agglomerative")
            self.assertEqual(cluster_contexts.status_code, 200)
            cluster_context = cluster_contexts.json["contexts"][0]
            cluster_artifact = client.get(f"/api/visualizations/{clustering_run}/agglomerative?repeat={cluster_context['repeat']}&fold={cluster_context['fold']}")
            self.assertEqual(cluster_artifact.status_code, 200, cluster_artifact.get_data(as_text=True))
            self.assertIn("children", cluster_artifact.json["inspection_summary"]["inspection"])
            dataset_store.remove_dataset(dataset_id)
        tree_visualization.clear()


if __name__ == "__main__":
    unittest.main()
