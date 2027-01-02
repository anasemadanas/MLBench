import io
import json
import unittest

import pandas as pd
from unittest.mock import patch
from pathlib import Path

from app import app, validate_paradigm_file
from benchmark import CLASSIFICATION, REGRESSION, run_benchmark
from core.result_schema import public_error_message
import dataset_store
from core.discovery import ALGORITHM_ROOT, discover, load_algorithm
from core.common.optimization import workload_configuration_digest


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = (
    "x,z,category,target\n"
    + "".join(
        f"{index},{index % 7},{'red' if index % 2 else 'blue'},{'yes' if index % 2 else 'no'}\n"
        for index in range(40)
    )
).encode()


class AlgorithmExecutionTests(unittest.TestCase):
    def test_public_model_error_redacts_absolute_paths_and_keeps_actionable_messages(self):
        self.assertEqual(public_error_message(ValueError("invalid target classes")), "invalid target classes")
        safe = public_error_message(RuntimeError(r"Could not load C:\Users\private\models\secret.pkl"))
        self.assertNotIn("C:\\Users", safe)
        self.assertIn("protected server logs", safe)

    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = {}
        self._upload("supervised")
        for paradigm in ("unsupervised", "semi_supervised", "self_supervised"):
            self._upload(paradigm)

    def tearDown(self):
        for dataset_id in self.dataset_ids.values():
            if isinstance(dataset_id, list):
                for nested_id in dataset_id:
                    dataset_store.remove_dataset(nested_id)
            else:
                dataset_store.remove_dataset(dataset_id)

    def _upload(self, paradigm):
        endpoint = "/api/preview" if paradigm == "supervised" else f"/api/paradigms/{paradigm}/datasets"
        response = self.client.post(
            endpoint,
            data={
                "dataset": (io.BytesIO(SAMPLE_CSV), f"{paradigm}.csv"),
                **({"paradigm": paradigm} if paradigm == "supervised" else {}),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids[paradigm] = dataset_id
        return dataset_id

    def _run(self, paradigm, algorithms, algorithm_params=None, confirm_workload=False,
             preprocessing=None, feature_selection=None, optimization=None):
        dataset_id = self.dataset_ids.get(paradigm)
        if paradigm == "supervised":
            config = {
                "learning_paradigm": "supervised",
                "task": "classification",
                "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
                "algorithms": algorithms,
                "evaluation_method": "holdout",
                "test_size": 0.25,
                "random_state": 3,
                **({"preprocessing": preprocessing} if preprocessing is not None else {}),
                **({"feature_selection": feature_selection} if feature_selection is not None else {}),
                **({"optimization": optimization} if optimization is not None else {}),
                **({"algorithm_params": algorithm_params} if algorithm_params is not None else {}),
            }
            if confirm_workload:
                config["workload_confirmation"] = {"accepted": True, "estimated_fit_units": 15000}
                config["workload_confirmation"]["configuration_digest"] = workload_configuration_digest(config)
            response = self.client.post(
                "/api/benchmark",
                data={"dataset_id": dataset_id, "config": json.dumps(config)},
                content_type="multipart/form-data",
            )
        elif paradigm == "unsupervised":
            config = {
                "learning_paradigm": paradigm,
                "task_type": "clustering",
                "roles": {"x": "num", "z": "num"},
                "algorithms": algorithms,
                "algorithm_params": {"dbscan": {"min_samples": 3}},
                "random_state": 3,
            }
            response = self.client.post(
                "/api/unsupervised", json={"dataset_id": dataset_id, "config": config}
            )
        elif paradigm == "semi_supervised":
            config = {
                "learning_paradigm": paradigm,
                "task_type": "classification",
                "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
                "algorithms": algorithms,
                "labeled_ratio": 0.5,
                "random_state": 3,
            }
            response = self.client.post(
                "/api/semi-supervised", json={"dataset_id": dataset_id, "config": config}
            )
        elif paradigm == "self_supervised":
            config = {
                "learning_paradigm": paradigm,
                "task_type": "representation_learning",
                "feature_columns": ["x", "z"],
                "algorithms": algorithms,
                "algorithm_params": {
                    "linear_autoencoder": {"embedding_dim": 1, "epochs": 4, "learning_rate": 0.01},
                    "linear_contrastive": {"embedding_dim": 1, "epochs": 4, "learning_rate": 0.01},
                },
                "random_state": 3,
            }
            response = self.client.post(
                "/api/self-supervised",
                json={"pretraining_dataset_id": dataset_id, "config": config},
            )
        else:
            config = {
                "learning_paradigm": paradigm,
                "task_type": "value_based",
                "algorithms": algorithms,
                "episodes": 4,
                "max_steps_per_episode": 12,
                "environment": {"type": "GridWorld", "rows": 4, "columns": 4},
                "random_state": 3,
            }
            response = self.client.post("/api/reinforcement", json={"config": config})
        return response

    def test_phase17_new_supervised_estimators_execute_through_benchmark_api(self):
        cases = [
            ("ridge_classifier", "classification", {"solver": "auto"}),
            ("ridge_classifier_cv", "classification", {"cv": 3, "alphas": [0.1, 1.0], "class_weight": "balanced"}),
            ("pls_regression", "regression", {"n_components": 2}),
            ("ard_regression", "regression", {"max_iter": 30}),
            ("orthogonal_matching_pursuit", "regression", {"n_nonzero_coefs": 2}),
            ("orthogonal_matching_pursuit_cv", "regression", {"max_iter": 2, "cv": 3}),
            ("isotonic_reg", "regression", {"increasing": "auto"}),
        ]
        for algorithm_id, task, parameters in cases:
            with self.subTest(algorithm=algorithm_id):
                if task == "classification":
                    response = self._run("supervised", [algorithm_id], {algorithm_id: parameters})
                else:
                    csv = ("x,z,target\n" + "".join(f"{i},{i % 7},{i * 0.7 + 1}\n" for i in range(40))).encode()
                    uploaded = self.client.post("/api/preview", data={
                        "dataset": (io.BytesIO(csv), "phase17-regression.csv"), "paradigm": "supervised",
                    }, content_type="multipart/form-data")
                    self.assertEqual(uploaded.status_code, 200, uploaded.get_json())
                    dataset_id = uploaded.get_json()["dataset_id"]
                    feature_roles = {"x": "num", "target": "target_reg"}
                    if algorithm_id != "isotonic_reg":
                        feature_roles["z"] = "num"
                    config = {
                        "learning_paradigm": "supervised", "task": "regression",
                        "roles": feature_roles,
                        "algorithms": [algorithm_id], "algorithm_params": {algorithm_id: parameters},
                        "evaluation_method": "holdout", "test_size": 0.25, "random_state": 3,
                    }
                    response = self.client.post("/api/benchmark", data={
                        "dataset_id": dataset_id, "config": json.dumps(config),
                    }, content_type="multipart/form-data")
                    self.dataset_ids.setdefault("supervised_extra", []).append(dataset_id)
                self.assertEqual(response.status_code, 200, response.get_json())
                model = response.get_json()["models"][0]
                self.assertEqual(model["algorithm_id"], algorithm_id)
                self.assertEqual(model["status"], "success", model)

    def test_phase17_new_unsupervised_estimators_fit_and_return_bounded_artifacts(self):
        cases = {
            "affinity_propagation": "clustering",
            "factor_analysis": "dimensionality_reduction",
            "gaussian_random_projection": "dimensionality_reduction",
            "sparse_random_projection": "dimensionality_reduction",
            "isomap": "dimensionality_reduction",
            "locally_linear_embedding": "dimensionality_reduction",
            "dictionary_learning": "dimensionality_reduction",
            "minibatch_dictionary_learning": "dimensionality_reduction",
            "elliptic_envelope": "anomaly_detection",
            "sgd_one_class_svm": "anomaly_detection",
        }
        for algorithm_id, task in cases.items():
            with self.subTest(algorithm=algorithm_id):
                params = {
                    "factor_analysis": {"max_iter": 20},
                    "dictionary_learning": {"n_components": 2, "max_iter": 5, "transform_max_iter": 10},
                    "minibatch_dictionary_learning": {"n_components": 2, "max_iter": 5, "transform_max_iter": 10, "batch_size": 8},
                    "isomap": {"n_neighbors": 5, "n_components": 2},
                    "locally_linear_embedding": {"n_neighbors": 6, "n_components": 2, "max_iter": 30},
                    "gaussian_random_projection": {"n_components": 2},
                    "sparse_random_projection": {"n_components": 2},
                    "elliptic_envelope": {"contamination": 0.1},
                    "sgd_one_class_svm": {"max_iter": 30, "tol": 0.01},
                }.get(algorithm_id, {})
                config = {
                    "learning_paradigm": "unsupervised", "task_type": task,
                    "roles": {"x": "num", "z": "num"}, "algorithms": [algorithm_id],
                    "algorithm_params": {algorithm_id: params}, "random_state": 3,
                }
                response = self.client.post("/api/unsupervised", json={
                    "dataset_id": self.dataset_ids["unsupervised"], "config": config,
                })
                self.assertEqual(response.status_code, 200, response.get_json())
                model = response.get_json()["models"][0]
                self.assertEqual(model["algorithm_id"], algorithm_id)
                self.assertEqual(model["status"], "success", model)
                if task == "dimensionality_reduction":
                    self.assertTrue(model["details"]["transformed_values"])

    def test_phase17_resource_guards_reject_before_native_estimator_fitting(self):
        from core.common.optimization import validate_non_supervised_resource_work, validate_specialized_estimator_work
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        with self.assertRaisesRegex(ValueError, "pairwise temporary storage"):
            validate_non_supervised_resource_work(
                ["affinity_propagation"], catalog, {}, 10_000, 20, "clustering",
            )
        with self.assertRaisesRegex(ValueError, "n_components.*available training limit"):
            validate_specialized_estimator_work(
                ["pls_regression"], {"pls_regression": {"n_components": 20}}, 8, 3,
                metadata_by_id=catalog,
            )
        with self.assertRaisesRegex(ValueError, "exactly one numeric feature"):
            validate_specialized_estimator_work(
                ["isotonic_reg"], {}, 20, 2, metadata_by_id=catalog,
            )
        from core.unsupervised import run_unsupervised
        large = pd.DataFrame({"x": range(10_000), "z": range(10_000, 20_000)})
        clustering = {"task_type": "clustering", "roles": {"x": "num", "z": "num"}, "algorithms": ["affinity_propagation"]}
        with patch("sklearn.cluster.AffinityPropagation.fit", side_effect=AssertionError("fit must not run")) as fit:
            with self.assertRaisesRegex(ValueError, "pairwise temporary storage"):
                run_unsupervised(large, clustering)
            fit.assert_not_called()
        small = pd.DataFrame({"x": range(40), "z": [i % 7 for i in range(40)]})
        projection = {"task_type": "dimensionality_reduction", "roles": {"x": "num", "z": "num"}, "algorithms": ["gaussian_random_projection"]}
        with patch("sklearn.random_projection.GaussianRandomProjection.fit", side_effect=AssertionError("fit must not run")) as fit:
            with self.assertRaisesRegex(ValueError, "n_components='auto'.*available input features"):
                run_unsupervised(small, projection)
            fit.assert_not_called()

    def test_phase17_catalog_expansion_preserves_alias_and_has_zero_diagnostics(self):
        catalog = discover(refresh=True)
        self.assertEqual(len(catalog["algorithms"]), 139)
        selectable = [item for item in catalog["algorithms"] if item.get("availability") == "available" and not item.get("compatibility_alias_of")]
        optional_available = sum(item.get("availability") == "available" and bool(item.get("optional_dependencies")) for item in catalog["algorithms"])
        self.assertEqual(len(selectable), 114 + optional_available)
        self.assertEqual(catalog["diagnostics"], [])
        self.assertEqual([item["id"] for item in catalog["algorithms"] if item.get("compatibility_alias_of")], ["decision_tree_id3"])
        for item in selectable:
            if item["id"] in {
                "ridge_classifier", "ridge_classifier_cv", "pls_regression", "ard_regression",
                "orthogonal_matching_pursuit", "orthogonal_matching_pursuit_cv", "isotonic_reg",
                "affinity_propagation", "factor_analysis", "gaussian_random_projection",
                "sparse_random_projection", "isomap", "locally_linear_embedding",
                "dictionary_learning", "minibatch_dictionary_learning", "elliptic_envelope", "sgd_one_class_svm",
            }:
                self.assertEqual(item["implementation_metadata"]["library"], "scikit-learn")
                self.assertEqual(item["implementation_metadata"]["installed_versions"]["scikit-learn"], "1.10.0")

    def test_api_runs_single_and_multiple_selected_algorithms_for_each_paradigm(self):
        selections = {
            "supervised": (["knn"], ["knn", "logistic_regression"]),
            "unsupervised": (["kmeans"], ["kmeans", "dbscan"]),
            "semi_supervised": (["label_spreading"], ["label_spreading", "self_training"]),
            "self_supervised": (["linear_autoencoder"], ["linear_autoencoder", "linear_contrastive"]),
            "reinforcement": (["q_learning"], ["q_learning", "sarsa"]),
        }
        for paradigm, (single, multiple) in selections.items():
            with self.subTest(paradigm=paradigm, count="single"):
                single_response = self._run(paradigm, single)
                self.assertEqual(single_response.status_code, 200, single_response.get_json())
                single_result = single_response.get_json()
                self.assertEqual(single_result["learning_paradigm"], paradigm)
                self.assertEqual(
                    [model.get("algorithm_id", model.get("algorithm")) for model in single_result["models"]],
                    single,
                )
                self.assertEqual(single_result["models"][0]["status"], "success", single_result["models"][0])

            with self.subTest(paradigm=paradigm, count="multiple"):
                multi_response = self._run(paradigm, multiple)
                self.assertEqual(multi_response.status_code, 200, multi_response.get_json())
                multi_result = multi_response.get_json()
                self.assertEqual(multi_result["learning_paradigm"], paradigm)
                self.assertEqual(
                    {model.get("algorithm_id", model.get("algorithm")) for model in multi_result["models"]},
                    set(multiple),
                )
                self.assertTrue(all(model["status"] == "success" for model in multi_result["models"]))

    def test_frontend_shaped_request_runs_every_current_supervised_algorithm(self):
        metadata = {item["id"]: item for item in discover()["algorithms"]}
        parameters = {
            algorithm_id: metadata[algorithm_id]["parameters"]
            for algorithm_id in CLASSIFICATION
        }
        # This fixture's one-hot expansion is rank-deficient for native QDA defaults.
        # Use QDA's explicitly supported regularized configuration for the all-algorithm smoke test.
        parameters["qda"] = {**parameters["qda"], "solver": "eigen", "shrinkage": "auto"}
        parameters["radius_neighbors_clf"] = {**parameters["radius_neighbors_clf"], "radius": 1000.0}
        response = self._run("supervised", CLASSIFICATION, parameters, confirm_workload=True)
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(
            {model["algorithm"] for model in models},
            set(CLASSIFICATION),
        )
        self.assertTrue(all(model["status"] == "success" for model in models), models)

    def test_histogram_boosting_coerces_frontend_integral_number_to_float(self):
        features = [[float(index), float(index % 5)] for index in range(40)]
        for algorithm_id, target in (
            ("hist_gradient_boosting_clf", ["positive" if index % 2 else "negative" for index in range(40)]),
            ("hist_gradient_boosting_reg", [float(index + 1) for index in range(40)]),
        ):
            with self.subTest(algorithm=algorithm_id):
                _metadata, module = load_algorithm(algorithm_id)
                estimator, _scale = module.create_model(max_iter=5, max_features=1, random_state=42)
                self.assertIs(type(estimator.get_params()["max_features"]), float)
                estimator.fit(features, target)
                self.assertEqual(len(estimator.predict(features)), len(target))

    def test_histogram_boosting_integer_search_candidate_is_normalized_through_api(self):
        config = {
            "task": "classification",
            "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
            "algorithms": ["hist_gradient_boosting_clf"],
            "algorithm_params": {"hist_gradient_boosting_clf": {"max_features": 1, "max_iter": 5}},
            "evaluation_method": "holdout",
            "test_size": 0.25,
            "random_state": 42,
            "optimization": {
                "method": "grid_search",
                "cv": 2,
                "n_iter": 1,
                "parameter_spaces": {"hist_gradient_boosting_clf": {"max_features": [1]}},
            },
        }
        response = self.client.post(
            "/api/benchmark",
            data={"dataset_id": self.dataset_ids["supervised"], "config": json.dumps(config)},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        model = response.get_json()["models"][0]
        self.assertEqual(model["status"], "success", model)
        best_value = model["fold_results"][0]["optimization"]["best_parameters"]["max_features"]
        self.assertIs(type(best_value), float)
        self.assertEqual(best_value, 1.0)

    def test_qda_reports_fold_local_rank_limit_and_accepts_eigen_shrinkage(self):
        columns = [f"feature_{index}" for index in range(1, 8)]
        rows = [",".join([*columns, "target"])]
        for index in range(24):
            values = [str(float(index + (index * feature % 7))) for feature in range(1, 8)]
            label = "No" if index < 8 else "Yes"
            rows.append(",".join([*values, label]))
        upload = self.client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(("\n".join(rows) + "\n").encode()), "qda_rank.csv"), "paradigm": "supervised"},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload.status_code, 200, upload.get_json())
        dataset_id = upload.get_json()["dataset_id"]
        self.dataset_ids["qda_rank_test"] = dataset_id

        def submit(parameters):
            config = {
                "task": "classification",
                "roles": {**{column: "num" for column in columns}, "target": "target_clf"},
                "algorithms": ["qda"],
                "algorithm_params": {"qda": parameters},
                "evaluation_method": "holdout",
                "test_size": 0.25,
                "random_state": 42,
            }
            return self.client.post(
                "/api/benchmark",
                data={"dataset_id": dataset_id, "config": json.dumps(config)},
            )

        limited = submit({})
        self.assertEqual(limited.status_code, 200, limited.get_json())
        limited_model = limited.get_json()["models"][0]
        self.assertEqual(limited_model["status"], "error")
        self.assertIn("rank-deficient in fold 1 for class 'Yes': rank 5 of 7 transformed features from 12 training samples", limited_model["error"])
        self.assertIn("7 transformed features", limited_model["error"])

        regularized = submit({"solver": "eigen", "shrinkage": "auto"})
        self.assertEqual(regularized.status_code, 200, regularized.get_json())
        regularized_model = regularized.get_json()["models"][0]
        self.assertEqual(regularized_model["status"], "success", regularized_model.get("error"))

    def test_knn_accepts_valid_k_and_rejects_invalid_or_oversized_values(self):
        for k in (1, 5, 15):
            with self.subTest(k=k):
                result = self._run(
                    "supervised",
                    ["knn"],
                    {"knn": {"n_neighbors": k}},
                ).get_json()["models"][0]
                self.assertEqual(result["status"], "success", result)
                self.assertEqual(
                    result["algorithm_configuration"]["parameters"]["n_neighbors"],
                    k,
                )

        for k in (0, -1, 2.5, True):
            with self.subTest(invalid_k=k):
                result = self._run(
                    "supervised",
                    ["knn"],
                    {"knn": {"n_neighbors": k}},
                ).get_json()["models"][0]
                self.assertEqual(result["status"], "error")
                self.assertIn("positive integer", result["error"])
                self.assertNotIn("traceback", result)

        response = self._run(
            "supervised",
            ["knn", "logistic_regression"],
            {"knn": {"n_neighbors": 31}},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        models = {model["algorithm"]: model for model in response.get_json()["models"]}
        knn = models["knn"]
        logistic = models["logistic_regression"]
        self.assertEqual(knn["status"], "error")
        self.assertIn("training sample count (30)", knn["error"])
        self.assertEqual(logistic["status"], "success", logistic)

    def test_new_preprocessing_pipeline_runs_fold_local_inside_nested_search(self):
        from core.common.preprocessing import BoundedPCA
        from sklearn.linear_model import LogisticRegression

        estimator_fits = []
        pca_fits = []
        original_estimator_fit = LogisticRegression.fit
        original_pca_fit_transform = BoundedPCA.fit_transform

        def count_estimator_fit(estimator, *args, **kwargs):
            estimator_fits.append(1)
            return original_estimator_fit(estimator, *args, **kwargs)

        def count_pca_fit_transform(transformer, *args, **kwargs):
            pca_fits.append(1)
            return original_pca_fit_transform(transformer, *args, **kwargs)

        config_optimization = {
            "method": "grid_search", "cv": 2, "n_iter": 1, "scoring": "accuracy",
            "parameter_spaces": {"logistic_regression": {"C": [1.0]}},
        }
        with patch.object(LogisticRegression, "fit", new=count_estimator_fit), patch.object(
            BoundedPCA, "fit_transform", new=count_pca_fit_transform,
        ):
            response = self._run(
                "supervised", ["logistic_regression"], optimization=config_optimization,
                preprocessing={
                    "missing_indicators": True, "encoding": "frequency",
                    "numeric_transform": "power", "power_method": "yeo-johnson",
                    "feature_extraction": "pca", "feature_components": 2,
                },
            )
        self.assertEqual(response.status_code, 200, response.get_json())
        model = response.get_json()["models"][0]
        self.assertEqual(model["status"], "success", model)
        self.assertEqual(len(estimator_fits), 3, "two inner-fold fits plus one inner-search refit")
        self.assertEqual(len(pca_fits), 3, "preprocessing is fitted separately in each inner training fold and refit")

    def test_excessive_rfe_nested_search_is_rejected_before_any_selector_or_model_fit(self):
        from sklearn.svm import LinearSVC
        from sklearn.tree import DecisionTreeClassifier

        estimator_fits = []
        selector_fits = []
        original_estimator_fit = DecisionTreeClassifier.fit
        original_selector_fit = LinearSVC.fit

        def count_estimator_fit(estimator, *args, **kwargs):
            estimator_fits.append(1)
            return original_estimator_fit(estimator, *args, **kwargs)

        def count_selector_fit(estimator, *args, **kwargs):
            selector_fits.append(1)
            return original_selector_fit(estimator, *args, **kwargs)

        optimization = {
            "method": "grid_search", "cv": 10, "n_iter": 10, "scoring": "accuracy",
            "parameter_spaces": {"decision_tree_clf": {
                "max_depth": list(range(1, 21)), "min_samples_split": [2, 3, 4, 5, 6],
            }},
        }
        with patch.object(DecisionTreeClassifier, "fit", new=count_estimator_fit), patch.object(
            LinearSVC, "fit", new=count_selector_fit,
        ):
            response = self._run(
                "supervised", ["decision_tree_clf"], optimization=optimization,
                feature_selection={"method": "rfe", "max_features": 1, "step": 0.01},
            )
        self.assertEqual(response.status_code, 400, response.get_json())
        self.assertIn("per-model limit", response.get_json()["error"])
        self.assertEqual(estimator_fits, [])
        self.assertEqual(selector_fits, [])

    def test_rfe_fit_counts_are_fold_local_in_a_real_benchmark_request(self):
        from sklearn.svm import LinearSVC
        from sklearn.tree import DecisionTreeClassifier

        estimator_fits = []
        selector_fits = []
        original_estimator_fit = DecisionTreeClassifier.fit
        original_selector_fit = LinearSVC.fit

        def count_estimator_fit(estimator, *args, **kwargs):
            estimator_fits.append(1)
            return original_estimator_fit(estimator, *args, **kwargs)

        def count_selector_fit(estimator, *args, **kwargs):
            selector_fits.append(1)
            return original_selector_fit(estimator, *args, **kwargs)

        with patch.object(DecisionTreeClassifier, "fit", new=count_estimator_fit), patch.object(
            LinearSVC, "fit", new=count_selector_fit,
        ):
            response = self._run(
                "supervised", ["decision_tree_clf"],
                feature_selection={"method": "rfe", "max_features": 1, "step": 0.5},
            )
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["models"][0]["status"], "success")
        self.assertEqual(len(estimator_fits), 1)
        self.assertEqual(len(selector_fits), 3)

    def test_fold_local_numeric_and_categorical_transforms_cover_split_contracts(self):
        from core.common.preprocessing import BoundedQuantileTransformer, CategoryCountEncoder

        frame = pd.DataFrame({
            "signal": range(40), "aux": [index % 7 for index in range(40)],
            "category": ["red" if index % 2 else "blue" for index in range(40)],
            "group": [index // 2 for index in range(40)], "time": pd.date_range("2024-01-01", periods=40),
            "target": ["yes" if index % 2 else "no" for index in range(40)],
        })
        external = pd.DataFrame({
            "signal": range(100, 110), "aux": [index % 7 for index in range(10)],
            "category": ["unseen"] * 10, "group": [100 + index for index in range(10)],
            "time": pd.date_range("2025-01-01", periods=10),
            "target": ["yes" if index % 2 else "no" for index in range(10)],
        })
        preprocessing = {
            "numeric_transform": "quantile", "quantile_n_quantiles": 10,
            "encoding": "frequency", "missing_indicators": True,
        }
        scenarios = [
            ("holdout", "holdout", None, 30),
            ("cross_validation", "stratified_kfold", None, 32),
            ("group", "group_kfold", None, 32),
            ("chronological", "time_series_split", None, None),
            ("external", "external_test", external, 40),
        ]
        original_quantile_fit = BoundedQuantileTransformer.fit
        original_category_fit = CategoryCountEncoder.fit
        for name, evaluation_method, external_frame, expected_rows in scenarios:
            quantile_rows = []
            category_rows = []

            def count_quantile_fit(transformer, values, *args, **kwargs):
                quantile_rows.append(int(values.shape[0]))
                return original_quantile_fit(transformer, values, *args, **kwargs)

            def count_category_fit(transformer, values, *args, **kwargs):
                category_rows.append(int(values.shape[0]))
                return original_category_fit(transformer, values, *args, **kwargs)

            roles = {
                "signal": "num", "aux": "num", "category": "cat", "target": "target_clf",
            }
            if name == "group":
                roles["group"] = "group"
            if name == "chronological":
                roles["time"] = "time"
            config = {
                "task": "classification", "roles": roles, "algorithms": ["logistic_regression"],
                "evaluation_method": evaluation_method, "random_state": 31,
                "preprocessing": preprocessing,
                **({"n_splits": 5} if evaluation_method in {"stratified_kfold", "group_kfold", "time_series_split"} else {}),
                **({"test_size": 0.25} if evaluation_method == "holdout" else {}),
            }
            with patch.object(BoundedQuantileTransformer, "fit", new=count_quantile_fit), patch.object(
                CategoryCountEncoder, "fit", new=count_category_fit,
            ):
                result = run_benchmark(frame, config, external_test_frame=external_frame)
            with self.subTest(split=evaluation_method):
                self.assertEqual(result["models"][0]["status"], "success", result["models"][0])
                self.assertEqual(len(quantile_rows), len(category_rows))
                self.assertEqual(quantile_rows, category_rows)
                if expected_rows is not None:
                    expected_fits = 5 if evaluation_method in {"stratified_kfold", "group_kfold"} else 1
                    self.assertEqual(quantile_rows, [expected_rows] * expected_fits)
                elif evaluation_method == "time_series_split":
                    self.assertEqual(len(quantile_rows), 5)
                    self.assertTrue(all(rows < len(frame) for rows in quantile_rows), quantile_rows)

    def test_invalid_selection_is_reported_without_discarding_compatible_results(self):
        selections = {
            "supervised": ["knn", "invalid_algorithm"],
            "unsupervised": ["kmeans", "invalid_algorithm"],
            "semi_supervised": ["label_spreading", "invalid_algorithm"],
            "self_supervised": ["linear_autoencoder", "invalid_algorithm"],
            "reinforcement": ["q_learning", "invalid_algorithm"],
        }
        for paradigm, algorithms in selections.items():
            with self.subTest(paradigm=paradigm):
                response = self._run(paradigm, algorithms)
                self.assertEqual(response.status_code, 200, response.get_json())
                models = response.get_json()["models"]
                self.assertEqual(models[0]["status"], "success", models[0])
                self.assertEqual(models[1]["status"], "error")
                self.assertTrue(models[1]["error"])
                self.assertNotIn("traceback", models[1])

    def test_all_failed_run_returns_each_public_error_without_tracebacks(self):
        response = self._run("supervised", ["missing_one", "missing_two"])
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["execution_status"], "error")
        self.assertEqual(len(result["models"]), 2)
        for model in result["models"]:
            with self.subTest(algorithm=model["algorithm"]):
                self.assertEqual(model["status"], "error")
                self.assertIn("Unknown discovered algorithm", model["error"])
                self.assertNotIn("traceback", model)

    def test_selected_algorithm_from_another_unsupervised_task_is_not_routed_to_clustering(self):
        response = self._run("unsupervised", ["kmeans", "pca"])
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(models[0]["status"], "success", models[0])
        self.assertEqual(models[1]["status"], "error")
        self.assertIn("not clustering", models[1]["error"])

    def test_builtin_algorithms_are_listed_and_implementation_sources_are_in_algorithms(self):
        response = self.client.get("/api/algorithms")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        listed = {item["id"] for item in payload["algorithms"]}
        self.assertEqual(len(listed), 139)
        self.assertIn("scikit-learn", payload["installed_versions"])
        implementation = next(item["implementation_metadata"] for item in payload["algorithms"] if item["id"] == "decision_tree_clf")
        self.assertEqual(implementation["implementation_id"], "native:sklearn.tree.DecisionTreeClassifier")
        expected = set(CLASSIFICATION) | set(REGRESSION) | {
            "kmeans", "dbscan", "agglomerative", "pca", "tsne",
            "self_training", "label_propagation", "label_spreading",
            "linear_autoencoder", "linear_contrastive", "q_learning", "sarsa",
            "expected_sarsa", "double_q_learning", "monte_carlo_control", "n_step_sarsa", "dyna_q",
        }
        self.assertTrue(expected.issubset(listed))

        algorithm_root = (ROOT / "algorithms").resolve()
        sources = [path for path in algorithm_root.rglob("*.py") if path.name != "__init__.py"]
        self.assertTrue(sources)
        for source in sources:
            with self.subTest(source=source.relative_to(ROOT)):
                self.assertEqual(source.resolve().is_relative_to(algorithm_root), True)
        self.assertFalse(any((ROOT / "supervised").rglob("*.py")))

        discovered = discover()
        self.assertTrue(
            {item["id"] for item in discovered["algorithms"]}.issubset(listed)
        )
        self.assertTrue(any(
            item["origin"] == "built-in"
            for item in discovered["algorithms"]
            if item["learning_paradigm"] == "supervised"
        ))

    def test_trusted_supervised_extension_is_discovered_from_its_task_folder_and_executed(self):
        source = ROOT / "algorithms" / "supervised" / "classification" / "test_local_external_temporary.py"
        source.write_text(
            """
from sklearn.dummy import DummyClassifier

ALGORITHM = {
    "id": "local_external_temporary",
    "name": "Local External Test",
    "description": "Temporary trusted local extension test.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"strategy": "most_frequent"},
}

def create_estimator(parameters=None):
    return DummyClassifier(**dict(parameters or {}))
""",
            encoding="utf-8",
        )
        try:
            ids = {item["id"] for item in discover(refresh=True)["algorithms"]}
            self.assertIn("local_external_temporary", ids)
            response = self._run("supervised", ["knn", "local_external_temporary"])
            self.assertEqual(response.status_code, 200, response.get_json())
            models = response.get_json()["models"]
            self.assertEqual([model.get("algorithm_id", model.get("algorithm")) for model in models],
                             ["knn", "local_external_temporary"])
            self.assertTrue(all(model["status"] == "success" for model in models))
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)

    def test_new_builtin_supervised_algorithm_needs_no_registry_edit(self):
        source = ROOT / "algorithms" / "supervised" / "classification" / "test_local_builtin_temporary.py"
        source.write_text(
            """
from sklearn.dummy import DummyClassifier

ALGORITHM = {
    "id": "local_builtin_temporary",
    "name": "Local Built-in Test",
    "description": "Temporary built-in discovery test.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}

def create_model():
    return DummyClassifier(strategy="most_frequent"), False
""",
            encoding="utf-8",
        )
        try:
            discover(refresh=True)
            response = self._run("supervised", ["local_builtin_temporary"])
            self.assertEqual(response.status_code, 200, response.get_json())
            model = response.get_json()["models"][0]
            self.assertEqual(model["status"], "success", model)
            self.assertEqual(
                model.get("algorithm_id", model.get("algorithm")),
                "local_builtin_temporary",
            )
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)

    def test_algorithm_catalog_uses_discovery_without_plugin_management_routes(self):
        response = self.client.get("/api/algorithms")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertNotIn("plugins", body)
        self.assertTrue(body["algorithms"])
        self.assertTrue(all(item["origin"] != "plugin" for item in body["algorithms"]))
        ids = [item["id"] for item in body["algorithms"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(
            item["paradigm"] == item["learning_paradigm"]
            and item["category"] == item["task_type"]
            and item["task_type"] in item["supported_task_types"]
            for item in body["algorithms"]
        ))
        self.assertFalse(any(
            rule.rule.startswith("/api/plugins")
            for rule in app.url_map.iter_rules()
        ))

    def test_family_catalog_groups_only_real_implementations(self):
        response = self.client.get("/api/algorithms")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        families = {
            (family["paradigm"], family["category"], family["family_id"]): family
            for family in body["families"]
        }
        naive_bayes = families[("supervised", "classification", "naive_bayes")]
        self.assertEqual(
            {variant["id"] for variant in naive_bayes["variants"]},
            {"naive_bayes", "categorical_naive_bayes", "multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb"},
        )
        self.assertEqual(
            {variant["variant_id"] for variant in naive_bayes["variants"]},
            {"gaussian", "categorical_laplace", "multinomial", "bernoulli", "complement", "categorical_sklearn"},
        )
        decision_tree = families[("supervised", "classification", "decision_tree")]
        self.assertEqual(
            {variant["id"] for variant in decision_tree["variants"]},
            {"decision_tree_clf", "categorical_id3"},
        )
        self.assertIn("decision_tree_id3", {item["id"] for item in body["algorithms"]})

    def test_all_six_naive_bayes_variants_are_discovered_configurable_and_executable(self):
        response = self.client.get("/api/algorithms")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        ids = {"naive_bayes", "multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb", "categorical_naive_bayes"}
        algorithms = {item["id"]: item for item in body["algorithms"] if item["id"] in ids}
        self.assertEqual(set(algorithms), ids)
        self.assertTrue(all(item["availability"] == "available" for item in algorithms.values()))
        self.assertEqual(algorithms["multinomial_nb"]["preprocessing_mode"], "nonnegative")
        self.assertEqual(algorithms["complement_nb"]["preprocessing_mode"], "nonnegative")
        self.assertEqual(algorithms["categorical_nb"]["preprocessing_mode"], "categorical_nb")
        self.assertIn("var_smoothing", algorithms["naive_bayes"]["parameter_schema"])
        self.assertIn("priors", algorithms["naive_bayes"]["parameter_schema"])
        for algorithm_id in ("multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb"):
            self.assertTrue({"alpha", "force_alpha", "fit_prior", "class_prior"}.issubset(
                algorithms[algorithm_id]["parameter_schema"]
            ))
        self.assertIn("binarize", algorithms["bernoulli_nb"]["parameter_schema"])
        self.assertNotIn("class_prior", algorithms["categorical_naive_bayes"]["parameter_schema"])

        overrides = {
            "naive_bayes": {"priors": [0.5, 0.5]},
            "multinomial_nb": {"alpha": 0.5, "force_alpha": True, "fit_prior": False, "class_prior": [0.5, 0.5]},
            "bernoulli_nb": {"alpha": 0.5, "binarize": 0.25, "force_alpha": True, "fit_prior": False, "class_prior": [0.5, 0.5]},
            "complement_nb": {"alpha": 0.5, "force_alpha": True, "fit_prior": False, "class_prior": [0.5, 0.5]},
            "categorical_nb": {"alpha": 0.5, "force_alpha": True, "fit_prior": False, "class_prior": [0.5, 0.5]},
            "categorical_naive_bayes": {"alpha": 1.0},
        }
        negative_csv = "x,z,category,target\n" + "".join(
            f"{index - 20},{(index % 7) - 3},{'red' if index % 2 else 'blue'},{'yes' if index % 2 else 'no'}\n"
            for index in range(40)
        )
        run = self.client.post("/api/benchmark", data={
            "dataset": (io.BytesIO(negative_csv.encode()), "naive-bayes-negative.csv"),
            "config": json.dumps({
                "task": "classification",
                "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
                "algorithms": list(ids), "algorithm_params": overrides,
                "evaluation_method": "holdout", "test_size": 0.25, "random_state": 5,
            }),
        })
        self.assertEqual(run.status_code, 200, run.get_data(as_text=True))
        models = {model["algorithm"]: model for model in run.get_json()["models"]}
        self.assertEqual(set(models), ids)
        self.assertTrue(all(model["status"] == "success" for model in models.values()),
                        {name: model.get("error") for name, model in models.items()})
        legacy_entropy = next(item for item in body["algorithms"] if item["id"] == "decision_tree_id3")
        self.assertEqual(legacy_entropy["compatibility_alias_of"], "decision_tree_clf")
        for item in body["algorithms"]:
            self.assertTrue(item["family_id"])
            self.assertTrue(item["family_name"])
            self.assertTrue(item["variant_id"])
            self.assertTrue(item["variant_name"])
            self.assertEqual(item["implementation_status"], "implemented")
            self.assertIn(item["availability"], {"available", "unavailable"})
            if item["availability"] == "unavailable":
                self.assertTrue(item.get("optional_dependencies"), item["id"])
            self.assertTrue(set(item["default_parameters"]).issubset(item["parameters"]))
            self.assertEqual(item["supported_tasks"], item["supported_task_types"])

        # Both selected variants preserve the original IDs and real factories.
        result = self._run("supervised", ["naive_bayes", "categorical_naive_bayes"])
        self.assertEqual(result.status_code, 200, result.get_json())
        models = result.get_json()["models"]
        self.assertEqual(
            [model.get("algorithm_id", model["algorithm"]) for model in models],
            ["naive_bayes", "categorical_naive_bayes"],
        )
        self.assertTrue(all(model["status"] == "success" for model in models), models)
        parameterized = self._run(
            "supervised",
            ["categorical_naive_bayes"],
            {"categorical_naive_bayes": {"alpha": 2.5}},
        ).get_json()["models"][0]
        self.assertEqual(parameterized["algorithm_configuration"]["parameters"]["alpha"], 2.5)

    def test_direct_variants_execute_as_independent_api_configurations_with_native_estimator_parameters(self):
        inventory = self.client.get("/api/algorithms")
        self.assertEqual(inventory.status_code, 200)
        inventory_ids = [item["id"] for item in inventory.get_json()["algorithms"]]
        selectable_ids = [item["id"] for item in inventory.get_json()["algorithms"] if item.get("availability") == "available" and not item.get("compatibility_alias_of")]
        self.assertEqual(len(inventory_ids), 139)
        self.assertEqual(len(set(inventory_ids)), 139)
        optional_available = sum(item.get("availability") == "available" and bool(item.get("optional_dependencies")) for item in inventory.get_json()["algorithms"])
        self.assertEqual(len(selectable_ids), 114 + optional_available)
        import algorithms.supervised.classification as classification_factory
        import algorithms.supervised.regression as regression_factory

        constructed = []
        original_classification = classification_factory.create_builtin_model

        def capture_classification(algorithm_id, task_type, parameters=None):
            estimator, scale = original_classification(algorithm_id, task_type, parameters)
            constructed.append((algorithm_id, estimator.get_params(deep=False)))
            return estimator, scale

        classification_config = {
            "task": "classification",
            "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
            "algorithms": ["logistic_regression", "svm", "mlp_clf"],
            "algorithm_instances": [
                {"instance_id": "cfg_logistic_saga", "algorithm_id": "logistic_regression", "label": "Logistic Regression — SAGA", "parameters": {"solver": "saga"}},
                {"instance_id": "cfg_svm_linear", "algorithm_id": "svm", "label": "Support Vector Classifier — Linear", "parameters": {"kernel": "linear"}},
                {"instance_id": "cfg_mlp_lbfgs", "algorithm_id": "mlp_clf", "label": "Multi-layer Perceptron — LBFGS", "parameters": {"solver": "lbfgs"}},
            ],
            "evaluation_method": "holdout", "test_size": 0.25, "random_state": 3,
        }
        with patch.object(classification_factory, "create_builtin_model", side_effect=capture_classification):
            response = self.client.post("/api/benchmark", data={
                "dataset_id": self.dataset_ids["supervised"], "config": json.dumps(classification_config),
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        models = response.get_json()["models"]
        self.assertEqual(len(models), 6)
        self.assertTrue(all(model["status"] == "success" for model in models), models)
        by_label = {model["name"]: model for model in models}
        for label in ("Logistic Regression — SAGA", "Support Vector Classifier — Linear", "Multi-layer Perceptron — LBFGS"):
            self.assertIn(label, by_label)
        self.assertEqual(by_label["Logistic Regression — SAGA"]["algorithm_configuration"]["parameters"]["solver"], "saga")
        self.assertEqual(by_label["Support Vector Classifier — Linear"]["algorithm_configuration"]["parameters"]["kernel"], "linear")
        self.assertEqual(by_label["Multi-layer Perceptron — LBFGS"]["algorithm_configuration"]["parameters"]["solver"], "lbfgs")
        self.assertTrue(any(item[0] == "logistic_regression" and item[1]["solver"] == "saga" for item in constructed))
        self.assertTrue(any(item[0] == "svm" and item[1]["kernel"] == "linear" for item in constructed))
        self.assertTrue(any(item[0] == "mlp_clf" and item[1]["solver"] == "lbfgs" for item in constructed))

        regression_csv = "x,z,target\n" + "".join(f"{i},{i % 5},{2 * i - i % 5}\n" for i in range(40))
        upload = self.client.post("/api/preview", data={
            "dataset": (io.BytesIO(regression_csv.encode()), "variant-regression.csv"), "paradigm": "supervised",
        }, content_type="multipart/form-data")
        self.assertEqual(upload.status_code, 200, upload.get_json())
        regression_dataset = upload.get_json()["dataset_id"]
        self.dataset_ids["variant_regression"] = regression_dataset
        regression_created = []
        original_regression = regression_factory.create_builtin_model

        def capture_regression(algorithm_id, task_type, parameters=None):
            estimator, scale = original_regression(algorithm_id, task_type, parameters)
            regression_created.append((algorithm_id, estimator.get_params(deep=False)))
            return estimator, scale

        regression_config = {
            "task": "regression", "roles": {"x": "num", "z": "num", "target": "target_reg"},
            "algorithms": ["ridge_regression"], "algorithm_params": {"ridge_regression": {"solver": "auto"}},
            "algorithm_instances": [
                {"instance_id": "cfg_ridge_svd", "algorithm_id": "ridge_regression", "label": "Ridge — SVD", "parameters": {"solver": "svd"}},
                {"instance_id": "cfg_ridge_lsqr", "algorithm_id": "ridge_regression", "label": "Ridge — LSQR", "parameters": {"solver": "lsqr"}},
            ],
            "evaluation_method": "holdout", "test_size": 0.25, "random_state": 3,
        }
        with patch.object(regression_factory, "create_builtin_model", side_effect=capture_regression):
            response = self.client.post("/api/benchmark", data={
                "dataset_id": regression_dataset, "config": json.dumps(regression_config),
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        regression_models = response.get_json()["models"]
        self.assertEqual(len(regression_models), 3)
        self.assertTrue(all(model["status"] == "success" for model in regression_models), regression_models)
        self.assertTrue(any(item[0] == "ridge_regression" and item[1]["solver"] == "svd" for item in regression_created))
        self.assertTrue(any(item[0] == "ridge_regression" and item[1]["solver"] == "lsqr" for item in regression_created))

    def test_perceptron_catalog_options_reach_benchmark_execution(self):
        response = self._run("supervised", ["perceptron"], {
            "perceptron": {
                "alpha": 0.002,
                "penalty": "elasticnet",
                "l1_ratio": 0.3,
                "early_stopping": True,
                "validation_fraction": 0.2,
                "n_iter_no_change": 7,
                "fit_intercept": False,
                "shuffle": False,
                "random_state": 9,
            },
        })
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        model = response.get_json()["models"][0]
        self.assertEqual(model["status"], "success", model)
        configured = model["algorithm_configuration"]["parameters"]
        for name, expected in {
            "alpha": 0.002,
            "penalty": "elasticnet",
            "l1_ratio": 0.3,
            "early_stopping": True,
            "validation_fraction": 0.2,
            "n_iter_no_change": 7,
            "fit_intercept": False,
            "shuffle": False,
            "random_state": 9,
        }.items():
            self.assertEqual(configured[name], expected)

        search_config = {
            "task": "classification",
            "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
            "algorithms": ["perceptron"],
            "algorithm_params": {"perceptron": {"early_stopping": True, "validation_fraction": 0.2, "random_state": 9}},
            "evaluation_method": "holdout",
            "test_size": 0.25,
            "random_state": 3,
            "optimization": {
                "method": "grid_search", "cv": 2, "n_iter": 2,
                "parameter_spaces": {"perceptron": {"alpha": [0.001, 0.002]}},
            },
        }
        searched = self.client.post("/api/benchmark", data={
            "dataset_id": self.dataset_ids["supervised"], "config": json.dumps(search_config),
        }, content_type="multipart/form-data")
        self.assertEqual(searched.status_code, 200, searched.get_data(as_text=True))
        searched_model = searched.get_json()["models"][0]
        self.assertEqual(searched_model["status"], "success", searched_model)
        best_parameters = searched_model["fold_results"][0]["optimization"]["best_parameters"]
        self.assertIn(best_parameters["alpha"], [0.001, 0.002])

        config = {
            "learning_paradigm": "supervised",
            "task": "classification",
            "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
            "algorithms": ["perceptron"],
            "evaluation_method": "holdout",
            "test_size": 0.25,
            "random_state": 3,
            "algorithm_params": {"perceptron": {
                "alpha": 0.002, "penalty": "elasticnet", "l1_ratio": 0.3,
                "early_stopping": True, "validation_fraction": 0.2,
                "n_iter_no_change": 7, "fit_intercept": False,
                "shuffle": False, "random_state": 9,
            }},
            "optimization": {
                "method": "grid_search", "cv": 2, "n_iter": 2,
                "parameter_spaces": {"perceptron": {"alpha": [0.001, 0.002]}},
            },
        }
        final = self.client.post("/api/models/train-final", json={
            "algorithm_id": "perceptron", "dataset_id": self.dataset_ids["supervised"],
            "config": config, "name": "Perceptron native options",
        })
        self.assertEqual(final.status_code, 201, final.get_json())
        model_id = final.get_json()["model"]["model_id"]
        prediction = self.client.post(f"/api/models/{model_id}/predict", json={
            "values": {"x": 0.2, "z": 0.1, "category": "red"},
        })
        self.assertEqual(prediction.status_code, 200, prediction.get_json())
        self.assertIn("prediction", prediction.get_json())
        self.client.delete(f"/api/models/{model_id}")

    def test_unimplemented_variant_is_listed_unavailable_and_cannot_load(self):
        source = ALGORITHM_ROOT / "supervised" / "classification" / "test_unimplemented_variant.py"
        source.write_text(
            """
ALGORITHM = {
    "id": "test_unimplemented_variant",
    "name": "Unimplemented test variant",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "test_unimplemented",
    "variant_name": "Unimplemented test variant",
    "description": "Metadata-only test case.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
    "implementation_status": "unimplemented",
}
""",
            encoding="utf-8",
        )
        try:
            discover(refresh=True)
            response = self.client.get("/api/algorithms")
            self.assertEqual(response.status_code, 200)
            item = next(
                item for item in response.get_json()["algorithms"]
                if item["id"] == "test_unimplemented_variant"
            )
            self.assertEqual(item["availability"], "unavailable")
            self.assertEqual(item["status"], "unavailable")
            with self.assertRaisesRegex(ValueError, "unavailable"):
                load_algorithm(item["id"])
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)

    def test_discovery_rejects_duplicate_variant_metadata(self):
        source = ALGORITHM_ROOT / "supervised" / "classification" / "test_duplicate_variant.py"
        source.write_text(
            """
ALGORITHM = {
    "id": "test_duplicate_variant",
    "name": "Duplicate test variant",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "gaussian",
    "variant_name": "Duplicate Gaussian",
    "description": "Duplicate metadata test case.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "implementation_status": "unimplemented",
}
""",
            encoding="utf-8",
        )
        try:
            discover(refresh=True)
            result = discover(refresh=True)
            self.assertNotIn(
                "test_duplicate_variant",
                {item["id"] for item in result["algorithms"]},
            )
            self.assertTrue(any(
                item["file"] == str(source) and "Duplicate algorithm variant" in item["error"]
                for item in result["diagnostics"]
            ))
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)


if __name__ == "__main__":
    unittest.main()
