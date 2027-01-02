import unittest
import io
import json
from unittest import mock

import numpy as np
from sklearn.cluster import BisectingKMeans
from sklearn.decomposition import IncrementalPCA

from app import app
import dataset_store
from core.common.optimization import validate_non_supervised_resource_work, validate_specialized_estimator_work
from core.discovery import discover, load_algorithm
from core.parameter_validation import validate_algorithm_parameters


class Phase09ResourceAlgorithmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = {item["id"]: item for item in discover(refresh=True)["algorithms"]}

    def test_registry_and_native_defaults_include_approved_estimators(self):
        inventory = discover()["algorithms"]
        self.assertEqual(len(inventory), 139)
        selectable = [item for item in inventory if item.get("availability") == "available" and not item.get("compatibility_alias_of")]
        optional_available = sum(
            item.get("availability") == "available" and bool(item.get("optional_dependencies"))
            for item in inventory
        )
        self.assertEqual(len(selectable), 114 + optional_available)
        self.assertEqual(sum(item["task_type"] == "clustering" for item in inventory), 18)
        self.assertEqual(sum(item["task_type"] == "clustering" for item in selectable), 13)
        self.assertEqual(sum(item["task_type"] == "dimensionality_reduction" for item in selectable), 14)
        self.assertEqual(self.catalog["incremental_pca"]["default_parameters"], {
            "n_components": None, "batch_size": None, "whiten": False, "copy": True,
        })
        _, incremental_module = load_algorithm("incremental_pca")
        self.assertIsInstance(incremental_module.create_estimator(), IncrementalPCA)
        _, bisecting_module = load_algorithm("bisecting_kmeans")
        self.assertIsInstance(bisecting_module.create_estimator(), BisectingKMeans)

    def test_incremental_pca_parameter_validation_preserves_native_nullable_defaults(self):
        metadata = self.catalog["incremental_pca"]
        self.assertEqual(validate_algorithm_parameters(metadata, {}, {"samples": 24, "features": 4}), {
            "n_components": None, "batch_size": None, "whiten": False, "copy": True,
        })
        values = validate_algorithm_parameters(
            metadata, {"n_components": 2, "batch_size": 5, "whiten": True, "copy": False},
            {"samples": 24, "features": 4},
        )
        self.assertEqual(values, {"n_components": 2, "batch_size": 5, "whiten": True, "copy": False})
        with self.assertRaisesRegex(ValueError, "batch_size must be at least n_components"):
            validate_algorithm_parameters(metadata, {"n_components": 3, "batch_size": 2}, {"samples": 24, "features": 4})
        with self.assertRaisesRegex(ValueError, r"cannot exceed min\(samples, features\)"):
            validate_algorithm_parameters(metadata, {"n_components": 5}, {"samples": 24, "features": 4})

    def test_dimensionality_reduction_work_estimates_nonempty_inputs_and_instances(self):
        keys = ("pca", "fast_ica", "truncated_svd", "incremental_pca")
        metadata = {key: self.catalog[key] for key in keys}
        overrides = {
            "pca": {"n_components": 3, "svd_solver": "randomized", "n_oversamples": 4, "iterated_power": 3},
            "fast_ica": {"n_components": 3, "max_iter": 17},
            "truncated_svd": {"n_components": 3, "n_iter": 4},
            "incremental_pca": {"n_components": 3, "batch_size": 8},
        }
        result = validate_non_supervised_resource_work(keys, metadata, overrides, 40, 6, "dimensionality_reduction")
        self.assertGreater(result["estimated_work"], 0)
        self.assertGreater(result["pairwise_bytes"], 0)
        metadata["cfg_pca001"] = self.catalog["pca"]
        overrides["cfg_pca001"] = overrides["pca"]
        expanded = validate_non_supervised_resource_work(
            [*keys, "cfg_pca001"], metadata, overrides, 40, 6, "dimensionality_reduction",
        )
        self.assertGreater(expanded["estimated_work"], result["estimated_work"])

    def test_polynomial_guard_accounts_for_degree_interactions_and_search_candidates(self):
        params = {"polynomial_reg": {"degree": 5, "include_bias": False, "interaction_only": False}}
        with mock.patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_KERNEL_BYTES", 1_000_000):
            with self.assertRaisesRegex(ValueError, "53,129 features"):
                validate_specialized_estimator_work(["polynomial_reg"], params, 100, 20)
        with mock.patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_KERNEL_BYTES", 1_000_000_000), \
                mock.patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_WORK", 100_000):
            with self.assertRaisesRegex(ValueError, "search candidates"):
                validate_specialized_estimator_work(
                    ["polynomial_reg"], {"polynomial_reg": {"degree": 2, "interaction_only": True}},
                    100, 10, outer_splits=2,
                    optimization={"method": "grid_search", "cv": 3, "n_iter": 10,
                                  "parameter_spaces": {"polynomial_reg": {"degree": [2, 5]}}},
                )

    def test_polynomial_api_rejects_before_polynomial_transform(self):
        rows = 24
        columns = [f"feature_{index}" for index in range(5)]
        csv = (",".join([*columns, "target"]) + "\n" + "\n".join(
            ",".join(str((row + index) % 17) for index in range(5)) + f",{row * 0.5}"
            for row in range(rows)
        ) + "\n").encode()
        client = app.test_client()
        upload = client.post("/api/preview", data={
            "dataset": (io.BytesIO(csv), "polynomial_guard.csv"), "paradigm": "supervised",
        }, content_type="multipart/form-data")
        self.assertEqual(upload.status_code, 200, upload.get_json())
        dataset_id = upload.get_json()["dataset_id"]
        try:
            config = {"learning_paradigm": "supervised", "task": "regression",
                      "roles": {**{name: "num" for name in columns}, "target": "target_reg"},
                      "algorithms": ["polynomial_reg"], "evaluation_method": "holdout",
                      "algorithm_params": {"polynomial_reg": {"degree": 5, "include_bias": False,
                                                                  "interaction_only": False}}}
            with mock.patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_KERNEL_BYTES", 1), \
                    mock.patch("sklearn.preprocessing.PolynomialFeatures.fit", side_effect=AssertionError("polynomial fit reached")) as fit:
                response = client.post("/api/benchmark", data={
                    "dataset_id": dataset_id, "config": json.dumps(config),
                }, content_type="multipart/form-data")
            self.assertIn(response.status_code, (400, 422), response.get_json())
            self.assertEqual(fit.call_count, 0)
            self.assertIn("degree expansion", response.get_json()["error"].lower())
        finally:
            dataset_store.remove_dataset(dataset_id)

    def test_polynomial_guard_uses_post_onehot_width_for_categorical_features(self):
        rows = 24
        csv = "x,category,target\n" + "".join(
            f"{index},{'category_' + str(index)},{index * 0.25}\n" for index in range(rows)
        )
        client = app.test_client()
        upload = client.post("/api/preview", data={
            "dataset": (io.BytesIO(csv.encode()), "polynomial_categories.csv"), "paradigm": "supervised",
        }, content_type="multipart/form-data")
        self.assertEqual(upload.status_code, 200, upload.get_json())
        dataset_id = upload.get_json()["dataset_id"]
        try:
            config = {"learning_paradigm": "supervised", "task": "regression",
                      "roles": {"x": "num", "category": "cat", "target": "target_reg"},
                      "algorithms": ["polynomial_reg"], "evaluation_method": "holdout",
                      "preprocessing": {"encoding": "onehot", "max_categories": 1000},
                      "algorithm_params": {"polynomial_reg": {"degree": 5, "include_bias": False,
                                                                  "interaction_only": False}}}
            with mock.patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_KERNEL_BYTES", 10_000_000), \
                    mock.patch("sklearn.preprocessing.PolynomialFeatures.fit", side_effect=AssertionError("polynomial fit reached")) as fit:
                response = client.post("/api/benchmark", data={
                    "dataset_id": dataset_id, "config": json.dumps(config),
                }, content_type="multipart/form-data")
            self.assertIn(response.status_code, (400, 422), response.get_json())
            self.assertEqual(fit.call_count, 0)
            self.assertIn("142,505 features", response.get_json()["error"])
        finally:
            dataset_store.remove_dataset(dataset_id)

    def test_incremental_pca_api_fits_and_transforms_in_bounded_batches(self):
        original_transform = IncrementalPCA.transform
        original_partial_fit = IncrementalPCA.partial_fit
        observed_batches = []
        observed_fit_batches = []

        def tracked_transform(estimator, matrix):
            observed_batches.append(len(matrix))
            return original_transform(estimator, matrix)

        def tracked_partial_fit(estimator, matrix, check_input=True):
            observed_fit_batches.append(len(matrix))
            return original_partial_fit(estimator, matrix, check_input=check_input)

        x = np.random.default_rng(42).normal(size=(24, 4))
        payload = {f"feature_{index}": x[:, index].tolist() for index in range(x.shape[1])}
        with mock.patch.object(IncrementalPCA, "transform", new=tracked_transform), \
                mock.patch.object(IncrementalPCA, "partial_fit", new=tracked_partial_fit):
            response = app.test_client().post("/api/unsupervised", json={
                "data": payload,
                "config": {"learning_paradigm": "unsupervised", "task_type": "dimensionality_reduction",
                           "algorithms": ["incremental_pca"], "roles": {key: "num" for key in payload},
                           "algorithm_params": {"incremental_pca": {"n_components": 2, "batch_size": 5,
                                                                       "whiten": True, "copy": True}}},
            })
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()["models"][0]
        self.assertEqual(result["status"], "success", result.get("error"))
        self.assertEqual(result["metrics"]["number_of_output_dimensions"], 2)
        self.assertEqual(len(result["details"]["transformed_values"]), 24)
        self.assertEqual(len(result["details"]["components"]), 2)
        self.assertEqual(len(result["details"]["explained_variance"]), 2)
        self.assertEqual(len(result["details"]["explained_variance_ratio"]), 2)
        self.assertEqual(len(result["details"]["singular_values"]), 2)
        self.assertEqual(observed_fit_batches, [5, 5, 5, 5, 4])
        self.assertEqual(max(observed_batches), 5)
        self.assertEqual(observed_batches, [5, 5, 5, 5, 4])

    def test_bisecting_kmeans_api_returns_actual_clusters(self):
        x = [0.0, 0.1, 0.2, 0.3, 10.0, 10.1, 10.2, 10.3, 20.0, 20.1, 20.2, 20.3]
        response = app.test_client().post("/api/unsupervised", json={
            "data": {"x": x, "y": [value * 0.5 for value in x]},
            "config": {"learning_paradigm": "unsupervised", "task_type": "clustering",
                       "algorithms": ["bisecting_kmeans"],
                       "algorithm_params": {"bisecting_kmeans": {"n_clusters": 3, "init": "k-means++",
                                                                     "n_init": 1, "max_iter": 30,
                                                                     "bisecting_strategy": "largest_cluster"}},
                       "roles": {"x": "num", "y": "num"}, "random_state": 42},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()["models"][0]
        self.assertEqual(result["status"], "success", result.get("error"))
        self.assertEqual(result["metrics"]["number_of_clusters"], 3)


if __name__ == "__main__":
    unittest.main()

