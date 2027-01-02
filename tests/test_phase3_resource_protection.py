import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import io

from core.common.cost_metadata import cost_metadata
from core.common.optimization import validate_non_supervised_resource_work
from core.discovery import discover
from core.self_supervised import run_self_supervised
from core.semi_supervised import run_semi_supervised
from core.unsupervised import run_unsupervised
from app import app
import dataset_store


class PhaseThreeResourceProtectionTests(unittest.TestCase):
    def test_cost_classification_covers_expensive_existing_paradigm_families(self):
        expected = {
            "spectral_clustering", "agglomerative", "dbscan", "gaussian_mixture",
            "kmeans", "tsne", "kernel_pca", "nmf", "one_class_svm",
            "local_outlier_factor", "label_propagation", "label_spreading",
            "linear_autoencoder", "linear_contrastive", "q_learning", "sarsa",
        }
        found = {item["id"] for item in discover()["algorithms"]}
        self.assertTrue(expected <= found)
        for algorithm_id in expected:
            with self.subTest(algorithm_id=algorithm_id):
                metadata = cost_metadata(algorithm_id)
                self.assertEqual(metadata["level"], "configuration_dependent")
                self.assertTrue(metadata["explanation"])
                self.assertFalse(metadata["exclude_from_automatic_selection"])
        for algorithm_id in ("gaussian_process_clf", "gaussian_process_reg"):
            metadata = cost_metadata(algorithm_id)
            self.assertEqual(metadata["level"], "intrinsic")
            self.assertTrue(metadata["exclude_from_automatic_selection"])
            self.assertTrue(metadata["requires_workload_confirmation"])

    def test_advanced_precomputed_input_is_separate_from_cost_level(self):
        metadata = cost_metadata("svm")
        self.assertEqual(metadata["level"], "configuration_dependent")
        self.assertFalse(metadata["high_cost"])
        self.assertEqual(metadata["advanced_input_requirements"][0]["value"], "precomputed")
        self.assertTrue(metadata["advanced_input_requirements"][0]["requires_workload_confirmation"])

    def test_operation_estimate_includes_iterations_and_selected_algorithms(self):
        metadata = {
            "linear_autoencoder": {"id": "linear_autoencoder", "default_parameters": {"epochs": 10, "embedding_dim": 2}},
            "linear_contrastive": {"id": "linear_contrastive", "default_parameters": {"epochs": 10, "embedding_dim": 2}},
        }
        one = validate_non_supervised_resource_work(
            ["linear_autoencoder"], metadata, {}, 20, 3, "self_supervised",
        )
        two = validate_non_supervised_resource_work(
            ["linear_autoencoder", "linear_contrastive"], metadata, {}, 20, 3, "self_supervised",
        )
        more_epochs = validate_non_supervised_resource_work(
            ["linear_autoencoder"], metadata,
            {"linear_autoencoder": {"epochs": 30}}, 20, 3, "self_supervised",
        )
        self.assertEqual(two["estimated_work"], one["estimated_work"] * 2)
        self.assertGreater(more_epochs["estimated_work"], one["estimated_work"])

    def test_self_training_operation_estimate_accounts_for_base_forest_and_refits(self):
        metadata = {"self_training": {"id": "self_training", "default_parameters": {
            "max_iter": 4, "base_n_estimators": 12,
        }}}
        estimate = validate_non_supervised_resource_work(
            ["self_training"], metadata, {}, 32, 5, "semi_supervised",
        )
        self.assertEqual(estimate["estimated_work"], 32 * 5 * 12 * 5 * 5)
        larger_forest = validate_non_supervised_resource_work(
            ["self_training"], metadata,
            {"self_training": {"base_n_estimators": 24}}, 32, 5, "semi_supervised",
        )
        self.assertEqual(larger_forest["estimated_work"], estimate["estimated_work"] * 2)

    def test_kmeans_auto_initialization_estimate_matches_native_random_init(self):
        metadata = {"kmeans": {"id": "kmeans", "default_parameters": {
            "n_clusters": 3, "max_iter": 20, "n_init": "auto", "init": "random",
        }}}
        estimate = validate_non_supervised_resource_work(["kmeans"], metadata, {}, 10, 2)
        self.assertEqual(estimate["estimated_work"], 10 * 2 * 3 * 20 * 10)

    def test_kmeans_auto_initialization_estimate_uses_one_native_kmeans_plus_plus_start(self):
        metadata = {"kmeans": {"id": "kmeans", "default_parameters": {
            "n_clusters": 3, "max_iter": 20, "n_init": "auto", "init": "k-means++",
        }}}
        estimate = validate_non_supervised_resource_work(["kmeans"], metadata, {}, 10, 2)
        self.assertEqual(estimate["estimated_work"], 10 * 2 * 3 * 20)

    def test_pairwise_memory_rejection_precedes_unsupervised_estimator_loading(self):
        frame = pd.DataFrame({"x": np.arange(10, dtype=float), "y": np.arange(10, dtype=float)})
        with patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_KERNEL_BYTES", 100), \
             patch("core.unsupervised.load_algorithm") as load:
            with self.assertRaisesRegex(ValueError, "pairwise temporary storage"):
                run_unsupervised(frame, {
                    "task_type": "clustering", "algorithms": ["spectral_clustering"],
                    "roles": {"x": "num", "y": "num"},
                })
            load.assert_not_called()

    def test_unsupervised_api_rejects_pairwise_work_before_estimator_loading(self):
        client = app.test_client()
        csv = "x,y\n" + "".join(f"{index},{index % 7}\n" for index in range(30))
        uploaded = client.post(
            "/api/paradigms/unsupervised/datasets",
            data={"dataset": (io.BytesIO(csv.encode()), "pairwise.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.get_json())
        dataset_id = uploaded.get_json()["dataset_id"]
        try:
            with patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_WORK", 1), \
                 patch("core.unsupervised.load_algorithm") as load:
                response = client.post("/api/unsupervised", json={
                    "dataset_id": dataset_id,
                    "config": {
                        "learning_paradigm": "unsupervised", "task_type": "clustering",
                        "algorithms": ["spectral_clustering"], "roles": {"x": "num", "y": "num"},
                    },
                })
                self.assertEqual(response.status_code, 400, response.get_json())
                self.assertIn("operation safety limit", response.get_json()["error"])
                load.assert_not_called()
        finally:
            dataset_store.remove_dataset(dataset_id)

    def test_semi_supervised_work_rejection_precedes_estimator_loading(self):
        frame = pd.DataFrame({
            "x": np.arange(30, dtype=float),
            "y": np.arange(30, dtype=float) % 5,
            "target": ["a", "b"] * 15,
        })
        with patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_WORK", 1), \
             patch("core.semi_supervised.load_algorithm") as load:
            with self.assertRaisesRegex(ValueError, "operation safety limit"):
                run_semi_supervised(frame, {
                    "algorithms": ["label_propagation"],
                    "roles": {"x": "num", "y": "num", "target": "target_clf"},
                })
            load.assert_not_called()

    def test_self_supervised_work_rejection_precedes_algorithm_loading(self):
        frame = pd.DataFrame({"x": np.arange(30, dtype=float), "y": np.arange(30, dtype=float) % 5})
        with patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_WORK", 1), \
             patch("core.self_supervised.load_algorithm") as load:
            with self.assertRaisesRegex(ValueError, "operation safety limit"):
                run_self_supervised(frame, {
                    "algorithms": ["linear_autoencoder"], "feature_columns": ["x", "y"],
                    "algorithm_params": {"linear_autoencoder": {"epochs": 50}},
                })
            load.assert_not_called()

    def test_unsupervised_preprocessing_is_reused_for_same_mode(self):
        frame = pd.DataFrame({"x": np.arange(24, dtype=float), "y": np.arange(24, dtype=float) % 4})
        from core import unsupervised

        with patch("core.unsupervised._matrix", wraps=unsupervised._matrix) as matrix:
            result = run_unsupervised(frame, {
                "task_type": "clustering", "algorithms": ["kmeans", "minibatch_kmeans"],
                "roles": {"x": "num", "y": "num"},
                "algorithm_params": {"kmeans": {"n_clusters": 2}, "minibatch_kmeans": {"n_clusters": 2}},
            })
        self.assertTrue(all(model["status"] == "success" for model in result["models"]))
        self.assertEqual(matrix.call_count, 1)


if __name__ == "__main__":
    unittest.main()
