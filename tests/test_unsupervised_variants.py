import io
import unittest

import numpy as np
from app import app
from core.discovery import discover, load_algorithm
from core.common.optimization import validate_non_supervised_resource_work
from core.parameter_validation import validate_algorithm_parameters


class NonSupervisedVariantAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        import dataset_store
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)

    def upload(self, paradigm, content):
        response = self.client.post(
            f"/api/paradigms/{paradigm}/datasets",
            data={"dataset": (io.BytesIO(content), f"{paradigm}.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        return dataset_id

    def test_native_non_supervised_options_match_installed_schemas(self):
        algorithms = {item["id"]: item for item in discover()["algorithms"]}
        self.assertEqual(algorithms["kmeans"]["parameter_schema"]["algorithm"]["options"], ["lloyd", "elkan"])
        self.assertIn("covariance_eigh", algorithms["pca"]["parameter_schema"]["svd_solver"]["options"])
        self.assertIn("init_params", algorithms["gaussian_mixture"]["parameter_schema"])
        self.assertIn("learning_rate", algorithms["tsne"]["parameter_schema"])
        self.assertEqual(algorithms["spectral_clustering"]["parameter_schema"]["eigen_solver"]["options"], ["arpack", "lobpcg"])

    def test_conditional_native_options_reject_before_estimator_construction(self):
        algorithms = {item["id"]: item for item in discover()["algorithms"]}
        with self.assertRaisesRegex(ValueError, "only valid when"):
            validate_algorithm_parameters(algorithms["agglomerative"], {"linkage": "ward", "metric": "manhattan"}, {"samples": 10, "features": 3})
        with self.assertRaisesRegex(ValueError, "not supported by kd_tree"):
            validate_algorithm_parameters(algorithms["optics"], {"algorithm": "kd_tree", "metric": "cosine"}, {"samples": 10, "features": 3})
        with self.assertRaisesRegex(ValueError, "n_components must be less than"):
            validate_algorithm_parameters(algorithms["pca"], {"svd_solver": "arpack", "n_components": 3}, {"samples": 12, "features": 3})

    def test_native_variant_values_reach_installed_estimators(self):
        _, kmeans_module = load_algorithm("kmeans")
        self.assertEqual(kmeans_module.create_estimator({"algorithm": "elkan"}).get_params()["algorithm"], "elkan")
        _, mixture_module = load_algorithm("gaussian_mixture")
        self.assertEqual(mixture_module.create_estimator({"init_params": "random_from_data"}).get_params()["init_params"], "random_from_data")
        _, pca_module = load_algorithm("pca")
        self.assertEqual(pca_module.create_estimator({"svd_solver": "covariance_eigh"}).get_params()["svd_solver"], "covariance_eigh")
        _, tsne_module = load_algorithm("tsne")
        self.assertEqual(tsne_module.create_estimator({"learning_rate": "500"}).get_params()["learning_rate"], 500.0)

    def test_backend_workload_guard_counts_all_configuration_instances(self):
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        validate_non_supervised_resource_work(
            ["nmf"], catalog, {"nmf": {"n_components": 2, "max_iter": 2000}},
            1500, 100, "dimensionality_reduction",
        )
        metadata = dict(catalog)
        params = {}
        keys = []
        for index in range(4):
            key = f"cfg_nmf{index:04d}"
            keys.append(key)
            metadata[key] = catalog["nmf"]
            params[key] = {"n_components": 2, "max_iter": 2000}
        with self.assertRaisesRegex(ValueError, "above the existing"):
            validate_non_supervised_resource_work(
                keys, metadata, params, 1500, 100, "dimensionality_reduction",
            )

    def test_unsupervised_api_runs_independent_clustering_variants(self):
        x = [0, .1, .2, .3, 10, 10.1, 10.2, 10.3, 0.2, 10.2]
        response = self.client.post("/api/unsupervised", json={
            "data": {"x": x, "y": [v * .5 for v in x]},
            "config": {"learning_paradigm": "unsupervised", "task_type": "clustering",
                "algorithms": ["kmeans"], "primary_algorithms": ["kmeans"],
                "algorithm_params": {"kmeans": {"n_clusters": 2, "algorithm": "lloyd"}},
                "algorithm_instances": [{"instance_id": "cfg_elkan01", "algorithm_id": "kmeans",
                    "label": "K-Means — Elkan", "parameters": {"n_clusters": 2, "algorithm": "elkan"}}],
                "roles": {"x": "num", "y": "num"}, "random_state": 7}})
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual([model["configuration_instance_id"] for model in models], ["kmeans", "cfg_elkan01"])
        self.assertEqual(models[1]["configuration_label"], "K-Means — Elkan")
        self.assertTrue(all(model["status"] == "success" for model in models), [model.get("error") for model in models])

    def test_dimensionality_reduction_api_passes_covariance_eigh(self):
        values = np.random.default_rng(4).normal(size=(18, 3)).tolist()
        response = self.client.post("/api/unsupervised", json={
            "data": {"a": [row[0] for row in values], "b": [row[1] for row in values], "c": [row[2] for row in values]},
            "config": {"learning_paradigm": "unsupervised", "task_type": "dimensionality_reduction",
                "algorithms": ["pca"], "algorithm_params": {"pca": {"svd_solver": "covariance_eigh", "n_components": 2}},
                "roles": {"a": "num", "b": "num", "c": "num"}, "random_state": 42}})
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["models"][0]["status"], "success")

    def test_anomaly_api_runs_multiple_kernel_configurations(self):
        values = np.random.default_rng(9).normal(size=(20, 2))
        response = self.client.post("/api/unsupervised", json={
            "data": {"a": values[:, 0].tolist(), "b": values[:, 1].tolist()},
            "config": {"learning_paradigm": "unsupervised", "task_type": "anomaly_detection",
                "algorithms": ["one_class_svm"], "primary_algorithms": ["one_class_svm"],
                "algorithm_instances": [{"instance_id": "cfg_linear1", "algorithm_id": "one_class_svm",
                    "label": "One-Class SVM — Linear", "parameters": {"kernel": "linear", "nu": .2}}],
                "roles": {"a": "num", "b": "num"}, "random_state": 42}})
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(len(models), 2)
        self.assertTrue(all(model["status"] == "success" for model in models), [model.get("error") for model in models])

    def test_semi_supervised_api_runs_two_kernel_instances(self):
        rows = 40
        x = np.arange(rows, dtype=float)
        labels = ["a" if value < 20 else "b" for value in x]
        response = self.client.post("/api/semi-supervised", json={
            "data": {"x": x.tolist(), "target": labels},
            "config": {"learning_paradigm": "semi_supervised", "task_type": "classification",
                "algorithms": ["label_propagation"], "primary_algorithms": [],
                "algorithm_instances": [
                    {"instance_id": "cfg_rbf0001", "algorithm_id": "label_propagation", "label": "Label Propagation — RBF", "parameters": {"kernel": "rbf"}},
                    {"instance_id": "cfg_knn0001", "algorithm_id": "label_propagation", "label": "Label Propagation — KNN", "parameters": {"kernel": "knn", "n_neighbors": 5}},
                ], "roles": {"x": "num", "target": "target_clf"}, "labeled_ratio": .5, "random_state": 4}})
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(len(models), 2)
        self.assertTrue(all(model["status"] == "success" for model in models), [model.get("error") for model in models])

    def test_self_supervised_api_counts_independent_instances(self):
        csv = b"x,y\n" + b"".join(f"{i},{i % 4}\n".encode() for i in range(20))
        dataset_id = self.upload("self_supervised", csv)
        response = self.client.post("/api/self-supervised", json={
            "pretraining_dataset_id": dataset_id,
            "config": {"learning_paradigm": "self_supervised", "task_type": "representation_learning",
                "algorithms": ["linear_autoencoder"], "primary_algorithms": ["linear_autoencoder"],
                "algorithm_params": {"linear_autoencoder": {"embedding_dim": 1, "epochs": 2}},
                "algorithm_instances": [{"instance_id": "cfg_ssl0001", "algorithm_id": "linear_autoencoder",
                    "label": "Autoencoder — short", "parameters": {"embedding_dim": 2, "epochs": 3}}],
                "feature_columns": ["x", "y"], "random_state": 5}})
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(len(models), 2)
        self.assertTrue(all(model["status"] == "success" for model in models), [model.get("error") for model in models])

    def test_reinforcement_api_counts_instance_in_step_budget_and_runs(self):
        response = self.client.post("/api/reinforcement", json={"config": {
            "learning_paradigm": "reinforcement", "task_type": "value_based",
            "algorithms": ["q_learning"], "primary_algorithms": ["q_learning"],
            "algorithm_instances": [{"instance_id": "cfg_rl00001", "algorithm_id": "q_learning",
                "label": "Q-Learning — Lower rate", "parameters": {"learning_rate": .05}}],
            "episodes": 3, "evaluation_episodes": 2, "max_steps_per_episode": 8,
            "environment": {"type": "GridWorld", "rows": 3, "columns": 3}, "random_state": 2}})
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(payload["estimated_agent_steps"], 80)
        self.assertEqual(len(payload["models"]), 2)
        self.assertTrue(all(model["status"] == "success" for model in payload["models"]))


if __name__ == "__main__":
    unittest.main()

