import importlib.util
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from core.discovery import discover, load_algorithm
from core.common.optimization import validate_non_supervised_resource_work
from core.unsupervised import run_unsupervised
from app import app
from core.parameter_validation import validate_algorithm_parameters


OPTIONAL_CLUSTERING_BACKENDS = {
    "fuzzy_cmeans": "skfuzzy",
    "hdbscan_external": "hdbscan",
    "pyclustering_cure": "pyclustering",
    "pyclustering_rock": "pyclustering",
    "pyclustering_bang": "pyclustering",
}


class OptionalClusteringRegistryTests(unittest.TestCase):
    def test_optional_backends_are_registered_with_actionable_availability(self):
        catalog = discover(refresh=True)
        by_id = {item["id"]: item for item in catalog["algorithms"]}
        self.assertEqual(len(by_id), 139)
        self.assertEqual(catalog["diagnostics"], [])
        for algorithm_id, dependency in OPTIONAL_CLUSTERING_BACKENDS.items():
            item = by_id[algorithm_id]
            self.assertEqual(item["implementation_status"], "implemented")
            self.assertEqual(item["availability"] == "available", importlib.util.find_spec(dependency) is not None)
            if item["availability"] == "unavailable":
                with self.assertRaisesRegex(ValueError, "requirements-"):
                    load_algorithm(algorithm_id)

    def test_application_starts_and_existing_clustering_runs_without_optional_backends(self):
        client = app.test_client()
        catalog = client.get("/api/algorithms")
        self.assertEqual(catalog.status_code, 200)
        values = np.vstack((np.arange(24).reshape(12, 2), np.arange(24, 48).reshape(12, 2))).tolist()
        response = client.post("/api/unsupervised", json={
            "data": {"x": [row[0] for row in values], "y": [row[1] for row in values]},
            "config": {"learning_paradigm": "unsupervised", "task_type": "clustering", "roles": {"x": "num", "y": "num"},
                       "algorithms": ["kmeans"],
                       "algorithm_params": {"kmeans": {"n_clusters": 2, "n_init": 1}},
                       "random_state": 7},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["models"][0]["status"], "success")


@unittest.skipUnless(all(importlib.util.find_spec(name) is not None for name in OPTIONAL_CLUSTERING_BACKENDS.values()),
                     "Optional clustering backend packages are absent")
class OptionalClusteringRuntimeTests(unittest.TestCase):
    @staticmethod
    def data():
        rng = np.random.default_rng(51)
        left = rng.normal(loc=(-3.0, -3.0), scale=0.2, size=(24, 2))
        right = rng.normal(loc=(3.0, 3.0), scale=0.2, size=(24, 2))
        return np.vstack((left, right))

    def test_fuzzy_memberships_partition_coefficient_and_prediction(self):
        metadata, module = load_algorithm("fuzzy_cmeans")
        params = {"n_clusters": 2, "max_iter": 100, "random_state": 9}
        estimator = module.create_estimator(params).fit(self.data())
        self.assertEqual(clone(estimator).n_clusters, 2)
        self.assertEqual(estimator.membership_.shape, (48, 2))
        self.assertTrue(np.isfinite(estimator.membership_).all())
        self.assertTrue(np.all((estimator.membership_ >= 0.0) & (estimator.membership_ <= 1.0)))
        np.testing.assert_allclose(estimator.membership_.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(estimator.labels_, estimator.membership_.argmax(axis=1))
        expected_fpc = np.square(estimator.membership_).sum() / len(estimator.membership_)
        self.assertAlmostEqual(estimator.fuzzy_partition_coefficient_, expected_fpc, places=6)
        self.assertEqual(estimator.predict(self.data()).shape, (48,))

    def test_all_native_adapters_return_sample_aligned_labels(self):
        configs = {
            "hdbscan_external": {"min_cluster_size": 5, "min_samples": 4},
            "pyclustering_cure": {"n_clusters": 2, "n_represent_points": 3},
            "pyclustering_rock": {"n_clusters": 2, "eps": 0.7},
            "pyclustering_bang": {"levels": 3},
        }
        for algorithm_id, params in configs.items():
            with self.subTest(algorithm_id=algorithm_id):
                _, module = load_algorithm(algorithm_id)
                estimator = module.create_estimator(params)
                cloned = clone(estimator)
                for parameter in params:
                    self.assertEqual(cloned.get_params()[parameter], estimator.get_params()[parameter])
                labels = estimator.fit_predict(self.data())
                self.assertEqual(labels.shape, (48,))
                self.assertGreaterEqual(len(np.unique(labels[labels >= 0])), 1)
                if algorithm_id == "hdbscan_external":
                    self.assertEqual(estimator.probabilities_.shape, (48,))
                    self.assertGreaterEqual(len(estimator.cluster_persistence_), 1)

    def test_unsupervised_api_reports_fuzzy_metrics_and_bounded_memberships(self):
        frame = pd.DataFrame(self.data(), columns=["x", "y"])
        result = run_unsupervised(frame, {
            "task_type": "clustering", "algorithms": ["fuzzy_cmeans"],
            "algorithm_params": {"fuzzy_cmeans": {"n_clusters": 2, "max_iter": 80}},
            "roles": {"x": "num", "y": "num"}, "random_state": 7,
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success")
        self.assertIn("fuzzy_partition_coefficient", model["metrics"])
        self.assertIn("fuzzy_cmeans_objective", model["metrics"])
        self.assertEqual(model["details"]["fuzzy_memberships"]["semantics"],
                         "fuzzy membership weights; not calibrated classification probabilities")

    def test_unsupervised_api_bounds_external_hdbscan_strengths_and_keeps_persistence(self):
        frame = pd.DataFrame(self.data(), columns=["x", "y"])
        result = run_unsupervised(frame, {
            "task_type": "clustering", "algorithms": ["hdbscan_external"],
            "algorithm_params": {"hdbscan_external": {"min_cluster_size": 5, "min_samples": 4}},
            "roles": {"x": "num", "y": "num"},
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success")
        strength = model["details"]["cluster_membership_strengths"]
        self.assertEqual(len(strength["values"]), 48)
        self.assertEqual(strength["sampled"], False)
        self.assertEqual(len(model["details"]["cluster_persistence"]), model["metrics"]["number_of_clusters"])

    def test_flask_api_executes_all_five_backends_and_independent_configuration(self):
        features = self.data()
        payload = {
            "data": {
                "x": features[:, 0].tolist(),
                "y": features[:, 1].tolist(),
                "reference": (["left"] * 24 + ["right"] * 24),
            },
            "config": {
                "learning_paradigm": "unsupervised",
                "task_type": "clustering",
                "roles": {"x": "num", "y": "num"},
                "reference_column": "reference",
                "algorithms": list(OPTIONAL_CLUSTERING_BACKENDS),
                "algorithm_params": {
                    "fuzzy_cmeans": {"n_clusters": 2, "max_iter": 80, "metric": "euclidean"},
                    "hdbscan_external": {"min_cluster_size": 5, "min_samples": 4},
                    "pyclustering_cure": {"n_clusters": 2, "n_represent_points": 3},
                    "pyclustering_rock": {"n_clusters": 2, "eps": 0.7},
                    "pyclustering_bang": {"levels": 3},
                },
                "algorithm_instances": [{
                    "instance_id": "cfg_fuzzy_three",
                    "algorithm_id": "fuzzy_cmeans",
                    "label": "Fuzzy C-Means 3 clusters",
                    "parameters": {"n_clusters": 3, "max_iter": 80},
                }],
                "random_state": 7,
            },
        }
        response = app.test_client().post("/api/unsupervised", json=payload)
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(len(models), 6)
        self.assertEqual({model["algorithm_id"] for model in models}, set(OPTIONAL_CLUSTERING_BACKENDS))
        self.assertTrue(all(model["status"] == "success" for model in models), models)
        self.assertEqual(models[0]["configuration_instance_id"], "fuzzy_cmeans")
        self.assertEqual(models[5]["configuration_instance_id"], "cfg_fuzzy_three")
        for model in models:
            labels = model["details"]["labels"]
            self.assertEqual(len(labels), len(features))
            self.assertIn("adjusted_rand_index", model["metrics"])
            if model["metrics"]["silhouette_score"] is not None:
                self.assertIn("not the estimator's native clustering objective",
                              model["metrics"]["internal_metric_interpretation"])
        fuzzy = models[0]
        memberships = np.asarray(fuzzy["details"]["fuzzy_memberships"]["values"])
        self.assertTrue(np.isfinite(memberships).all())
        self.assertTrue(np.all((memberships >= 0.0) & (memberships <= 1.0)))
        np.testing.assert_allclose(memberships.sum(axis=1), 1.0, atol=1e-6)
        labels = np.asarray(fuzzy["details"]["fuzzy_memberships"]["max_membership_hard_labels"])
        np.testing.assert_array_equal(labels, memberships.argmax(axis=1))
        self.assertEqual(fuzzy["configuration"]["algorithm_params"]["metric"], "euclidean")

    def test_fuzzy_rejects_non_euclidean_metric_and_reference_is_excluded_from_matrix(self):
        metadata, _ = load_algorithm("fuzzy_cmeans")
        with self.assertRaisesRegex(ValueError, "metric"):
            validate_algorithm_parameters(
                metadata, {"n_clusters": 2, "metric": "cosine"}, {"samples": 48, "features": 2}
            )
        from core.unsupervised import _matrix
        first = pd.DataFrame({"x": self.data()[:, 0], "y": self.data()[:, 1],
                              "reference": ["a"] * 24 + ["b"] * 24})
        second = first.copy()
        second["reference"] = list(reversed(second["reference"].tolist()))
        config = {"roles": {"x": "num", "y": "num"}, "reference_column": "reference"}
        np.testing.assert_allclose(np.asarray(_matrix(first, config)), np.asarray(_matrix(second, config)))

    def test_workload_guard_rejects_large_fuzzy_work_before_fit(self):
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        with self.assertRaisesRegex(ValueError, "resource|limit|exceed|memory|workload"):
            validate_non_supervised_resource_work(
                ["fuzzy_cmeans"], catalog, {"fuzzy_cmeans": {"n_clusters": 100, "max_iter": 1000}},
                rows=100_000, features=100,
            )

    def test_hdbscan_single_cluster_and_all_noise_metrics_are_undefined_not_fabricated(self):
        cases = (
            (np.random.default_rng(0).uniform(0.0, 1.0, size=(100, 2)),
             {"min_cluster_size": 20, "min_samples": 15}, 0, 100),
            (np.random.default_rng(4).normal(0.0, 0.05, size=(60, 2)),
             {"min_cluster_size": 5, "min_samples": 4, "allow_single_cluster": True}, 1, None),
        )
        for values, parameters, expected_clusters, expected_noise in cases:
            frame = pd.DataFrame(values, columns=["x", "y"])
            result = run_unsupervised(frame, {
                "task_type": "clustering", "algorithms": ["hdbscan_external"],
                "algorithm_params": {"hdbscan_external": parameters},
                "roles": {"x": "num", "y": "num"},
            })
            model = result["models"][0]
            self.assertEqual(model["status"], "success")
            self.assertEqual(model["metrics"]["number_of_clusters"], expected_clusters)
            if expected_noise is not None:
                self.assertEqual(model["metrics"]["noise_points"], expected_noise)
            self.assertIsNone(model["metrics"]["silhouette_score"])
            self.assertIsNone(model["metrics"]["davies_bouldin_index"])
            self.assertIsNone(model["metrics"]["calinski_harabasz_index"])

    def test_resource_guard_aggregates_independent_configurations_and_iterations(self):
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        metadata = {}
        overrides = {}
        instances = []
        for index in range(30):
            instance_id = f"cfg_fuzzy_{index:02d}"
            metadata[instance_id] = catalog["fuzzy_cmeans"]
            overrides[instance_id] = {"n_clusters": 2, "max_iter": 1000}
            instances.append(instance_id)
        with self.assertRaisesRegex(ValueError, "estimated at|safety limit"):
            validate_non_supervised_resource_work(instances, metadata, overrides, rows=5000, features=2,
                                                   task_type="clustering")
        estimator_metadata, _ = load_algorithm("fuzzy_cmeans")
        with self.assertRaisesRegex(ValueError, "max_iter"):
            validate_algorithm_parameters(
                estimator_metadata, {"n_clusters": 2, "max_iter": 1001},
                {"samples": 48, "features": 2},
            )

    def test_resource_guard_counts_repeated_gaussian_mixture_initialization(self):
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        metadata = catalog["gaussian_mixture"]
        with self.assertRaisesRegex(ValueError, "estimated at|safety limit"):
            validate_non_supervised_resource_work(
                ["gaussian_mixture"], {"gaussian_mixture": metadata},
                {"gaussian_mixture": {
                    "n_components": 5, "max_iter": 500, "n_init": 3,
                }},
                rows=1000, features=30, task_type="clustering",
            )


if __name__ == "__main__":
    unittest.main()
