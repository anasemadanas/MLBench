import importlib.util
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from app import app
from core.common.optimization import validate_non_supervised_resource_work
from core.discovery import discover, load_algorithm
from core.parameter_validation import validate_algorithm_parameters
from core.unsupervised import run_unsupervised


OPTIONAL_ANOMALY_BACKENDS = {
    "pyod_hbos", "pyod_ecod", "pyod_cblof", "pyod_abod",
    "pyod_loda", "pyod_knn", "pyod_pca", "pyod_inne",
}


class OptionalAnomalyRegistryTests(unittest.TestCase):
    def test_optional_ids_and_provenance_are_registered_without_importing_pyod(self):
        catalog = discover(refresh=True)
        by_id = {item["id"]: item for item in catalog["algorithms"]}
        self.assertEqual(len(by_id), 139)
        self.assertEqual(catalog["diagnostics"], [])
        self.assertEqual(OPTIONAL_ANOMALY_BACKENDS & by_id.keys(), OPTIONAL_ANOMALY_BACKENDS)
        for algorithm_id in OPTIONAL_ANOMALY_BACKENDS:
            item = by_id[algorithm_id]
            self.assertEqual(item["implementation_status"], "implemented")
            self.assertEqual(item["implementation_metadata"]["library"], "PyOD")
            self.assertIn("pyod.models.", item["implementation_metadata"]["implementation_id"])
            self.assertEqual(item["availability"] == "available", importlib.util.find_spec("pyod") is not None)
            if item["availability"] == "unavailable":
                with self.assertRaisesRegex(ValueError, "requirements-pyod.txt"):
                    load_algorithm(algorithm_id)

    def test_core_starts_and_existing_anomaly_algorithm_runs(self):
        response = app.test_client().post("/api/unsupervised", json={
            "data": {"x": [-2, -1, 0, 1, 2, 3, 4, 5], "y": [0, 1, 0, 1, 0, 1, 0, 1]},
            "config": {"learning_paradigm": "unsupervised", "task_type": "anomaly_detection",
                       "roles": {"x": "num", "y": "num"}, "algorithms": ["isolation_forest"],
                       "algorithm_params": {"isolation_forest": {"n_estimators": 10}}, "random_state": 3},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["models"][0]["status"], "success")


@unittest.skipUnless(importlib.util.find_spec("pyod") is not None, "PyOD optional wheel is absent")
class OptionalAnomalyRuntimeTests(unittest.TestCase):
    @staticmethod
    def fixture():
        rng = np.random.default_rng(202)
        normal = rng.normal(0, 0.7, size=(90, 4))
        anomalous = rng.normal(5, 0.25, size=(10, 4))
        matrix = np.vstack((normal, anomalous))
        labels = np.r_[np.zeros(len(normal), dtype=int), np.ones(len(anomalous), dtype=int)]
        return matrix, labels

    def test_native_estimators_clone_and_preserve_score_threshold_conventions(self):
        matrix, _ = self.fixture()
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        for algorithm_id in sorted(OPTIONAL_ANOMALY_BACKENDS):
            with self.subTest(algorithm_id=algorithm_id):
                metadata, module = load_algorithm(algorithm_id)
                params = dict(metadata["default_parameters"])
                if algorithm_id == "pyod_abod":
                    params["n_neighbors"] = 6
                estimator = module.create_estimator(params)
                self.assertEqual(clone(estimator).detector_id, estimator.detector_id)
                labels = estimator.fit_predict(matrix)
                self.assertEqual(labels.shape, (len(matrix),))
                self.assertEqual(estimator.training_anomaly_scores_.shape, (len(matrix),))
                self.assertTrue(np.isfinite(estimator.training_anomaly_scores_).all())
                np.testing.assert_array_equal(labels, np.where(estimator.training_anomaly_scores_ > estimator.threshold_, -1, 1))

    def test_api_executes_all_eight_with_aligned_truth_metrics_and_unique_configs(self):
        matrix, truth = self.fixture()
        columns = {f"x{index}": matrix[:, index].tolist() for index in range(matrix.shape[1])}
        columns["reference"] = truth.tolist()
        response = app.test_client().post("/api/unsupervised", json={
            "data": columns,
            "config": {"learning_paradigm": "unsupervised", "task_type": "anomaly_detection",
                       "roles": {**{f"x{index}": "num" for index in range(matrix.shape[1])}, "reference": "ignore"},
                       "reference_column": "reference", "algorithms": sorted(OPTIONAL_ANOMALY_BACKENDS),
                       "algorithm_instances": [{"instance_id": "cfg_ecod_second", "algorithm_id": "pyod_ecod",
                                                "parameters": {"contamination": 0.2}, "label": "ECOD second"}],
                       "random_state": 19},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(len(models), 9)
        self.assertTrue(all(item["status"] == "success" for item in models), models)
        self.assertEqual(len({item["configuration_instance_id"] for item in models}), 9)
        for item in models:
            details = item["details"]
            self.assertEqual(len(details["labels"]), len(matrix))
            self.assertEqual(len(details["anomaly_scores"]), len(matrix))
            self.assertEqual(details["anomaly_score_convention"], "higher_is_more_anomalous")
            self.assertTrue(np.isfinite(item["metrics"]["roc_auc"]))
            self.assertIn("average_precision", item["metrics"])
            self.assertEqual(item["metrics"]["reference_anomaly_label"], 1)
            threshold = details["anomaly_score_threshold"]
            self.assertTrue(np.isfinite(threshold))
            np.testing.assert_array_equal(np.asarray(details["anomaly_scores"]) > threshold,
                                          np.asarray(details["labels"]) == -1)
            np.testing.assert_allclose(item["metrics"]["roc_auc"], roc_auc_score(truth, details["anomaly_scores"]))
            np.testing.assert_allclose(item["metrics"]["average_precision"],
                                       average_precision_score(truth, details["anomaly_scores"]))

    def test_invalid_contamination_is_rejected_by_native_parameter_validation(self):
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        for algorithm_id in OPTIONAL_ANOMALY_BACKENDS:
            with self.subTest(algorithm_id=algorithm_id):
                with self.assertRaisesRegex(ValueError, "contamination"):
                    validate_algorithm_parameters(catalog[algorithm_id], {"contamination": 0.75},
                                                  {"samples": 100, "features": 4})

    def test_resource_guard_sums_configuration_work_and_rejects_before_fit(self):
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        metadata = {instance: catalog[algorithm] for instance, algorithm in (("a", "pyod_abod"), ("b", "pyod_knn"))}
        with self.assertRaisesRegex(ValueError, "safety limit"):
            validate_non_supervised_resource_work(["a", "b"], metadata, {}, 10_000, 100, "anomaly_detection")

    def test_single_class_reference_keeps_external_auc_undefined(self):
        matrix, _ = self.fixture()
        result = run_unsupervised(pd.DataFrame({"x": matrix[:, 0], "y": matrix[:, 1], "truth": 0}), {
            "task_type": "anomaly_detection", "roles": {"x": "num", "y": "num", "truth": "ignore"},
            "reference_column": "truth", "algorithms": ["pyod_ecod"], "random_state": 2,
        })
        metrics = result["models"][0]["metrics"]
        self.assertNotIn("roc_auc", metrics)
        self.assertNotIn("average_precision", metrics)

