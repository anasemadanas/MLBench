import unittest
import io
import json
import math
import numpy as np
import pandas as pd
from sklearn.base import clone

from core.discovery import discover
from core.execution.supervised_factory import create_builtin_model
from core.parameter_validation import (
    validate_algorithm_parameters,
    validate_parameter_grid,
    validate_target_parameter_constraints,
)
from core.common.optimization import make_search, validate_specialized_estimator_work
from core.model_management import _json_parameters
from app import app
import dataset_store


class Expansion04BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = {item["id"]: item for item in discover(refresh=True)["algorithms"]}

    def test_nullable_native_defaults_and_construction(self):
        expected = {
            "extra_tree_clf": {"max_depth": None},
            "extra_tree_reg": {"max_depth": None},
            "ransac_reg": {"min_samples": None},
            "theil_sen_reg": {"n_subsamples": None},
        }
        for algorithm_id, checks in expected.items():
            metadata = self.catalog[algorithm_id]
            estimator, _ = create_builtin_model(algorithm_id, metadata["task_type"])
            parameters = dict(metadata["default_parameters"])
            normalized = validate_algorithm_parameters(metadata, parameters)
            for name, value in checks.items():
                self.assertIs(getattr(estimator, name), value, algorithm_id)
                self.assertIs(normalized[name], value, algorithm_id)

    def test_ransac_infinite_defaults_are_json_safe_and_restore_from_legacy_config(self):
        metadata = self.catalog["ransac_reg"]
        json.dumps(metadata, allow_nan=False)
        estimator, _ = create_builtin_model("ransac_reg", "regression")
        native = estimator.get_params(deep=False)
        for name in ("max_skips", "stop_n_inliers", "stop_score"):
            self.assertTrue(math.isinf(native[name]), name)
        safe_parameters = _json_parameters(native)
        self.assertEqual({name: safe_parameters[name] for name in ("max_skips", "stop_n_inliers", "stop_score")},
                         {"max_skips": "Infinity", "stop_n_inliers": "Infinity", "stop_score": "Infinity"})
        json.dumps(safe_parameters, allow_nan=False)

        legacy = {"task": "regression", "algorithms": ["ransac_reg"],
                  "algorithm_params": {"ransac_reg": {"max_trials": 37}}}
        client = app.test_client()
        exported = client.post("/api/paradigms/supervised/export", json={"kind": "config", "payload": legacy})
        self.assertEqual(exported.status_code, 200, exported.get_data(as_text=True))
        serialized = exported.get_data(as_text=True)
        self.assertNotRegex(serialized, r"(?<![A-Za-z])(?:Infinity|NaN)(?![A-Za-z])")
        restored_response = client.post("/api/paradigms/supervised/validate-import", json={
            "kind": "config", "payload": json.loads(serialized),
        })
        self.assertEqual(restored_response.status_code, 200, restored_response.get_data(as_text=True))
        restored = restored_response.json["payload"]
        parameters = validate_algorithm_parameters(metadata, restored["algorithm_params"]["ransac_reg"])
        rebuilt, _ = create_builtin_model("ransac_reg", "regression", parameters)
        self.assertEqual(rebuilt.max_trials, 37)
        self.assertTrue(math.isinf(rebuilt.max_skips))
        candidates = validate_parameter_grid(metadata, {"max_trials": [37, 41]}, {"training_samples": 24})
        self.assertEqual(candidates, 2)
        grid = {"max_trials": [37, 41]}
        search = make_search({"method": "grid_search"}, rebuilt, grid, 2, 42, "r2")
        cloned = clone(search.estimator)
        self.assertEqual(search.param_grid, {"max_trials": [37, 41]})
        self.assertEqual(cloned.max_trials, 37)
        self.assertTrue(math.isinf(cloned.max_skips))

        for invalid in (
            {"max_trials": "Infinity"},
            {"max_trials": float("inf")},
            {"min_samples": {"__mlbench_numeric_mode__": "native", "value": "Infinity"}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_algorithm_parameters(metadata, invalid, {"training_samples": 24})

    def test_glm_target_domains(self):
        cases = [
            ("poisson_reg", {}, [0.0, 1.0, 3.0], [-1.0, 1.0]),
            ("gamma_reg", {}, [0.1, 1.0, 3.0], [0.0, -1.0, 1.0]),
            ("tweedie_reg", {"power": 1.5}, [0.0, 1.0, 3.0], [-1.0, 1.0]),
            ("tweedie_reg", {"power": 2.0}, [0.1, 1.0, 3.0], [0.0, -1.0, 1.0]),
        ]
        for algorithm_id, parameters, accepted, rejected in cases:
            metadata = self.catalog[algorithm_id]
            validate_target_parameter_constraints(metadata, parameters, accepted)
            with self.assertRaises(ValueError):
                validate_target_parameter_constraints(metadata, parameters, rejected)

    def test_radius_classifier_native_no_neighbor_contract(self):
        estimator, _ = create_builtin_model("radius_neighbors_clf", "classification")
        estimator.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array(["a", "a", "b", "b"]))
        with self.assertRaises(ValueError):
            estimator.predict(np.array([[1000.0]]))

    def test_specialized_work_guards_accept_small_and_reject_large_requests(self):
        algorithms = ["ransac_reg", "theil_sen_reg", "quantile_reg",
                      "radius_neighbors_clf", "radius_neighbors_reg"]
        params = {"ransac_reg": {"max_trials": 2}, "theil_sen_reg": {"max_subpopulation": 8, "max_iter": 2},
                  "quantile_reg": {"max_iter": 2}}
        validate_specialized_estimator_work(algorithms, params, 20, 2, 2)
        for algorithm_id in algorithms:
            with self.subTest(algorithm=algorithm_id):
                with self.assertRaises(ValueError):
                    validate_specialized_estimator_work([algorithm_id], {algorithm_id: {"max_trials": 1000, "max_iter": 10000, "max_subpopulation": 10000}}, 5000, 100, 10,
                                                        {"method": "grid_search", "cv": 5, "parameter_spaces": {algorithm_id: {"alpha": [0.1] * 20}}})

    def test_tweedie_search_candidates_are_checked_before_fit_without_mutating_target(self):
        frame = pd.DataFrame({"x": np.arange(24, dtype=float), "y": np.r_[0.0, np.linspace(0.1, 2.0, 23)]})
        original = frame["y"].copy()
        client = app.test_client()
        upload = client.post("/api/preview", data={"dataset": (io.BytesIO(frame.to_csv(index=False).encode()), "tweedie-domain.csv")}, content_type="multipart/form-data")
        self.assertEqual(upload.status_code, 200, upload.get_data(as_text=True))
        dataset_id = upload.json["dataset_id"]
        try:
            base = {"task": "regression", "roles": {"x": "num", "y": "target_reg"}, "algorithms": ["tweedie_reg"],
                    "evaluation_method": "kfold", "n_splits": 2, "random_state": 42}
            valid = {**base, "optimization": {"method": "grid_search", "cv": 2,
                     "parameter_spaces": {"tweedie_reg": {"power": [0.0, 1.5]}}}}
            good = client.post("/api/benchmark", data={"dataset_id": dataset_id, "config": json.dumps(valid)}, content_type="multipart/form-data")
            self.assertEqual(good.status_code, 200, good.get_data(as_text=True))
            self.assertEqual(good.json["models"][0]["status"], "success")
            invalid = {**base, "optimization": {"method": "grid_search", "cv": 2,
                        "parameter_spaces": {"tweedie_reg": {"power": [0.0, 2.0]}}}}
            bad = client.post("/api/benchmark", data={"dataset_id": dataset_id, "config": json.dumps(invalid)}, content_type="multipart/form-data")
            self.assertEqual(bad.status_code, 200, bad.get_data(as_text=True))
            failed_model = bad.json["models"][0]
            self.assertEqual(failed_model["status"], "error")
            self.assertIn("strictly positive", failed_model["error"])
            pd.testing.assert_series_equal(frame["y"], original)
        finally:
            dataset_store.remove_dataset(dataset_id)


if __name__ == "__main__":
    unittest.main()
