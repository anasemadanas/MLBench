import io
import json
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import dataset_store
from app import app


ALGORITHMS = (
    "ransac_reg", "theil_sen_reg", "quantile_reg",
    "radius_neighbors_clf", "radius_neighbors_reg",
)
FIT_PATCHES = (
    "sklearn.linear_model.RANSACRegressor.fit",
    "sklearn.linear_model.TheilSenRegressor.fit",
    "sklearn.linear_model.QuantileRegressor.fit",
    "sklearn.neighbors.RadiusNeighborsClassifier.fit",
    "sklearn.neighbors.RadiusNeighborsRegressor.fit",
)


def regression_frame(rows=24):
    x = np.arange(rows, dtype=float)
    return pd.DataFrame({"signal": x, "target": 2 * x + 1})


def classification_frame(rows=24):
    x = np.arange(rows, dtype=float)
    return pd.DataFrame({"signal": x, "target": np.where(x % 2, "odd", "even")})


def config_for(algorithm_id, optimization=None):
    task = "classification" if algorithm_id == "radius_neighbors_clf" else "regression"
    target_role = "target_clf" if task == "classification" else "target_reg"
    options = {
        "ransac_reg": {"max_trials": 2},
        "theil_sen_reg": {"max_subpopulation": 2, "max_iter": 2},
        "quantile_reg": {},
        "radius_neighbors_clf": {"radius": 100.0},
        "radius_neighbors_reg": {"radius": 100.0},
    }
    config = {
        "task": task, "roles": {"signal": "num", "target": target_role},
        "algorithms": [algorithm_id], "algorithm_params": {algorithm_id: options[algorithm_id]},
        "evaluation_method": "kfold", "n_splits": 2, "random_state": 3,
    }
    if optimization:
        config["optimization"] = optimization
    return config


class ResourceGuardIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.frame = regression_frame()
        self.patches = [patch(target) for target in FIT_PATCHES]
        self.fit_mocks = [item.start() for item in self.patches]
        for item in self.patches:
            self.addCleanup(item.stop)

    def upload(self, client=None, frame=None):
        client = client or self.client
        frame = frame if frame is not None else self.frame
        headers = {}
        if client is not self.client:
            headers["X-CSRF-Token"] = next(
                cookie.value for cookie in client._cookies.values() if cookie.key == "mlbench_csrf"
            )
        response = client.post("/api/preview", data={
            "paradigm": "supervised",
            "dataset": (io.BytesIO(frame.to_csv(index=False).encode()), "guard.csv"),
        }, content_type="multipart/form-data", headers=headers)
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        dataset_id = response.json["dataset_id"]
        self.addCleanup(dataset_store.remove_dataset, dataset_id)
        return dataset_id

    def assert_no_fits(self):
        for estimator_fit in self.fit_mocks:
            estimator_fit.assert_not_called()

    def test_synchronous_benchmark_rejects_all_specialized_estimators_before_fit(self):
        with patch("core.common.optimization.MAX_ROBUST_REGRESSION_WORK", 1), \
             patch("core.common.optimization.MAX_RADIUS_NEIGHBOR_WORK", 1):
            for algorithm_id in ALGORITHMS:
                frame = classification_frame() if algorithm_id == "radius_neighbors_clf" else self.frame
                response = self.client.post("/api/benchmark", data={
                    "dataset": (io.BytesIO(frame.to_csv(index=False).encode()), "guard.csv"),
                    "config": json.dumps(config_for(algorithm_id)),
                }, content_type="multipart/form-data")
                self.assertEqual(response.status_code, 400, f"{algorithm_id}: {response.json}")
                self.assertIn("safety limit", response.json["error"])
        self.assert_no_fits()

    def test_search_candidate_resource_extremes_are_checked_before_fit(self):
        search_frame = regression_frame(4)
        classification_search_frame = classification_frame(4)
        grids = {
            "ransac_reg": {"max_trials": [1000]},
            "theil_sen_reg": {"max_iter": [1000]},
            "quantile_reg": {"alpha": [0.1, 1.0]},
            "radius_neighbors_clf": {"radius": [10.0, 100.0]},
            "radius_neighbors_reg": {"radius": [10.0, 100.0]},
        }
        with patch("core.common.optimization.MAX_ROBUST_REGRESSION_WORK", 5000), \
             patch("core.common.optimization.MAX_RADIUS_NEIGHBOR_WORK", 50):
            for algorithm_id in ALGORITHMS:
                optimization = {"method": "grid_search", "cv": 2, "n_iter": 2,
                                "parameter_spaces": {algorithm_id: grids[algorithm_id]}}
                frame = classification_search_frame if algorithm_id == "radius_neighbors_clf" else search_frame
                response = self.client.post("/api/benchmark", data={
                    "dataset": (io.BytesIO(frame.to_csv(index=False).encode()), "search-guard.csv"),
                    "config": json.dumps(config_for(algorithm_id, optimization)),
                }, content_type="multipart/form-data")
                self.assertEqual(response.status_code, 400, f"{algorithm_id}: {response.json}")
                self.assertIn("safety limit", response.json["error"])
        self.assert_no_fits()

    def test_background_job_rejects_all_specialized_estimators_before_fit(self):
        with patch("core.common.optimization.MAX_ROBUST_REGRESSION_WORK", 1), \
             patch("core.common.optimization.MAX_RADIUS_NEIGHBOR_WORK", 1):
            for algorithm_id in ALGORITHMS:
                frame = classification_frame() if algorithm_id == "radius_neighbors_clf" else self.frame
                dataset_id = self.upload(frame=frame)
                submitted = self.client.post("/api/jobs", json={
                    "operation": "supervised", "payload": {
                        "dataset_id": dataset_id, "config": config_for(algorithm_id),
                    },
                })
                self.assertEqual(submitted.status_code, 202, submitted.get_data(as_text=True))
                job_id = submitted.json["job"]["job_id"]
                deadline = time.time() + 5
                while time.time() < deadline:
                    state = self.client.get(f"/api/jobs/{job_id}?include_result=1").json["job"]
                    if state["status"] in {"failed", "completed", "cancelled"}:
                        break
                    time.sleep(0.01)
                self.assertEqual(state["status"], "failed", f"{algorithm_id}: {state}")
                self.assertIn("safety limit", state["error"])
        self.assert_no_fits()

    def test_final_model_training_rejects_all_specialized_estimators_before_fit(self):
        with patch("core.common.optimization.MAX_ROBUST_REGRESSION_WORK", 1), \
             patch("core.common.optimization.MAX_RADIUS_NEIGHBOR_WORK", 1):
            for algorithm_id in ALGORITHMS:
                frame = classification_frame() if algorithm_id == "radius_neighbors_clf" else self.frame
                dataset_id = self.upload(frame=frame)
                response = self.client.post("/api/models/train-final", json={
                    "algorithm_id": algorithm_id, "dataset_id": dataset_id,
                    "config": config_for(algorithm_id), "name": f"guard {algorithm_id}",
                })
                self.assertEqual(response.status_code, 400, f"{algorithm_id}: {response.json}")
                self.assertIn("safety limit", response.json["error"])
        self.assert_no_fits()

    def test_guest_and_registered_user_receive_identical_guard_rejection(self):
        import tempfile
        from pathlib import Path
        import auth_store

        with tempfile.TemporaryDirectory() as temp_dir, \
             patch.object(auth_store, "DB_PATH", Path(temp_dir) / "accounts.sqlite3"), \
             patch("core.common.optimization.MAX_ROBUST_REGRESSION_WORK", 1):
            auth_store.initialize()
            account = app.test_client()
            account.get("/account.html").close()
            csrf = next(cookie.value for cookie in account._cookies.values() if cookie.key == "mlbench_csrf")
            registered = account.post("/api/auth/register", json={"username": "guard-user", "password": "long-secret-123"}, headers={"X-CSRF-Token": csrf})
            self.assertEqual(registered.status_code, 201, registered.get_data(as_text=True))
            guest_dataset = self.upload(self.client)
            account_dataset = self.upload(account)
            responses = []
            for client, dataset_id in ((self.client, guest_dataset), (account, account_dataset)):
                headers = {} if client is self.client else {
                    "X-CSRF-Token": next(cookie.value for cookie in client._cookies.values() if cookie.key == "mlbench_csrf")
                }
                result = client.post("/api/models/train-final", json={
                    "algorithm_id": "ransac_reg", "dataset_id": dataset_id,
                    "config": config_for("ransac_reg"), "name": "guard parity",
                }, headers=headers)
                responses.append((result.status_code, result.json.get("error")))
            self.assertEqual(responses[0], responses[1])
            self.assertEqual(responses[0][0], 400)
        self.assert_no_fits()


if __name__ == "__main__":
    unittest.main()

