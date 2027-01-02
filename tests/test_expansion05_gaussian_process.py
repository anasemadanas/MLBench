import io
import inspect
import json
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.gaussian_process.kernels import Matern, RBF
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

import dataset_store
from app import app
from core.common.gaussian_process import (
    GaussianProcessClassifierAdapter,
    GaussianProcessRegressorAdapter,
    build_kernel,
    validate_gaussian_process_work,
)
from core.common.optimization import workload_configuration_digest
from core.common.optimization import validate_specialized_estimator_work
from core.discovery import discover


def frame(task, rows=24):
    x = np.linspace(-1, 1, rows)
    if task == "classification":
        return pd.DataFrame({"x": x, "z": x ** 2, "target": np.where(x > 0, "positive", "negative")})
    return pd.DataFrame({"x": x, "z": x ** 2, "target": 0.7 * x - 0.2 * x ** 2})


def configuration(algorithm_id, task, method="holdout", search=None):
    target_role = "target_clf" if task == "classification" else "target_reg"
    config = {
        "task": task, "roles": {"x": "num", "z": "num", "target": target_role},
        "algorithms": [algorithm_id], "evaluation_method": method,
        "n_splits": 2, "test_size": 0.25, "random_state": 17,
        "algorithm_params": {algorithm_id: {"optimizer": "none"}},
    }
    if search:
        config["optimization"] = search
    config["workload_confirmation"] = {
        "accepted": True, "estimated_fit_units": 100,
        "configuration_digest": workload_configuration_digest(config),
    }
    return config


class GaussianProcessExpansion05Tests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)

    def upload(self, task):
        response = self.client.post("/api/preview", data={
            "paradigm": "supervised",
            "dataset": (io.BytesIO(frame(task).to_csv(index=False).encode()), f"{task}.csv"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        dataset_id = response.json["dataset_id"]
        self.dataset_ids.append(dataset_id)
        return dataset_id

    def test_registry_native_signatures_kernels_and_parameter_validation(self):
        catalog = discover()
        self.assertEqual((len(catalog["algorithms"]), len([item for item in catalog["algorithms"] if not item.get("compatibility_alias_of")])), (123, 122))
        self.assertEqual(catalog["diagnostics"], [])
        by_id = {item["id"]: item for item in catalog["algorithms"]}
        clf = by_id["gaussian_process_clf"]
        reg = by_id["gaussian_process_reg"]
        self.assertEqual(clf["default_parameters"]["multi_class"], "one_vs_rest")
        self.assertEqual(reg["default_parameters"]["alpha"], 1e-10)
        self.assertEqual(inspect.signature(GaussianProcessClassifier).parameters["optimizer"].default, "fmin_l_bfgs_b")
        self.assertEqual(inspect.signature(GaussianProcessClassifier).parameters["multi_class"].default, "one_vs_rest")
        self.assertEqual(inspect.signature(GaussianProcessRegressor).parameters["alpha"].default, 1e-10)
        self.assertEqual(inspect.signature(GaussianProcessRegressor).parameters["normalize_y"].default, False)
        self.assertEqual(clf["cost_metadata"]["level"], "intrinsic")
        self.assertTrue(clf["cost_metadata"]["exclude_from_automatic_selection"])
        self.assertIsInstance(build_kernel("rbf", {"length_scale": 2.0}), RBF)
        self.assertIsInstance(build_kernel("matern", {"nu": 2.5}), Matern)
        for invalid in (
            ("rbf", {"length_scale": float("inf")}),
            ("rbf", {"length_scale_bounds": [1.0, float("nan")]}),
            ("matern", {"nu": 1.0}),
            ("native", {"callable": "__import__('os')"}),
        ):
            with self.assertRaises(ValueError):
                build_kernel(*invalid)
        classifier = GaussianProcessClassifierAdapter(kernel="rbf", kernel_parameters={"length_scale": 1.4}, optimizer="none")
        classifier.fit(frame("classification")[["x", "z"]], frame("classification")["target"])
        self.assertTrue(np.allclose(classifier.predict_proba(frame("classification")[["x", "z"]]).sum(axis=1), 1.0))
        self.assertAlmostEqual(classifier.estimator_.kernel.length_scale, 1.4)
        regressor = GaussianProcessRegressorAdapter(kernel="rbf", kernel_parameters={"length_scale": 0.8}, optimizer="none")
        regressor.fit(frame("regression")[["x", "z"]], frame("regression")["target"])
        mean, std = regressor.predict(frame("regression")[["x", "z"]].iloc[:2], return_std=True)
        self.assertEqual((len(mean), len(std)), (2, 2))
        self.assertTrue(np.isfinite(std).all())
        self.assertAlmostEqual(regressor.estimator_.kernel.length_scale, 0.8)
        with self.assertRaisesRegex(ValueError, "safety limit"):
            validate_gaussian_process_work(10**6, 4)
        with patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_WORK", 1), self.assertRaisesRegex(ValueError, "cfg_instance_123"):
            validate_specialized_estimator_work(
                ["cfg_instance_123"], {"cfg_instance_123": {"optimizer": "none"}},
                24, 2, outer_splits=2,
                optimization={"method": "grid_search", "cv": 2,
                              "parameter_spaces": {"cfg_instance_123": {"random_state": [1, 2]}}},
                metadata_by_id={"cfg_instance_123": reg},
            )
        saved = {
            "schema_version": "1.0", "task": "regression", "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["gaussian_process_reg"],
            "algorithm_params": {"gaussian_process_reg": {
                "kernel": "matern", "kernel_parameters": {"length_scale": 1.3, "nu": 2.5}, "optimizer": "none",
            }},
        }
        exported = self.client.post("/api/paradigms/supervised/export", json={"kind": "config", "payload": saved})
        self.assertEqual(exported.status_code, 200, exported.get_data(as_text=True))
        encoded = json.loads(exported.get_data(as_text=True))
        restored = self.client.post("/api/paradigms/supervised/validate-import", json={"kind": "config", "payload": encoded})
        self.assertEqual(restored.status_code, 200, restored.get_data(as_text=True))
        self.assertEqual(restored.json["payload"]["algorithm_params"]["gaussian_process_reg"]["kernel_parameters"], {"length_scale": 1.3, "nu": 2.5})

    def test_api_holdout_cv_and_search_execute_both_estimators(self):
        started = time.perf_counter()
        for task, algorithm_id in (("classification", "gaussian_process_clf"), ("regression", "gaussian_process_reg")):
            dataset_id = self.upload(task)
            search_parameter = "max_iter_predict" if task == "classification" else "alpha"
            search_values = [100, 120] if task == "classification" else [1e-5, 1e-4]
            for method, optimization in (
                ("holdout", None),
                ("kfold", None),
                ("holdout", {"method": "grid_search", "cv": 2, "n_iter": 2,
                              "parameter_spaces": {algorithm_id: {search_parameter: search_values}}}),
            ):
                config = configuration(algorithm_id, task, method, optimization)
                response = self.client.post("/api/benchmark", data={
                    "dataset_id": dataset_id, "config": json.dumps(config),
                }, content_type="multipart/form-data")
                self.assertEqual(response.status_code, 200, f"{algorithm_id} {method}: {response.json}")
                result = response.json["models"][0]
                self.assertEqual(result["status"], "success")
                self.assertTrue(np.isfinite(result["metrics"]["accuracy" if task == "classification" else "r2"]))
                if task == "classification":
                    self.assertTrue(np.isfinite(result["metrics"]["auc"]))
        self.small_api_seconds = time.perf_counter() - started

    def test_final_models_batch_prediction_download_and_deletion(self):
        for task, algorithm_id in (("classification", "gaussian_process_clf"), ("regression", "gaussian_process_reg")):
            dataset_id = self.upload(task)
            trained = self.client.post("/api/models/train-final", json={
                "algorithm_id": algorithm_id, "dataset_id": dataset_id,
                "config": configuration(algorithm_id, task), "name": algorithm_id,
            })
            self.assertEqual(trained.status_code, 201, trained.get_data(as_text=True))
            model_id = trained.json["model"]["model_id"]
            single = self.client.post(f"/api/models/{model_id}/predict", json={"values": {"x": 0.2, "z": 0.04}})
            self.assertEqual(single.status_code, 200, single.get_data(as_text=True))
            batch = self.client.post(f"/api/models/{model_id}/predict-batch", data={
                "dataset": (io.BytesIO(b"x,z\n0.2,0.04\n0.4,0.16\n"), "batch.csv"),
            }, content_type="multipart/form-data")
            self.assertEqual(batch.status_code, 200, batch.get_data(as_text=True))
            with patch("core.common.gaussian_process.MAX_GAUSSIAN_PROCESS_PREDICTION_WORK", 1):
                rejected_prediction = self.client.post(f"/api/models/{model_id}/predict", json={"values": {"x": 0.2, "z": 0.04}})
                self.assertEqual(rejected_prediction.status_code, 400, rejected_prediction.get_data(as_text=True))
                with patch("core.explainability.library_availability", return_value={"shap": True, "lime": True}), \
                     patch("core.explainability._explain_shap") as explain:
                    rejected_explanation = self.client.post(f"/api/models/{model_id}/explain", json={
                        "config": {"method": "shap", "shap_method": "model_agnostic", "background_size": 2,
                                   "explained_count": 1, "max_features": 2, "evaluation_budget": 8},
                    })
                    self.assertEqual(rejected_explanation.status_code, 400, rejected_explanation.get_data(as_text=True))
                    explain.assert_not_called()
            downloaded = self.client.get(f"/api/models/{model_id}/download")
            self.assertEqual(downloaded.status_code, 200)
            deleted = self.client.delete(f"/api/models/{model_id}")
            self.assertEqual(deleted.status_code, 200, deleted.get_data(as_text=True))

    def test_expensive_estimators_require_fresh_configuration_bound_confirmation(self):
        dataset_id = self.upload("regression")
        config = configuration("gaussian_process_reg", "regression")
        config.pop("workload_confirmation")
        response = self.client.post("/api/benchmark", data={
            "dataset_id": dataset_id, "config": json.dumps(config),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400, response.get_data(as_text=True))
        self.assertEqual(response.json["code"], "workload_confirmation_required")
        self.assertIn("requires explicit workload confirmation", response.json["error"])

        config["primary_algorithms"] = []
        config["algorithm_instances"] = [
            {"instance_id": "cfg_gp_variant", "algorithm_id": "gaussian_process_reg", "parameters": {"kernel": "rbf"}}
        ]
        with patch("sklearn.gaussian_process._gpr.GaussianProcessRegressor.fit") as fit:
            variant = self.client.post("/api/benchmark", data={
                "dataset_id": dataset_id, "config": json.dumps(config),
            }, content_type="multipart/form-data")
        self.assertEqual(variant.status_code, 400, variant.get_data(as_text=True))
        self.assertEqual(variant.json["code"], "workload_confirmation_required")
        fit.assert_not_called()

    def test_excessive_benchmark_job_and_final_work_never_reach_native_fit(self):
        clf_fit = patch("sklearn.gaussian_process._gpc.GaussianProcessClassifier.fit").start()
        reg_fit = patch("sklearn.gaussian_process._gpr.GaussianProcessRegressor.fit").start()
        self.addCleanup(patch.stopall)
        with patch("core.common.optimization.MAX_GAUSSIAN_PROCESS_WORK", 1):
            for task, algorithm_id in (("classification", "gaussian_process_clf"), ("regression", "gaussian_process_reg")):
                dataset_id = self.upload(task)
                config = configuration(algorithm_id, task)
                response = self.client.post("/api/benchmark", data={
                    "dataset_id": dataset_id, "config": json.dumps(config),
                }, content_type="multipart/form-data")
                self.assertEqual(response.status_code, 400, response.get_data(as_text=True))
                final = self.client.post("/api/models/train-final", json={
                    "algorithm_id": algorithm_id, "dataset_id": dataset_id,
                    "config": config, "name": "blocked",
                })
                self.assertEqual(final.status_code, 400, final.get_data(as_text=True))
                submitted = self.client.post("/api/jobs", json={
                    "operation": "supervised", "payload": {"dataset_id": dataset_id, "config": config},
                })
                self.assertEqual(submitted.status_code, 202, submitted.get_data(as_text=True))
                job_id = submitted.json["job"]["job_id"]
                deadline = time.time() + 5
                while time.time() < deadline:
                    job = self.client.get(f"/api/jobs/{job_id}?include_result=1").json["job"]
                    if job["status"] in {"failed", "completed", "cancelled"}:
                        break
                    time.sleep(0.01)
                self.assertEqual(job["status"], "failed", job)
        clf_fit.assert_not_called()
        reg_fit.assert_not_called()

    def test_guest_and_registered_users_get_same_public_limits_and_discovery(self):
        import tempfile
        from pathlib import Path
        import auth_store

        with tempfile.TemporaryDirectory() as temp_dir, patch.object(auth_store, "DB_PATH", Path(temp_dir) / "accounts.sqlite3"):
            auth_store.initialize()
            guest = app.test_client()
            registered = app.test_client()
            registered.get("/account.html").close()
            csrf = next(cookie.value for cookie in registered._cookies.values() if cookie.key == "mlbench_csrf")
            created = registered.post("/api/auth/register", json={"username": "gp-parity", "password": "long-secret-123"}, headers={"X-CSRF-Token": csrf})
            self.assertEqual(created.status_code, 201, created.get_data(as_text=True))
            guest_data = guest.get("/api/algorithms").json
            account_data = registered.get("/api/algorithms").json
            self.assertEqual(guest_data["workload_limits"], account_data["workload_limits"])
            self.assertEqual([item["id"] for item in guest_data["algorithms"]], [item["id"] for item in account_data["algorithms"]])
            self.assertIn("gaussian_process_clf", [item["id"] for item in guest_data["algorithms"]])
            self.assertIn("gaussian_process_reg", [item["id"] for item in guest_data["algorithms"]])

