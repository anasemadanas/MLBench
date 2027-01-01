import unittest
import io
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.svm import NuSVC, NuSVR, SVC, SVR

from benchmark import run_benchmark
from core.common.optimization import workload_configuration_digest
from core.common.precomputed_kernel import pairwise_fold_matrices, validate_kernel_frame
from core.model_management import predict_batch, train_final_model
from model_store import delete
from app import app


def _fixture(task="classification", count=12):
    ids = [f"s{index}" for index in range(count)]
    values = np.linspace(-2, 2, count).reshape(-1, 1)
    gram = values @ values.T + np.eye(count) * 0.25
    target = (["low", "high"] * (count // 2)) if task == "classification" else values[:, 0] ** 2
    frame = pd.DataFrame({"sample": ids, "target": target})
    roles = {"sample": "kernel_id", "target": "target_clf" if task == "classification" else "target_reg"}
    for index, sample_id in enumerate(ids):
        column = f"kernel::{sample_id}"
        frame[column] = gram[:, index]
        roles[column] = "kernel"
    return frame, roles, gram


def _config(task, algorithm, roles, **options):
    config = {
        "task": task, "algorithms": [algorithm],
        "algorithm_params": {algorithm: {"kernel": "precomputed"}},
        "roles": roles,
        "evaluation_method": "stratified_kfold" if task == "classification" else "kfold",
        "n_splits": 3,
        "preprocessing": {"scaling": "none", "discretization": "none"},
        **options,
    }
    config["workload_confirmation"] = {
        "accepted": True, "estimated_fit_units": 5000,
        "configuration_digest": workload_configuration_digest(config),
    }
    return config


class PrecomputedKernelTests(unittest.TestCase):
    def test_contract_checks_square_symmetric_finite_and_sample_identity(self):
        frame, roles, _ = _fixture()
        ids, columns, matrix = validate_kernel_frame(frame, roles)
        self.assertEqual(ids, [f"s{i}" for i in range(12)])
        self.assertEqual(matrix.shape, (12, 12))
        self.assertEqual(len(columns), 12)
        broken = frame.copy()
        broken.loc[0, "kernel::s1"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_kernel_frame(broken, roles)
        broken = frame.copy()
        broken.loc[0, "kernel::s1"] += 1
        with self.assertRaisesRegex(ValueError, "symmetric"):
            validate_kernel_frame(broken, roles)
        broken = frame.copy()
        broken.loc[0, "sample"] = "missing-id"
        with self.assertRaisesRegex(ValueError, "match.*exactly"):
            validate_kernel_frame(broken, roles)

    def test_pairwise_outer_slices_match_train_and_test_reference_order(self):
        gram = np.arange(36, dtype=float).reshape(6, 6)
        train, test = pairwise_fold_matrices(gram, [1, 3, 5], [0, 2])
        np.testing.assert_array_equal(train, gram[np.ix_([1, 3, 5], [1, 3, 5])])
        np.testing.assert_array_equal(test, gram[np.ix_([0, 2], [1, 3, 5])])

    def test_dense_kernel_limit_rejects_before_any_estimator_fit(self):
        frame, roles, _ = _fixture()
        calls = []
        original_fit = SVC.fit
        def counted_fit(self, x, y, *args, **kwargs):
            calls.append(1)
            return original_fit(self, x, y, *args, **kwargs)
        with patch("core.common.gaussian_process.MAX_GAUSSIAN_PROCESS_KERNEL_BYTES", 10), \
             patch.object(SVC, "fit", new=counted_fit), \
             self.assertRaisesRegex(ValueError, "memory limit"):
            run_benchmark(frame, _config("classification", "svm", roles))
        self.assertEqual(calls, [])

    def test_classification_and_regression_execute_precomputed_outer_folds(self):
        for task, algorithm, estimator in (
            ("classification", "svm", SVC), ("classification", "nu_svc", NuSVC),
            ("regression", "svr", SVR), ("regression", "nu_svr", NuSVR),
        ):
            with self.subTest(task=task):
                frame, roles, _ = _fixture(task)
                original_fit = estimator.fit
                calls = []
                def counted_fit(self, x, y, *args, **kwargs):
                    calls.append(1)
                    return original_fit(self, x, y, *args, **kwargs)
                with patch.object(estimator, "fit", new=counted_fit):
                    result = run_benchmark(frame, _config(task, algorithm, roles))
                self.assertEqual(result["status"], "success")
                self.assertEqual(result["models"][0]["status"], "success")
                self.assertEqual(len(calls), 3)

    def test_nested_grid_search_uses_pairwise_slicing_inside_each_outer_fold(self):
        frame, roles, _ = _fixture()
        config = _config("classification", "svm", roles, optimization={
            "method": "grid_search", "cv": 2, "scoring": "accuracy",
            "parameter_spaces": {"svm": {"C": [0.5, 1.0]}},
        })
        config["workload_confirmation"]["configuration_digest"] = workload_configuration_digest(config)
        original_fit = SVC.fit
        calls = []
        def counted_fit(self, x, y, *args, **kwargs):
            calls.append(1)
            return original_fit(self, x, y, *args, **kwargs)
        with patch.object(SVC, "fit", new=counted_fit):
            result = run_benchmark(frame, config)
        self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))
        self.assertEqual(len(calls), 15)  # 3 outer folds × (2 candidates × 2 inner folds + refit)

    def test_ordinary_features_and_incompatible_preprocessing_are_rejected(self):
        frame, roles, _ = _fixture()
        frame["ordinary"] = np.arange(len(frame), dtype=float)
        roles["ordinary"] = "num"
        with self.assertRaisesRegex(ValueError, "ordinary num/cat"):
            run_benchmark(frame, _config("classification", "svm", roles))
        roles.pop("ordinary")
        frame = frame.drop(columns=["ordinary"])
        with self.assertRaisesRegex(ValueError, "Ordinary imputation, encoding"):
            run_benchmark(frame, _config("classification", "svm", roles,
                                          preprocessing={"scaling": "standard", "discretization": "none"}))

    def test_final_model_prediction_requires_aligned_cross_kernel_columns(self):
        frame, roles, gram = _fixture()
        config = _config("classification", "svm", roles, evaluation_method="kfold")
        config["workload_confirmation"]["configuration_digest"] = workload_configuration_digest(config)
        owner = "phase1-precomputed-test"
        model_id = None
        try:
            saved = train_final_model(frame, config, "svm", owner, name="Precomputed SVC")
            model_id = saved["model_id"]
            future = pd.DataFrame({column: gram[0:2, index] for index, column in enumerate(
                [f"kernel::{sample_id}" for sample_id in frame["sample"]]
            )})
            result = predict_batch(owner, model_id, future)
            self.assertEqual(len(result["rows"]), 2)
            self.assertEqual(saved["input_mode"], "precomputed_kernel")
            with self.assertRaisesRegex(ValueError, "finite"):
                predict_batch(owner, model_id, future.assign(**{"kernel::s0": np.nan}))
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                predict_batch(owner, model_id, future.drop(columns=["kernel::s0"]))
        finally:
            if model_id:
                delete(owner, model_id)

    def test_final_model_pairwise_search_refits_on_full_training_kernel(self):
        frame, roles, _ = _fixture()
        config = _config("classification", "svm", roles, evaluation_method="kfold", optimization={
            "method": "grid_search", "cv": 2, "scoring": "accuracy",
            "parameter_spaces": {"svm": {"C": [0.5, 1.0]}},
        })
        config["workload_confirmation"]["configuration_digest"] = workload_configuration_digest(config)
        owner = "phase1-precomputed-search"
        model_id = None
        try:
            saved = train_final_model(frame, config, "svm", owner, name="Tuned precomputed SVC")
            model_id = saved["model_id"]
            self.assertEqual(saved["final_tuning"]["evaluated_candidates"], 2)
            self.assertEqual(saved["input_mode"], "precomputed_kernel")
        finally:
            if model_id:
                delete(owner, model_id)

    def test_actual_api_upload_then_precomputed_svc_benchmark(self):
        frame, roles, _ = _fixture(count=12)
        csv_bytes = frame.to_csv(index=False).encode("utf-8")
        client = app.test_client()
        uploaded = client.post("/api/preview", data={
            "dataset": (io.BytesIO(csv_bytes), "phase1-precomputed.csv"), "paradigm": "supervised",
        }, content_type="multipart/form-data")
        self.assertEqual(uploaded.status_code, 200, uploaded.get_data(as_text=True))
        dataset_id = uploaded.get_json()["dataset_id"]
        config = _config("classification", "svm", roles)
        response = client.post("/api/benchmark", data={
            "dataset_id": dataset_id, "config": json.dumps(config),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        payload = response.get_json()
        self.assertEqual(payload["models"][0]["status"], "success")
        self.assertEqual(payload["input_contract"]["mode"], "precomputed_kernel")


if __name__ == "__main__":
    unittest.main()
