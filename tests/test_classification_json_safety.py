import io
import json
import math
import time
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from unittest.mock import patch

import app as flask_app
from benchmark import run_benchmark
from core.common.json_safety import json_safe_value


def strict_json(response):
    def reject_constant(value):
        raise AssertionError(f"Non-standard JSON numeric token: {value}")
    return json.loads(response.get_data(as_text=True), parse_constant=reject_constant)


class ClassificationJsonSafetyTests(unittest.TestCase):
    def test_json_safe_values_normalize_nonfinite_and_numpy_types_without_changing_finite_or_sentinel_values(self):
        value = json_safe_value({
            "nan": float("nan"), "positive_infinity": float("inf"),
            "negative_infinity": np.float64(-np.inf), "zero": np.int64(0),
            "negative": np.float32(-2.5), "array": np.array([0.0, np.nan, np.inf]),
            "native_parameter": "Infinity",
        })
        self.assertEqual(value, {
            "nan": None, "positive_infinity": None, "negative_infinity": None,
            "zero": 0, "negative": -2.5, "array": [0.0, None, None],
            "native_parameter": "Infinity",
        })
        self.assertEqual(json.dumps(value, allow_nan=False),
                         '{"nan": null, "positive_infinity": null, "negative_infinity": null, "zero": 0, "negative": -2.5, "array": [0.0, null, null], "native_parameter": "Infinity"}')

    def test_both_small_binary_datasets_support_stratified_and_holdout_json_results(self):
        root = flask_app.BASE_DIR
        datasets = [
            (pd.read_csv(f"{root}/dataset/small_dataset.csv"),
             {"age": "num", "income_k": "num", "credit_score": "num", "dept": "cat", "approved": "target_clf"}),
            (pd.read_csv(f"{root}/dataset/data.csv").drop(columns=["Day"]),
             {"Outlook": "cat", "Temp.": "cat", "Humidity": "cat", "Wind": "cat", "Decision": "target_clf"}),
        ]
        for frame, roles in datasets:
            for method in ("stratified_kfold", "holdout"):
                with self.subTest(rows=len(frame), method=method):
                    result = run_benchmark(frame, {
                        "task": "classification", "roles": roles, "algorithms": ["logistic_regression"],
                        "evaluation_method": method, "n_splits": 5, "test_size": 0.25,
                        "random_state": 42, "positive_class": "Yes",
                    })
                    self.assertEqual(result["models"][0]["status"], "success")
                    self.assertEqual(result["models"][0]["metrics"]["positive_class"], "Yes")
                    json.dumps(json_safe_value(result), allow_nan=False)

    def test_infeasible_inner_search_folds_are_rejected_before_estimator_fit(self):
        frame = pd.read_csv(f"{flask_app.BASE_DIR}/dataset/small_dataset.csv")
        config = {
            "task": "classification",
            "roles": {"age": "num", "income_k": "num", "credit_score": "num", "dept": "cat", "approved": "target_clf"},
            "algorithms": ["logistic_regression"], "evaluation_method": "kfold", "n_splits": 5,
            "random_state": 42, "optimization": {
                "method": "grid_search", "cv": 10, "scoring": "accuracy",
                "parameter_spaces": {"logistic_regression": {"C": [1.0]}},
            },
        }
        with patch.object(LogisticRegression, "fit") as fit:
            with self.assertRaisesRegex(ValueError, "(?i)maximum feasible inner folds"):
                run_benchmark(frame, config)
        fit.assert_not_called()

    def test_single_class_fold_auc_is_null_and_sync_and_background_responses_are_strict_json(self):
        client = flask_app.app.test_client()
        csv_text = "age,income_k,credit_score,dept,approved\n" + "\n".join([
            "24,38,610,Sales,No", "29,52,660,Operations,No", "34,74,730,Engineering,Yes", "41,88,765,Finance,Yes",
            "27,45,640,Sales,No", "38,82,750,Engineering,Yes", "46,95,790,Finance,Yes", "23,35,595,Operations,No",
            "31,64,705,Finance,Yes", "36,71,715,Sales,Yes", "26,42,630,Operations,No", "44,91,780,Engineering,Yes",
            "33,68,695,Operations,Yes", "25,40,620,Sales,No", "40,85,760,Finance,Yes", "30,58,680,Engineering,Yes",
            "22,33,580,Sales,No", "39,79,740,Finance,Yes", "28,49,655,Operations,No", "42,89,770,Engineering,Yes",
        ])
        upload = client.post("/api/preview", data={
            "dataset": (io.BytesIO(csv_text.encode()), "small_dataset.csv"),
        }, content_type="multipart/form-data")
        self.assertEqual(upload.status_code, 200, upload.get_data(as_text=True))
        dataset_id = strict_json(upload)["dataset_id"]
        config = {
            "task": "classification",
            "roles": {"age": "num", "income_k": "num", "credit_score": "num", "dept": "cat", "approved": "target_clf"},
            "algorithms": ["logistic_regression"], "evaluation_method": "kfold",
            "n_splits": 5, "random_state": 42, "positive_class": "Yes", "debug_details": True,
        }
        sync = client.post("/api/benchmark", data={"dataset_id": dataset_id, "config": json.dumps(config)})
        self.assertEqual(sync.status_code, 200, sync.get_data(as_text=True))
        result = strict_json(sync)
        model = result["models"][0]
        undefined_folds = [fold for fold in model["fold_results"] if fold["metrics"].get("auc") is None]
        self.assertTrue(undefined_folds)
        self.assertTrue(all(fold["metrics"].get("auc_unavailable_reason") for fold in undefined_folds))
        self.assertTrue(math.isfinite(model["metrics"]["auc"]))
        self.assertNotIn(b"NaN", sync.data)
        self.assertNotIn(b"Infinity", sync.data)

        submitted = client.post("/api/jobs", json={"operation": "supervised", "payload": {
            "dataset_id": dataset_id, "config": config,
        }})
        self.assertIn(submitted.status_code, (200, 202), submitted.get_data(as_text=True))
        job_id = strict_json(submitted)["job"]["job_id"]
        deadline = time.monotonic() + 10
        job = None
        while time.monotonic() < deadline:
            response = client.get(f"/api/jobs/{job_id}?include_result=1")
            job = strict_json(response)["job"]
            if job["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        self.assertEqual(job["status"], "completed", job)
        self.assertIsNone(job["result"]["models"][0]["fold_results"][1]["metrics"]["auc"])
        self.assertTrue(math.isfinite(job["result"]["models"][0]["metrics"]["auc"]))
        client.delete(f"/api/jobs/{job_id}")
        client.delete(f"/api/datasets/{dataset_id}")


if __name__ == "__main__":
    unittest.main()
