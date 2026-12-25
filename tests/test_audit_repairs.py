import io
import json
import unittest
from unittest.mock import patch

import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from app import app
from benchmark import run_benchmark
from data_loader import load_dataset
from algorithms.supervised.classification import get_classifier as real_get_classifier


class BrokenClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise RuntimeError("intentional test estimator failure")

    def predict(self, X):
        raise AssertionError("predict must not run after failed fit")


class AuditRepairTests(unittest.TestCase):
    def test_header_normalization_rejects_whitespace_collision_and_blank(self):
        collision = b'{"data":[{"a":1," a ":2,"target":"x"}]}'
        with self.assertRaisesRegex(ValueError, "unique after trimming"):
            load_dataset(io.BytesIO(collision), "collision.json")

        empty_name = b'{"data":[{"   ":1,"target":"x"}]}'
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            load_dataset(io.BytesIO(empty_name), "empty-name.json")

    def test_empty_upload_and_malformed_xlsx_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            load_dataset(io.BytesIO(b""), "empty.csv")
        with self.assertRaisesRegex(ValueError, "Unable to read Excel workbook"):
            load_dataset(io.BytesIO(b"not an xlsx workbook"), "broken.xlsx")

    def test_json_and_txt_loading(self):
        records = [{"feature": i, "target": i % 2} for i in range(6)]
        frame = load_dataset(io.BytesIO(json.dumps(records).encode()), "rows.json")
        self.assertEqual(frame.shape, (6, 2))

        text = "feature|target\n" + "\n".join(f"{i}|{i % 2}" for i in range(6))
        frame = load_dataset(io.BytesIO(text.encode()), "rows.txt")
        self.assertEqual(frame.shape, (6, 2))

    def test_one_row_regression_holdout_has_null_r2_and_no_rank(self):
        frame = pd.DataFrame({"x": [1, 2, 3, 4], "target": [3.0, 5.0, 7.0, 9.0]})
        result = run_benchmark(frame, {
            "task": "regression",
            "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["linear_regression"],
            "evaluation_method": "holdout",
            "test_size": 0.1,
            "random_state": 0,
        })
        model = result["models"][0]
        self.assertEqual(model["metrics"]["evaluated_samples"], 1)
        self.assertIsNone(model["metrics"]["r2"])
        self.assertIsNone(model["rank_score"])
        self.assertNotIn("rank", model)
        response = app.test_client().post("/api/benchmark", data={
            "dataset": (io.BytesIO(frame.to_csv(index=False).encode()), "reg.csv"),
            "config": json.dumps({
                "task": "regression", "roles": {"x": "num", "target": "target_reg"},
                "algorithms": ["linear_regression"], "evaluation_method": "holdout",
                "test_size": 0.1, "random_state": 0,
            }),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.get_json()["models"][0]["metrics"]["r2"])

    def test_all_failed_and_partial_model_results_are_preserved(self):
        frame = pd.DataFrame({"x": ["a", "b"] * 5, "target": ["n", "y"] * 5})
        config = {
            "task": "classification", "roles": {"x": "cat", "target": "target_clf"},
            "evaluation_method": "holdout", "test_size": 0.2, "random_state": 4,
        }
        with patch("benchmark.get_classifier", return_value=(BrokenClassifier(), False)):
            failed = run_benchmark(frame, {**config, "algorithms": ["decision_tree_clf"]})
        self.assertEqual(failed["models"][0]["status"], "error")
        self.assertIn("intentional test estimator failure", failed["models"][0]["error"])

        def mixed_factory(name, params=None):
            if name == "decision_tree_clf":
                return BrokenClassifier(), False
            return real_get_classifier(name, params)

        with patch("benchmark.get_classifier", side_effect=mixed_factory):
            partial = run_benchmark(frame, {**config, "algorithms": ["decision_tree_clf", "decision_tree_id3"]})
        statuses = {model["algorithm"]: model["status"] for model in partial["models"]}
        self.assertEqual(statuses["decision_tree_clf"], "error")
        self.assertEqual(statuses["decision_tree_id3"], "success")

    def test_roles_are_validated_and_used_as_feature_columns(self):
        frame = pd.DataFrame({"unused": range(10), "feature": ["a", "b"] * 5, "target": ["n", "y"] * 5})
        result = run_benchmark(frame, {
            "task": "classification",
            "roles": {"unused": "drop", "feature": "cat", "target": "target_clf"},
            "algorithms": ["categorical_id3"],
            "evaluation_method": "holdout", "test_size": 0.2, "random_state": 1,
        })
        self.assertEqual(result["feature_columns"], ["feature"])
        self.assertEqual(result["target"], "target")

    def test_frontend_exposes_role_controls_and_round_trips_debug_option(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        app_js = (root / "static/js/app.js").read_text(encoding="utf-8")
        self.assertIn("Feature · Numeric", app_js)
        self.assertIn("Feature · Categorical", app_js)
        self.assertIn("Ignore column", app_js)
        self.assertIn("Target · Classification", app_js)
        self.assertIn("state.roles[column] = role", app_js)
        self.assertIn("debug_details: $(\"debugDetails\").checked", app_js)
        self.assertIn('$("debugDetails").checked = cfg.debug_details === true', app_js)

    def test_evaluation_control_initialization_defines_cross_validation_before_button_listener(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        app_js = (root / "static/js/app.js").read_text(encoding="utf-8")
        function_start = app_js.index("function updateEvaluationControls()")
        function_end = app_js.index("\n}", function_start)
        function_body = app_js[function_start:function_end]
        self.assertIn('const crossValidation = method !== "holdout";', function_body)
        initialization_call = app_js.index("updateEvaluationControls();", function_end)
        button_listener = app_js.index('$("runBenchmark").addEventListener("click", runBenchmark);', function_end)
        self.assertLess(initialization_call, button_listener)


if __name__ == "__main__":
    unittest.main()
