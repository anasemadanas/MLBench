import json
import unittest
from urllib.parse import urlparse
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark_report_store
import tree_visualization
from app import app
from benchmark import run_benchmark


def sample_report(run_id="report-run"):
    return {
        "result": {
            "run_id": run_id,
            "task": "classification",
            "target": "label",
            "evaluation_method": "kfold",
            "n_splits": 2,
            "random_state": 7,
            "rows_used": 8,
            "feature_columns": ["x"],
            "models": [
                {
                    "algorithm": "decision_tree_clf",
                    "name": "Decision Tree",
                    "status": "success",
                    "metrics": {"accuracy": 0.75},
                    "details": {},
                },
                {
                    "algorithm": "broken_model",
                    "name": "Broken Model",
                    "status": "error",
                    "error": "Fit failed",
                    "metrics": {},
                    "details": {},
                },
            ],
        },
        "metadata": {
            "dataset_name": "sample.csv",
            "configuration": {"algorithms": ["decision_tree_clf", "broken_model"]},
        },
    }


class BenchmarkReportTests(unittest.TestCase):
    def setUp(self):
        benchmark_report_store.clear()
        tree_visualization.clear()
        self.client = app.test_client()

    def tearDown(self):
        benchmark_report_store.clear()
        tree_visualization.clear()

    def test_report_post_retrieves_the_exact_run_and_serves_report_page(self):
        source = sample_report()
        response = self.client.post(
            "/reports",
            data={"payload": json.dumps(source)},
        )

        self.assertEqual(response.status_code, 303)
        location = urlparse(response.headers["Location"])
        self.assertEqual(location.path, "/benchmark-report.html")
        report_id = location.query.split("=", 1)[1]

        page = self.client.get(response.headers["Location"])
        report = self.client.get(f"/api/reports/{report_id}")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Download PDF", page.data)
        self.assertIn(b"Print Report", page.data)
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.json["report"]["result"], source["result"])
        self.assertEqual(report.json["report"]["metadata"], source["metadata"])
        self.assertEqual(report.json["visualization_contexts"]["decision_tree_clf"], [])
        page.close()
        report.close()

    def test_json_report_api_returns_identifier_for_the_selected_run(self):
        source = sample_report()
        response = self.client.post("/api/reports", json=source)

        self.assertEqual(response.status_code, 201)
        report = self.client.get(f"/api/reports/{response.json['report_id']}")
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.json["report"]["result"], source["result"])
        report.close()

    def test_report_visualization_contexts_are_scoped_to_the_exact_run(self):
        with self.client.session_transaction() as session_data:
            owner = "c" * 32
            session_data["mlbench_model_owner"] = owner
        tree_visualization.save(
            "report-run",
            "decision_tree_clf",
            2,
            3,
            {"trees": [{"root": 0, "nodes": []}]}, owner=owner,
        )
        tree_visualization.save(
            "another-run",
            "decision_tree_clf",
            0,
            1,
            {"trees": [{"root": 0, "nodes": []}]}, owner=owner,
        )
        response = self.client.post(
            "/reports",
            data={"payload": json.dumps(sample_report())},
        )
        report_id = urlparse(response.headers["Location"]).query.split("=", 1)[1]

        retrieved = self.client.get(f"/api/reports/{report_id}")

        self.assertEqual(
            retrieved.json["visualization_contexts"]["decision_tree_clf"],
            [{"repeat": 2, "fold": 3}],
        )

    def test_missing_and_expired_reports_return_a_clear_not_found_response(self):
        missing = self.client.get("/api/reports/not-a-report")
        self.assertEqual(missing.status_code, 404)

        with patch.object(benchmark_report_store, "_TTL_SECONDS", -1):
            report_id = benchmark_report_store.save(sample_report())
            expired = self.client.get(f"/api/reports/{report_id}")

        self.assertEqual(expired.status_code, 404)
        self.assertIn("expired", expired.json["error"].lower())

    def test_oversized_and_invalid_report_payloads_are_rejected(self):
        with patch.object(benchmark_report_store, "_MAX_REPORT_BYTES", 16):
            oversized = self.client.post(
                "/reports",
                data={"payload": json.dumps(sample_report())},
            )
        invalid = self.client.post("/reports", data={"payload": "not-json"})
        missing = self.client.post("/reports", data={})

        self.assertEqual(oversized.status_code, 413)
        self.assertIn("limit", oversized.json["error"].lower())
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(missing.status_code, 400)

    def test_benchmark_result_captures_fitted_estimator_configuration(self):
        frame = pd.DataFrame({
            "x": np.arange(16, dtype=float),
            "target": ["left", "right"] * 8,
        })
        result = run_benchmark(frame, {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["decision_tree_clf"],
            "evaluation_method": "holdout",
            "test_size": 0.25,
            "random_state": 5,
        })

        model = result["models"][0]
        self.assertEqual(model["status"], "success")
        self.assertTrue(model["algorithm_configuration"]["available"])
        self.assertEqual(model["algorithm_configuration"]["parameters"]["criterion"], "gini")
        self.assertIn("metrics", model)
        self.assertIn("details", model)

    def test_report_page_styles_and_script_are_served(self):
        stylesheet = self.client.get("/css/benchmark-report.css")
        script = self.client.get("/js/benchmark-report-page.js")
        renderer = self.client.get("/js/benchmark-report-renderer.mjs")

        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn(b"@page", stylesheet.data)
        self.assertEqual(script.status_code, 200)
        self.assertEqual(renderer.status_code, 200)
        stylesheet.close()
        script.close()
        renderer.close()


if __name__ == "__main__":
    unittest.main()
