import io
import json
import time
import unittest

from app import app
import dataset_store


class TargetValidationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)

    def _upload(self, csv_text, filename="target.csv"):
        response = self.client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(csv_text.encode("utf-8")), filename), "paradigm": "supervised"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        return response.get_json()

    @staticmethod
    def _csv(target_name, values):
        return "feature," + target_name + "\n" + "".join(
            f"{index},{value}\n" for index, value in enumerate(values)
        )

    def _run(self, dataset_id, target_name, task="regression"):
        algorithm = "dummy_reg" if task == "regression" else "dummy_clf"
        target_role = "target_reg" if task == "regression" else "target_clf"
        config = {
            "learning_paradigm": "supervised",
            "task": task,
            "roles": {"feature": "num", target_name: target_role},
            "algorithms": [algorithm],
            "evaluation_method": "holdout",
            "test_size": 0.25,
            "random_state": 42,
        }
        return self.client.post(
            "/api/benchmark",
            data={"dataset_id": dataset_id, "config": json.dumps(config)},
            content_type="multipart/form-data",
        )

    def test_regression_accepts_continuous_integer_zero_negative_and_numeric_string_targets(self):
        cases = {
            "continuous": [f"{index * 0.25:.2f}" for index in range(12)],
            "integer": [str(index - 4) for index in range(12)],
            "zero_and_negative": [str((index % 5) - 2) for index in range(12)],
            "numeric_strings": [f'" {index + 0.5} "' for index in range(12)],
        }
        for name, values in cases.items():
            with self.subTest(name=name):
                target = "energy_demand"
                preview = self._upload(self._csv(target, values), f"{name}.csv")
                column = next(item for item in preview["columns"] if item["name"] == target)
                self.assertEqual(column["numeric_value_count"], 12)
                response = self._run(preview["dataset_id"], target)
                self.assertEqual(response.status_code, 200, response.get_json())
                result = response.get_json()
                self.assertEqual(result["target"], target)
                self.assertEqual(result["rows_used"], 12)
                self.assertEqual(result["models"][0]["status"], "success")

    def test_regression_drops_partial_missing_and_non_finite_targets_consistently(self):
        values = ["0", "-1", "2", "", "inf", "3", "-inf", "4", "5", "nan", "6", "7"]
        preview = self._upload(self._csv("energy_demand", values), "partial-invalid-target.csv")
        column = next(item for item in preview["columns"] if item["name"] == "energy_demand")
        self.assertEqual(column["numeric_value_count"], 8)
        response = self._run(preview["dataset_id"], "energy_demand")
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["rows_used"], 8)

    def test_completely_missing_and_non_numeric_regression_targets_return_specific_errors(self):
        for name, values, expected in (
            ("missing", [""] * 12, "12 missing and 0 nonnumeric or non-finite"),
            ("nonnumeric", ["unknown"] * 12, "0 missing and 12 nonnumeric or non-finite"),
            ("infinite", ["inf", "-inf"] * 6, "0 missing and 12 nonnumeric or non-finite"),
        ):
            with self.subTest(name=name):
                preview = self._upload(self._csv("energy_demand", values), f"{name}.csv")
                response = self._run(preview["dataset_id"], "energy_demand")
                self.assertEqual(response.status_code, 400)
                self.assertIn("Regression target 'energy_demand' has no finite numeric values", response.get_json()["error"])
                self.assertIn(expected, response.get_json()["error"])

    def test_categorical_classification_target_and_partial_missing_labels(self):
        values = ["", "no", "yes", "no", "yes", "no", "yes", "no", "yes", "no", "yes", "no"]
        preview = self._upload(self._csv("outcome", values), "classification-target.csv")
        response = self._run(preview["dataset_id"], "outcome", "classification")
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["target"], "outcome")
        self.assertEqual(response.get_json()["rows_used"], 11)

        missing = self._upload(self._csv("outcome", [""] * 12), "missing-class-target.csv")
        rejected = self._run(missing["dataset_id"], "outcome", "classification")
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("Classification target 'outcome' has no non-missing labels", rejected.get_json()["error"])

    def test_renamed_target_dataset_switch_and_restored_json_configuration(self):
        original = self._upload(self._csv("energy_demand", [str(index) for index in range(12)]), "original.csv")
        edited = self._upload(self._csv("demand_after_edit", [str(index * 2) for index in range(12)]), "edited.csv")

        restored_config = json.loads(json.dumps({
            "learning_paradigm": "supervised", "task": "regression",
            "roles": {"feature": "num", "demand_after_edit": "target_reg"},
            "algorithms": ["dummy_reg"], "evaluation_method": "holdout",
            "test_size": 0.25, "random_state": 42,
        }))
        response = self.client.post(
            "/api/benchmark",
            data={"dataset_id": edited["dataset_id"], "config": json.dumps(restored_config)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["target"], "demand_after_edit")
        self.assertEqual(response.get_json()["rows_used"], 12)

        switched = self._run(original["dataset_id"], "energy_demand")
        self.assertEqual(switched.status_code, 200, switched.get_json())
        self.assertEqual(switched.get_json()["target"], "energy_demand")
        self.assertEqual(switched.get_json()["rows_used"], 12)

    def test_missing_required_split_values_are_not_misreported_as_missing_targets(self):
        values = [f"{index * 1.5}" for index in range(12)]
        csv_text = "feature,energy_demand,split\n" + "".join(
            f"{index},{value},\n" for index, value in enumerate(values)
        )
        preview = self._upload(csv_text, "missing-split-values.csv")
        config = {
            "learning_paradigm": "supervised", "task": "regression",
            "roles": {"feature": "num", "energy_demand": "target_reg", "split": "split"},
            "algorithms": ["dummy_reg"], "evaluation_method": "predefined_split", "random_state": 42,
        }
        response = self.client.post(
            "/api/benchmark",
            data={"dataset_id": preview["dataset_id"], "config": json.dumps(config)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("valid target and non-missing values in the required split column(s) split", response.get_json()["error"])

    def test_saved_energy_demand_dataset_runs_through_background_job_path(self):
        values = [f"{200 + index * 1.75:.2f}" for index in range(100)]
        columns = [f"feature_{index:02d}" for index in range(1, 7)] + ["energy_demand"]
        csv_text = ",".join(columns) + "\n" + "".join(
            ",".join([str(index + offset) for offset in range(6)] + [value]) + "\n"
            for index, value in enumerate(values)
        )
        preview = self._upload(csv_text, "energy_demand.csv")
        config = {
            "learning_paradigm": "supervised", "task": "regression",
            "roles": {**{column: "num" for column in columns[:-1]}, "energy_demand": "target_reg"},
            "algorithms": ["dummy_reg"], "evaluation_method": "holdout",
            "test_size": 0.2, "random_state": 42,
        }
        submitted = self.client.post(
            "/api/jobs", json={"operation": "supervised", "payload": {"dataset_id": preview["dataset_id"], "config": config}},
        )
        self.assertIn(submitted.status_code, (200, 202), submitted.get_json())
        job_id = submitted.get_json()["job"]["job_id"]
        deadline = time.monotonic() + 10
        job = None
        while time.monotonic() < deadline:
            job = self.client.get(f"/api/jobs/{job_id}?include_result=1").get_json()["job"]
            if job["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        self.assertEqual(job["status"], "completed", job)
        self.assertEqual(job["result"]["target"], "energy_demand")
        self.assertEqual(job["result"]["rows_used"], 100)
        self.assertEqual(job["result"]["models"][0]["status"], "success")


if __name__ == "__main__":
    unittest.main()
