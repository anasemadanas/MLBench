import io
import json
from pathlib import Path
import unittest

import pandas as pd

from app import app
import dataset_store


class UploadFlowTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)

    @staticmethod
    def csv_bytes():
        return b"feature,target\na,yes\nb,no\na,yes\nb,no\na,yes\nb,no\na,yes\nb,no\na,yes\nb,no\n"

    @staticmethod
    def xlsx_bytes():
        frame = pd.DataFrame({"feature": ["a", "b"] * 5, "target": ["yes", "no"] * 5})
        buffer = io.BytesIO()
        frame.to_excel(buffer, index=False, engine="openpyxl")
        buffer.seek(0)
        return buffer.getvalue()

    def upload_and_benchmark(self, filename, payload):
        response = self.client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(payload), filename)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        preview = response.get_json()
        dataset_id = preview["dataset_id"]
        self.dataset_ids.append(dataset_id)
        self.assertEqual(preview["filename"], filename)
        self.assertEqual(preview["rows"], 10)
        self.assertEqual(preview["total_columns"], 2)
        self.assertEqual([column["name"] for column in preview["columns"]], ["feature", "target"])
        self.assertEqual(len(preview["sample"]), 5)
        self.assertEqual(preview["sample"][0], {"feature": "a", "target": "yes"})

        restored = self.client.get(f"/api/datasets/{dataset_id}")
        self.assertEqual(restored.status_code, 200, restored.get_data(as_text=True))
        self.assertEqual(restored.get_json()["dataset_id"], dataset_id)

        config = {
            "task": "classification",
            "roles": {"feature": "cat", "target": "target_clf"},
            "algorithms": ["categorical_id3"],
            "evaluation_method": "holdout",
            "test_size": 0.2,
            "random_state": 42,
        }
        benchmark = self.client.post(
            "/api/benchmark",
            data={"dataset_id": dataset_id, "config": json.dumps(config)},
            content_type="multipart/form-data",
        )
        self.assertEqual(benchmark.status_code, 200, benchmark.get_data(as_text=True))
        result = benchmark.get_json()
        self.assertEqual(result["rows_used"], 10)
        self.assertEqual(result["models"][0]["algorithm"], "categorical_id3")
        self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))
        return dataset_id

    def test_csv_upload_restore_and_benchmark(self):
        self.upload_and_benchmark("example.csv", self.csv_bytes())

    def test_xlsx_upload_restore_and_benchmark(self):
        self.upload_and_benchmark("example.xlsx", self.xlsx_bytes())

    def test_uploading_another_dataset_returns_a_new_dataset_for_benchmarking(self):
        csv_id = self.upload_and_benchmark("first.csv", self.csv_bytes())
        xlsx_id = self.upload_and_benchmark("replacement.xlsx", self.xlsx_bytes())
        self.assertNotEqual(csv_id, xlsx_id)
        self.assertEqual(self.client.get(f"/api/datasets/{xlsx_id}").get_json()["filename"], "replacement.xlsx")

    def test_json_and_txt_preview_uploads(self):
        json_payload = json.dumps([{"feature": i, "target": i % 2} for i in range(6)]).encode()
        txt_payload = ("feature|target\n" + "\n".join(f"{i}|{i % 2}" for i in range(6))).encode()
        for filename, payload in (("rows.json", json_payload), ("rows.txt", txt_payload)):
            with self.subTest(filename=filename):
                response = self.client.post("/api/preview", data={"dataset": (io.BytesIO(payload), filename)}, content_type="multipart/form-data")
                self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
                preview = response.get_json()
                self.dataset_ids.append(preview["dataset_id"])
                self.assertEqual(preview["rows"], 6)
                self.assertEqual([column["name"] for column in preview["columns"]], ["feature", "target"])

    def test_upload_rejects_empty_malformed_xlsx_and_normalized_duplicate_headers(self):
        cases = [
            ("empty.csv", b""),
            ("broken.xlsx", b"not an xlsx workbook"),
            ("duplicate.json", b'{"data":[{"feature":1," feature ":2,"target":"x"}]}'),
        ]
        for filename, payload in cases:
            with self.subTest(filename=filename):
                response = self.client.post("/api/preview", data={"dataset": (io.BytesIO(payload), filename)}, content_type="multipart/form-data")
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.get_json().get("error"))

    def test_all_local_javascript_modules_are_served_with_javascript_mime(self):
        paths = [
            "/js/app.js",
            "/js/api/benchmark-api.js",
            "/js/utils/formatters.js",
            "/js/utils/model-normalizers.js",
            "/js/utils/algorithm-association.mjs",
            "/js/utils/benchmark-outcome.mjs",
            "/js/utils/file-types.js",
        ]
        for path in paths:
            with self.subTest(path=path):
                with self.client.get(path) as response:
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(response.mimetype, {"text/javascript", "application/javascript"})

    def test_upload_control_is_connected_to_preview_request(self):
        root = Path(__file__).resolve().parents[1]
        html = (root / "static" / "index.html").read_text(encoding="utf-8")
        app_js = (root / "static" / "js" / "app.js").read_text(encoding="utf-8")
        api_js = (root / "static" / "js" / "api" / "benchmark-api.js").read_text(encoding="utf-8")
        self.assertIn('<label for="csvFile"', html)
        self.assertIn('id="csvFile" type="file"', html)
        self.assertIn('$("csvFile").addEventListener("change", (e) => handleDatasetUpload(e.target.files[0]))', app_js)
        self.assertIn('form.append("dataset", file)', api_js)
        self.assertIn('request("/api/preview"', api_js)
        self.assertIn("checkServer();", app_js)
        self.assertIn("refreshAlgorithms().catch(", app_js)
        self.assertIn("restoreDatasetSession();", app_js)


if __name__ == "__main__":
    unittest.main()
