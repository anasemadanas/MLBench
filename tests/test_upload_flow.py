import io
import json
import os
import tempfile
import time
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np

import app as app_module
from app import app, dataset_preview
import dataset_store


class UploadFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.upload_patch = patch.object(dataset_store, "UPLOAD_DIR", Path(self.temp.name) / "uploads")
        self.upload_patch.start()
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)
        dataset_store.clear_parsed_cache()
        self.upload_patch.stop()
        self.temp.cleanup()

    @staticmethod
    def post_upload(client, payload=None, filename="capacity.csv"):
        return client.post("/api/preview", data={"dataset": (io.BytesIO(payload or b"feature,target\n1,a\n2,b\n"), filename)}, content_type="multipart/form-data")

    def test_capacity_is_shared_global_and_expired_data_is_removed_before_rejection(self):
        with patch.object(dataset_store, "MAX_DATASETS", 1), patch.object(dataset_store, "MAX_STORAGE_BYTES", 0):
            first = self.post_upload(self.client)
            self.assertEqual(first.status_code, 200, first.get_data(as_text=True))
            first_id = first.get_json()["dataset_id"]
            self.dataset_ids.append(first_id)
            rejected = self.post_upload(self.client, b"feature,target\n3,c\n", "next.csv")
            self.assertEqual(rejected.status_code, 507)
            self.assertIn("limited to 1 saved datasets", rejected.get_json()["error"])
            metadata_path = dataset_store._meta_path(first_id)
            old = time.time() - dataset_store.RETENTION_SECONDS - 5
            os.utime(metadata_path, (old, old))
            accepted = self.post_upload(self.client, b"feature,target\n3,c\n", "after-expiry.csv")
            self.assertEqual(accepted.status_code, 200, accepted.get_data(as_text=True))
            self.dataset_ids.append(accepted.get_json()["dataset_id"])
            self.assertFalse(metadata_path.exists())

    def test_owner_quota_failed_upload_reuse_and_delete_release_capacity(self):
        self.assertEqual(self.client.get("/api/datasets").get_json()["usage"]["max_count_owned"], 10)
        invalid = self.post_upload(self.client, b"{invalid", "invalid.json")
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(self.client.get("/api/datasets").get_json()["usage"]["count"], 0)
        ids = []
        for _ in range(10):
            response = self.post_upload(self.client)
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
            ids.append(response.get_json()["dataset_id"])
        self.dataset_ids.extend(ids)
        usage = self.client.get("/api/datasets").get_json()["usage"]
        self.assertEqual(usage["count"], 10)
        rejected = self.post_upload(self.client)
        self.assertEqual(rejected.status_code, 507)
        self.assertIn("Dataset Manager", rejected.get_json()["error"])
        self.assertEqual(self.client.get(f"/api/paradigms/supervised/datasets/{ids[0]}").status_code, 200)
        self.assertEqual(self.client.get("/api/datasets").get_json()["usage"]["count"], 10)
        self.assertEqual(self.client.delete(f"/api/datasets/{ids[-1]}").status_code, 200)
        self.assertEqual(self.client.get("/api/datasets").get_json()["usage"]["count"], 9)
        replacement = self.post_upload(self.client)
        self.assertEqual(replacement.status_code, 200)
        self.dataset_ids.append(replacement.get_json()["dataset_id"])

    def test_expired_dataset_remains_available_to_an_active_job_until_release(self):
        upload = self.post_upload(self.client)
        self.assertEqual(upload.status_code, 200)
        dataset_id = upload.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        metadata_path = dataset_store._meta_path(dataset_id)
        old = time.time() - dataset_store.RETENTION_SECONDS - 5
        os.utime(metadata_path, (old, old))
        with patch("core.background_jobs.referenced_dataset_ids", return_value={dataset_id}):
            dataset_store.cleanup_expired()
            self.assertIsNotNone(dataset_store.get_dataset(dataset_id))
        dataset_store.cleanup_expired()
        self.assertIsNone(dataset_store.get_dataset(dataset_id))

    def test_dataset_manager_reports_usage_enforces_ownership_and_invalidates_cache(self):
        upload = self.post_upload(self.client)
        self.assertEqual(upload.status_code, 200)
        dataset_id = upload.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        stored = dataset_store.get_dataset(dataset_id)
        self.assertIsNotNone(stored)
        frame = pd.DataFrame({"feature": [1, 2], "target": ["a", "b"]})
        dataset_store.cache_frame(dataset_id, "supervised", stored[0], frame)
        self.assertIsNotNone(dataset_store.get_cached_frame(dataset_id, "supervised", stored[0]))
        usage = self.client.get("/api/datasets")
        self.assertEqual(usage.status_code, 200)
        self.assertGreaterEqual(usage.get_json()["usage"]["count"], 1)
        self.assertGreater(usage.get_json()["usage"]["storage_bytes"], 0)
        other = app.test_client()
        self.assertEqual(other.delete(f"/api/datasets/{dataset_id}").status_code, 404)
        with patch("app.background_jobs.referenced_dataset_ids", return_value={dataset_id}):
            protected = self.client.delete(f"/api/datasets/{dataset_id}")
        self.assertEqual(protected.status_code, 409)
        deleted = self.client.delete(f"/api/datasets/{dataset_id}")
        self.assertEqual(deleted.status_code, 200)
        self.assertIsNone(dataset_store.get_cached_frame(dataset_id, "supervised", stored[0]))
        self.assertEqual(self.client.get(f"/api/datasets/{dataset_id}").status_code, 404)

    def test_identical_uploads_keep_logical_ids_but_share_physical_file_when_supported(self):
        first = self.post_upload(self.client)
        second = self.post_upload(self.client)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        first_id, second_id = first.get_json()["dataset_id"], second.get_json()["dataset_id"]
        self.dataset_ids.extend([first_id, second_id])
        first_path = dataset_store.get_dataset(first_id)[0]
        second_path = dataset_store.get_dataset(second_id)[0]
        first_stat, second_stat = first_path.stat(), second_path.stat()
        if first_stat.st_ino and second_stat.st_ino:
            self.assertEqual((first_stat.st_dev, first_stat.st_ino), (second_stat.st_dev, second_stat.st_ino))

    def test_duplicate_upload_uses_physical_space_without_bypassing_dataset_count(self):
        payload = b"feature,target\n" + b"1,a\n2,b\n" * 150
        first = self.post_upload(self.client, payload)
        self.assertEqual(first.status_code, 200)
        first_id = first.get_json()["dataset_id"]
        self.dataset_ids.append(first_id)
        first_path = dataset_store.get_dataset(first_id)[0]
        with tempfile.TemporaryDirectory() as probe:
            try:
                os.link(first_path, Path(probe) / "probe.csv")
            except OSError:
                self.skipTest("Filesystem does not support hard links")
        current_bytes, _ = dataset_store._stored_usage()
        metadata_bytes = dataset_store._meta_path(first_id).stat().st_size
        with patch.object(dataset_store, "MAX_STORAGE_BYTES", current_bytes + metadata_bytes + 5):
            second = self.post_upload(self.client, payload)
        self.assertEqual(second.status_code, 200, second.get_data(as_text=True))
        second_id = second.get_json()["dataset_id"]
        self.dataset_ids.append(second_id)
        self.assertEqual(dataset_store._stored_usage()[1], 2)
        self.assertEqual(first_path.stat().st_ino, dataset_store.get_dataset(second_id)[0].stat().st_ino)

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

    def test_preview_has_bounded_distribution_box_class_and_scatter_summaries(self):
        frame = pd.DataFrame({
            "measure": [1.0, 2.0, 3.0, 4.0] * 101 + [100.0, float("inf"), None],
            "other": list(range(407)),
            "group": [f"class-{index % 25}" for index in range(407)],
        })
        preview = dataset_preview(frame, "explore.csv", "d" * 32)
        measure = preview["statistics"]["measure"]
        self.assertEqual(sum(item["count"] for item in measure["histogram_bins"]), 405)
        self.assertEqual(measure["outlier_count_iqr_1_5"], 1)
        self.assertEqual(measure["outlier_rule"], "outside 1.5 × IQR fences")
        self.assertEqual(len(preview["statistics"]["group"]["top_values"]), 20)
        self.assertEqual(preview["statistics"]["group"]["other_count"], 80)
        self.assertTrue(preview["columns"][2]["class_distribution"]["truncated"])
        self.assertAlmostEqual(preview["columns"][0]["missing_ratio"], 1 / 407)
        sample = preview["exploration_sample"]
        self.assertTrue(sample["sampled"])
        self.assertEqual(sample["rows_used"], 300)
        self.assertEqual(len(sample["columns"]), 2)
        self.assertEqual(len(sample["values"]), 300)
        self.assertTrue(all(len(row) == 2 for row in sample["values"]))
        self.assertTrue(all(value is None or pd.notna(value) for row in sample["values"] for value in row))

    def test_uploaded_preview_histogram_contract_handles_numeric_categorical_mixed_missing_and_constant(self):
        payload = b"numeric,constant,category,mixed,all_missing\n1,5,red,1,\n,5,blue,word,\n3,5,red,3,\n"
        with patch.object(app_module, "load_dataset", wraps=app_module.load_dataset) as parser:
            response = self.client.post(
                "/api/preview",
                data={"dataset": (io.BytesIO(payload), "histogram-contract.csv")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.assertEqual(parser.call_count, 1, "preview statistics and ranking sample reuse the one parsed dataset")
        preview = response.get_json()
        self.dataset_ids.append(preview["dataset_id"])
        statistics = preview["statistics"]
        self.assertEqual(statistics["numeric"]["kind"], "numeric")
        self.assertIsInstance(statistics["numeric"]["histogram"], list)
        self.assertEqual(sum(statistics["numeric"]["histogram"]), 2)
        self.assertEqual(sum(item["count"] for item in statistics["numeric"]["histogram_bins"]), 2)
        self.assertEqual(statistics["constant"]["histogram"], [3])
        self.assertEqual(statistics["category"]["kind"], "categorical")
        self.assertEqual(statistics["mixed"]["kind"], "categorical")
        self.assertEqual(statistics["all_missing"]["count"], 0)
        self.assertEqual(statistics["numeric"]["variance"], 2.0)
        self.assertEqual(statistics["numeric"]["population_variance"], 1.0)
        self.assertAlmostEqual(statistics["category"]["entropy_bits"], -(2 / 3 * np.log2(2 / 3) + 1 / 3 * np.log2(1 / 3)))
        self.assertEqual(preview["ranking_sample"]["rows_used"], 3)
        self.assertEqual(preview["ranking_sample"]["columns"], ["numeric", "constant", "category", "mixed", "all_missing"])

    def test_preview_marks_high_cardinality_class_summary_unavailable(self):
        preview = dataset_preview(pd.DataFrame({"identifier": np.arange(10_001)}), "ids.csv")
        distribution = preview["columns"][0]["class_distribution"]
        self.assertFalse(distribution["available"])
        self.assertTrue(distribution["truncated"])
        self.assertEqual(distribution["top_values"], [])

    def test_unexpected_upload_failure_is_logged_but_internal_path_is_not_returned(self):
        internal_path = "C:\\private\\mlbench\\uploads\\dataset.csv"
        with patch.object(app_module, "load_dataset", side_effect=RuntimeError(f"cannot read {internal_path}")):
            with self.assertLogs(app.logger, level="ERROR") as captured:
                response = self.post_upload(self.client)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(internal_path, response.get_data(as_text=True))
        self.assertIn("cannot read", "\n".join(captured.output))
        self.assertEqual(self.client.get("/api/datasets").get_json()["usage"]["count"], 0)

    def test_unexpected_discovery_failure_uses_safe_api_error(self):
        internal_detail = "module at C:\\private\\algorithms\\custom.py failed"
        with patch.object(app_module, "discover", side_effect=RuntimeError(internal_detail)):
            with self.assertLogs(app.logger, level="ERROR") as captured:
                response = self.client.get("/api/discovery")
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(internal_detail, response.get_data(as_text=True))
        self.assertIn(internal_detail, "\n".join(captured.output))

    def test_parser_error_details_are_logged_but_not_returned(self):
        internal_detail = "parser opened C:\\private\\input.csv and failed"
        with patch("data_loader.pd.read_csv", side_effect=ValueError(internal_detail)):
            with self.assertLogs("data_loader", level="ERROR") as captured:
                response = self.post_upload(self.client)
        self.assertEqual(response.status_code, 400)
        self.assertNotIn(internal_detail, response.get_data(as_text=True))
        self.assertIn(internal_detail, "\n".join(captured.output))
        self.assertEqual(self.client.get("/api/datasets").get_json()["usage"]["count"], 0)

    def test_preview_numeric_value_count_excludes_missing_and_non_finite_values(self):
        preview = dataset_preview(pd.DataFrame({"target": [1.0, 0.0, -2.0, np.nan, np.inf, -np.inf]}), "target.csv")
        target = preview["columns"][0]
        self.assertEqual(target["missing_values"], 1)
        self.assertEqual(target["numeric_value_count"], 3)

    def test_preview_has_full_statistics_and_bounded_mixed_ranking_sample(self):
        frame = pd.DataFrame({
            "signal": [0.0, 0.0, 1.0, 1.0, np.nan, np.inf],
            "category": ["a", "a", "b", "b", None, "rare"],
            "target": ["no", "no", "yes", "yes", "yes", "no"],
        }, index=[20, 21, 22, 23, 24, 25])
        preview = dataset_preview(frame, "ranking.csv", "r" * 32)
        numeric = preview["statistics"]["signal"]
        self.assertEqual(numeric["count"], 4)
        self.assertEqual(numeric["missing_count"], 1)
        self.assertEqual(numeric["invalid_numeric_count"], 1)
        self.assertEqual(numeric["zero_count"], 2)
        self.assertTrue(numeric["constant"] is False)
        self.assertAlmostEqual(numeric["population_variance"], 0.25)
        self.assertAlmostEqual(numeric["variance"], 1 / 3)
        self.assertAlmostEqual(numeric["population_std"], 0.5)
        self.assertEqual(numeric["skewness"], 0.0)
        self.assertEqual(numeric["kurtosis_excess"], -6.0)
        categorical = preview["statistics"]["category"]
        expected_entropy = -(2 / 5 * np.log2(2 / 5) * 2 + 1 / 5 * np.log2(1 / 5))
        self.assertAlmostEqual(categorical["entropy_bits"], expected_entropy)
        self.assertEqual(categorical["most_frequent"], "a")
        sample = preview["ranking_sample"]
        self.assertEqual(sample["rows_used"], 6)
        self.assertEqual(sample["columns"], ["signal", "category", "target"])
        self.assertEqual(len(sample["values"]), 6)
        self.assertEqual(set(sample["source_row_ids"]), {"20", "21", "22", "23", "24", "25"})
        self.assertTrue(any(value is None for row in sample["values"] for value in row))

    def test_preview_mixed_ranking_sample_enforces_row_column_and_cell_text_bounds(self):
        frame = pd.DataFrame({f"c{column}": [f"v{row}" for row in range(305)] for column in range(52)})
        frame["c0"] = ["x" * 300] * len(frame)
        sample = dataset_preview(frame, "bounded.csv")["ranking_sample"]
        self.assertEqual(sample["rows_used"], 300)
        self.assertEqual(len(sample["columns"]), 50)
        self.assertEqual(len(sample["values"]), 300)
        self.assertTrue(sample["sampled"])
        self.assertTrue(sample["columns_truncated"])
        self.assertIn("c0", sample["truncated_columns"])
        self.assertTrue(all(len(value) <= 256 for row in sample["values"] for value in row if isinstance(value, str)))

    def test_complete_dataset_editor_data_is_opt_in_and_available_for_tabular_paradigms(self):
        response = self.client.post(
            "/api/paradigms/semi_supervised/datasets",
            data={"dataset": (io.BytesIO(b"feature,target\n1,yes\n2,no\n3,yes\n"), "editor.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)

        preview = self.client.get(f"/api/paradigms/semi_supervised/datasets/{dataset_id}")
        self.assertEqual(preview.status_code, 200)
        self.assertNotIn("editor_data", preview.get_json())
        self.assertEqual(len(preview.get_json()["sample"]), 3)

        complete = self.client.get(f"/api/paradigms/semi_supervised/datasets/{dataset_id}?include_data=true")
        self.assertEqual(complete.status_code, 200, complete.get_data(as_text=True))
        payload = complete.get_json()
        self.assertEqual(payload["dataset_id"], dataset_id)
        self.assertEqual(payload["editor_data"]["columns"], ["feature", "target"])
        self.assertEqual(payload["editor_data"]["rows"], [[1, "yes"], [2, "no"], [3, "yes"]])
        self.assertEqual(payload["preview"]["dataset_id"], dataset_id)

        applied = self.client.post(
            "/api/paradigms/semi_supervised/datasets",
            data={"dataset": (io.BytesIO(b"feature,target\n10,yes\n20,yes\n"), "editor_edited.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(applied.status_code, 200, applied.get_data(as_text=True))
        edited_id = applied.get_json()["dataset_id"]
        self.dataset_ids.append(edited_id)
        self.assertNotEqual(edited_id, dataset_id)
        original_again = self.client.get(f"/api/paradigms/semi_supervised/datasets/{dataset_id}?include_data=true")
        edited_again = self.client.get(f"/api/paradigms/semi_supervised/datasets/{edited_id}?include_data=true")
        self.assertEqual(original_again.get_json()["editor_data"]["rows"], [[1, "yes"], [2, "no"], [3, "yes"]])
        self.assertEqual(edited_again.get_json()["editor_data"]["rows"], [[10, "yes"], [20, "yes"]])

    def test_dataset_editor_returns_actionable_limit_for_large_full_download(self):
        rows = "feature,target\n" + "".join(f"{index},class-{index % 2}\n" for index in range(2001))
        upload = self.client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(rows.encode()), "large-editor.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload.status_code, 200, upload.get_data(as_text=True))
        dataset_id = upload.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        limited = self.client.get(f"/api/datasets/{dataset_id}?include_data=true")
        self.assertEqual(limited.status_code, 413)
        self.assertIn("limited to 2,000 rows", limited.get_json()["error"])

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
        self.assertIn("feature", preview["statistics"])
        self.assertEqual(preview["statistics"]["feature"]["distinct"], 2)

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
                self.assertEqual(preview["statistics"]["feature"]["kind"], "numeric")
                self.assertEqual(sum(preview["statistics"]["feature"]["histogram"]), 6)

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
        self.assertIn("Promise.allSettled([refreshAlgorithms(), restoreDatasetSession()])", app_js)
        self.assertIn("Workspace restore failed:", app_js)


if __name__ == "__main__":
    unittest.main()
