import io
import json
import unittest

import pandas as pd

import dataset_store
from app import app


class ParadigmFileWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)

    def upload(self, paradigm, content=b"x,y,target\n0,1,a\n1,0,b\n2,2,a\n3,3,b\n"):
        response = self.client.post(
            f"/api/paradigms/{paradigm}/datasets",
            data={"dataset": (io.BytesIO(content), f"{paradigm}.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        return dataset_id

    def test_tabular_uploads_are_scoped_to_their_paradigm(self):
        ids = {
            paradigm: self.upload(paradigm)
            for paradigm in ("supervised", "unsupervised", "semi_supervised", "self_supervised")
        }
        for paradigm, dataset_id in ids.items():
            self.assertEqual(
                self.client.get(f"/api/paradigms/{paradigm}/datasets/{dataset_id}").status_code,
                200,
            )
            for other in ids:
                if other != paradigm:
                    self.assertEqual(
                        self.client.get(f"/api/paradigms/{other}/datasets/{dataset_id}").status_code,
                        404,
                    )

    def test_import_validation_rejects_cross_paradigm_and_keeps_legacy_supervised(self):
        legacy_config = {"task": "classification", "algorithms": ["knn"], "roles": {}}
        accepted = self.client.post(
            "/api/paradigms/supervised/validate-import",
            json={"kind": "config", "payload": legacy_config},
        )
        self.assertEqual(accepted.status_code, 200)

        rejected = self.client.post(
            "/api/paradigms/unsupervised/validate-import",
            json={"kind": "config", "payload": legacy_config},
        )
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("learning_paradigm", rejected.get_json()["error"])

        wrong_results = {
            "learning_paradigm": "reinforcement",
            "models": [{"algorithm": "q_learning"}],
        }
        rejected_result = self.client.post(
            "/api/paradigms/self_supervised/validate-import",
            json={"kind": "results", "payload": wrong_results},
        )
        self.assertEqual(rejected_result.status_code, 400)

    def test_exports_have_page_specific_names_and_paradigm_ids(self):
        payloads = {
            "unsupervised": {
                "schema_version": "1.0", "learning_paradigm": "unsupervised",
                "task_type": "clustering", "algorithms": ["kmeans"],
            },
            "self_supervised": {
                "schema_version": "1.0", "learning_paradigm": "self_supervised",
                "task_type": "representation_learning", "algorithms": ["linear_autoencoder"],
                "feature_columns": ["x"],
            },
            "reinforcement": {
                "schema_version": "1.0", "learning_paradigm": "reinforcement",
                "algorithms": ["q_learning"],
                "environment": {"type": "GridWorld", "rows": 4, "columns": 4},
            },
        }
        expected_names = {
            "unsupervised": "unsupervised_config.json",
            "self_supervised": "self_supervised_config.json",
            "reinforcement": "reinforcement_config.json",
        }
        for paradigm, payload in payloads.items():
            response = self.client.post(
                f"/api/paradigms/{paradigm}/export",
                json={"kind": "config", "payload": payload},
            )
            self.assertEqual(response.status_code, 200, response.get_json())
            self.assertIn(expected_names[paradigm], response.headers["Content-Disposition"])
            exported = json.loads(response.data)
            self.assertEqual(exported["learning_paradigm"], paradigm)

        for paradigm, filename in {
            "supervised": "supervised_results.json",
            "unsupervised": "unsupervised_results.json",
            "semi_supervised": "semi_supervised_results.json",
            "self_supervised": "self_supervised_results.json",
            "reinforcement": "reinforcement_results.json",
        }.items():
            response = self.client.post(
                f"/api/paradigms/{paradigm}/export",
                json={"kind": "results", "payload": {
                    "learning_paradigm": paradigm,
                    "models": [{"algorithm_id": "result-only-for-this-page"}],
                }},
            )
            self.assertEqual(response.status_code, 200, response.get_json())
            self.assertIn(filename, response.headers["Content-Disposition"])
            self.assertEqual(json.loads(response.data)["learning_paradigm"], paradigm)

        result_response = self.client.post(
            "/api/paradigms/self_supervised/export",
            json={"kind": "results", "payload": {
                "models": [{"algorithm_id": "linear_autoencoder"}],
            }},
        )
        self.assertEqual(result_response.status_code, 400)

    def test_reinforcement_environment_import_is_separate_from_tabular_upload(self):
        accepted = self.client.post(
            "/api/paradigms/reinforcement/environment",
            data={"environment": (io.BytesIO(b'{"type":"GridWorld","rows":5,"columns":6}'), "grid.json")},
            content_type="multipart/form-data",
        )
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(accepted.get_json()["environment"]["rows"], 5)

        rejected = self.client.post(
            "/api/paradigms/reinforcement/environment",
            data={"environment": (io.BytesIO(b'{"type":"arbitrary_python"}'), "bad.json")},
            content_type="multipart/form-data",
        )
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("GridWorld", rejected.get_json()["error"])

        tabular = self.client.post(
            "/api/paradigms/reinforcement/datasets",
            data={"dataset": (io.BytesIO(b"x\n1\n2\n"), "data.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(tabular.status_code, 400)

    def test_self_supervised_endpoint_reads_only_its_pretraining_and_eval_uploads(self):
        pretraining_csv = b"x,y\n" + b"".join(
            f"{index},{index % 5}\n".encode() for index in range(24)
        )
        evaluation_csv = b"x,y,label\n" + b"".join(
            f"{index},{index % 5},{'low' if index < 12 else 'high'}\n".encode()
            for index in range(24)
        )
        pretraining_id = self.upload("self_supervised", pretraining_csv)
        evaluation_id = self.upload("self_supervised", evaluation_csv)
        config = {
            "schema_version": "1.0",
            "learning_paradigm": "self_supervised",
            "task_type": "representation_learning",
            "algorithms": ["linear_autoencoder"],
            "feature_columns": ["x", "y"],
            "evaluation_feature_columns": ["x", "y"],
            "evaluation_target": "label",
            "algorithm_params": {"linear_autoencoder": {
                "embedding_dim": 1, "epochs": 10, "learning_rate": 0.01,
            }},
            "random_state": 5,
        }
        response = self.client.post("/api/self-supervised", json={
            "pretraining_dataset_id": pretraining_id,
            "evaluation_dataset_id": evaluation_id,
            "config": config,
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        model = response.get_json()["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertIn("accuracy", model["metrics"]["downstream"])

        same_dataset = self.client.post("/api/self-supervised", json={
            "pretraining_dataset_id": pretraining_id,
            "evaluation_dataset_id": pretraining_id,
            "config": config,
        })
        self.assertEqual(same_dataset.status_code, 400)
        self.assertIn("separate dataset", same_dataset.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
