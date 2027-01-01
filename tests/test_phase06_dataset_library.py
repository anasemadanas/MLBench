import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import auth_store
import dataset_store
from app import app, validate_paradigm_file
from core.common.precomputed_kernel import validate_kernel_frame
from core.common.optimization import workload_configuration_digest
from data_loader import load_dataset
from dataset.generate_examples import SEED, generate_examples


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"


class Phase06DatasetLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.upload_patch = patch.object(dataset_store, "UPLOAD_DIR", Path(self.temp.name) / "uploads")
        self.upload_patch.start()
        quotas = {**auth_store.GUEST_QUOTAS, "datasets": 24, "dataset_bytes": 32 * 1024 * 1024}
        self.quota_patch = patch("app._account_quotas", return_value=quotas)
        self.quota_patch.start()
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)
        self.quota_patch.stop()
        self.upload_patch.stop()
        self.temp.cleanup()

    def upload(self, path, paradigm):
        endpoint = "/api/preview" if paradigm == "supervised" else f"/api/paradigms/{paradigm}/datasets"
        data = {"dataset": (io.BytesIO(path.read_bytes()), path.name)}
        if paradigm == "supervised":
            data["paradigm"] = "supervised"
        response = self.client.post(endpoint, data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_json())
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        return dataset_id

    def run_supervised_saved(self, path, config):
        dataset_id = self.upload(path, "supervised")
        response = self.client.post("/api/benchmark", data={
            "dataset_id": dataset_id,
            "config": json.dumps(config),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertTrue(payload["models"], payload)
        self.assertEqual(payload["models"][0]["status"], "success", payload["models"][0])
        return payload

    def test_generated_datasets_are_repeatable_small_and_readable_by_mlbench_parser(self):
        self.assertEqual(SEED, 202606)
        self.assertEqual(generate_examples(), generate_examples())
        generated = generate_examples()
        self.assertEqual(len(generated), 20)
        for filename in generated:
            path = DATASET_DIR / filename
            self.assertTrue(path.is_file(), filename)
            self.assertLess(path.stat().st_size, 1024 * 1024, filename)
            parsed = load_dataset(io.BytesIO(path.read_bytes()), path.name)
            expected_columns, expected_rows = generated[filename]
            self.assertEqual(list(parsed.columns), expected_columns, filename)
            self.assertEqual(len(parsed), len(expected_rows), filename)
            self.assertEqual(int(parsed.duplicated().sum()), 0, filename)

        missing = load_dataset(io.BytesIO((DATASET_DIR / "classification_missing.csv").read_bytes()), "classification_missing.csv")
        self.assertGreater(int(missing.isna().sum().sum()), 0)
        self.assertEqual(missing["class_label"].nunique(), 2)
        self.assertEqual(set(pd.read_csv(DATASET_DIR / "bernoulli_nb.csv").drop(columns="class_label").stack().unique()), {0, 1})
        count = pd.read_csv(DATASET_DIR / "regression_count_target.csv")["event_count"]
        self.assertTrue((count >= 0).all())
        self.assertTrue(np.allclose(count, count.astype(int)))
        zero_target = pd.read_csv(DATASET_DIR / "regression_zero_target.csv")["response"]
        self.assertTrue((zero_target == 0).any())
        self.assertTrue((zero_target[zero_target != 0] != 0).all())

    def test_existing_excel_json_and_legacy_examples_remain_parseable(self):
        workbook = load_dataset(io.BytesIO((DATASET_DIR / "data.xlsx").read_bytes()), "data.xlsx")
        self.assertEqual(workbook.shape, (14, 6))
        self.assertEqual(list(workbook.columns), ["Day", "Outlook", "Temp.", "Humidity", "Wind", "Decision"])
        with (DATASET_DIR / "reinforcement.json").open(encoding="utf-8") as stream:
            config = json.load(stream)
        validate_paradigm_file("reinforcement", "config", config, allow_unknown_algorithms=True)
        self.assertEqual(config["environment"]["type"], "GridWorld")
        tennis = load_dataset(io.BytesIO((DATASET_DIR / "data.csv").read_bytes()), "data.csv")
        self.assertEqual(len(tennis), 14)
        self.assertEqual(list(tennis.columns), ["Day", "Outlook", "Temp.", "Humidity", "Wind", "Decision"])

    def test_precomputed_kernel_examples_have_aligned_psd_train_and_prediction_matrices(self):
        train = load_dataset(io.BytesIO((DATASET_DIR / "precomputed_kernel_train.csv").read_bytes()), "precomputed_kernel_train.csv")
        roles = {"sample_id": "kernel_id", "class_reference": "target_clf"}
        roles.update({column: "kernel" for column in train if column.startswith("kernel::")})
        ids, columns, matrix = validate_kernel_frame(train, roles)
        self.assertEqual(len(ids), 24)
        self.assertEqual(matrix.shape, (24, 24))
        self.assertTrue(np.allclose(matrix, matrix.T))
        self.assertGreaterEqual(float(np.linalg.eigvalsh(matrix).min()), -1e-9)
        prediction = load_dataset(io.BytesIO((DATASET_DIR / "precomputed_kernel_prediction.csv").read_bytes()), "precomputed_kernel_prediction.csv")
        self.assertEqual(list(prediction.columns), columns)
        self.assertEqual(prediction.shape, (6, 24))
        self.assertTrue(np.isfinite(prediction[columns].to_numpy(dtype=float)).all())

    def test_supervised_classification_regression_external_group_and_time_examples_execute(self):
        classification = self.run_supervised_saved(DATASET_DIR / "classification_mixed.csv", {
            "task": "classification", "algorithms": ["logistic_regression"],
            "evaluation_method": "stratified_kfold", "n_splits": 3, "random_state": 42,
            "roles": {"case_id": "drop", "tenure_years": "num", "monthly_spend": "num",
                      "department": "cat", "approved": "target_clf"},
        })
        self.assertEqual(classification["task"], "classification")

        robust = self.run_supervised_saved(DATASET_DIR / "regression_outliers.csv", {
            "task": "regression", "algorithms": ["huber_reg"],
            "evaluation_method": "kfold", "n_splits": 3, "random_state": 42,
            "roles": {"predictor": "num", "response": "target_reg"},
        })
        self.assertEqual(robust["task"], "regression")

        group_time = DATASET_DIR / "evaluation_group_time.csv"
        group_time_frame = pd.read_csv(group_time)
        for method, auxiliary_role in (("group_kfold", "group"), ("time_series_split", "time")):
            config = {"task": "regression", "algorithms": ["linear_regression"],
                      "evaluation_method": method, "n_splits": 3, "random_state": 42,
                      "debug_details": True,
                      "roles": {"observed_at": "time", "site_id": "group", "month_index": "num", "demand": "target_reg"}}
            result = self.run_supervised_saved(group_time, config)
            self.assertGreater(result["split_count"], 0)
            self.assertEqual(len(result["fold_distribution"]), 3)
            for fold in result["fold_distribution"]:
                train_rows = fold["train_row_indices"]
                test_rows = fold["test_row_indices"]
                # Benchmark result diagnostics use 1-based displayed row IDs.
                train_positions = [index - 1 for index in train_rows]
                test_positions = [index - 1 for index in test_rows]
                if auxiliary_role == "group":
                    train_groups = set(group_time_frame.iloc[train_positions]["site_id"])
                    test_groups = set(group_time_frame.iloc[test_positions]["site_id"])
                    self.assertTrue(train_groups.isdisjoint(test_groups))
                else:
                    train_times = pd.to_datetime(group_time_frame.iloc[train_positions]["observed_at"])
                    test_times = pd.to_datetime(group_time_frame.iloc[test_positions]["observed_at"])
                    self.assertLess(train_times.max(), test_times.min())

        train = DATASET_DIR / "external_train.csv"
        test = DATASET_DIR / "external_test.csv"
        external_config = {"task": "regression", "algorithms": ["linear_regression"],
                           "evaluation_method": "external_test", "random_state": 42,
                           "roles": {"sample_id": "drop", "signal": "num", "group": "cat", "target": "target_reg"}}
        response = self.client.post("/api/benchmark", data={
            "dataset": (io.BytesIO(train.read_bytes()), train.name),
            "test_dataset": (io.BytesIO(test.read_bytes()), test.name),
            "config": json.dumps(external_config),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["external_test_rows"], 12)
        self.assertEqual(response.get_json()["models"][0]["status"], "success")

    def test_clustering_reduction_anomaly_semi_self_and_rl_examples_execute(self):
        cluster_id = self.upload(DATASET_DIR / "clustering_moons.csv", "unsupervised")
        clustered = self.client.post("/api/unsupervised", json={"dataset_id": cluster_id, "config": {
            "learning_paradigm": "unsupervised", "task_type": "clustering", "algorithms": ["kmeans"],
            "algorithm_params": {"kmeans": {"n_clusters": 2}}, "reference_column": "reference_cluster",
            "roles": {"x": "num", "y": "num", "reference_cluster": "cat"}, "random_state": 42,
        }})
        self.assertEqual(clustered.status_code, 200, clustered.get_json())
        self.assertEqual(clustered.get_json()["models"][0]["status"], "success")
        self.assertEqual(clustered.get_json()["models"][0]["details"]["input_dimensions"], 2)
        self.assertEqual(len(clustered.get_json()["models"][0]["details"]["cluster_centers"]), 2)

        reduction_id = self.upload(DATASET_DIR / "dimensionality_reduction_nonnegative.csv", "unsupervised")
        reduction = self.client.post("/api/unsupervised", json={"dataset_id": reduction_id, "config": {
            "learning_paradigm": "unsupervised", "task_type": "dimensionality_reduction", "algorithms": ["nmf"],
            "algorithm_params": {"nmf": {"n_components": 2, "solver": "mu", "beta_loss": "frobenius", "max_iter": 1000}},
            "roles": {f"positive_feature_{index:02d}": "num" for index in range(1, 13)}, "random_state": 42,
        }})
        self.assertEqual(reduction.status_code, 200, reduction.get_json())
        self.assertEqual(reduction.get_json()["models"][0]["status"], "success")
        self.assertEqual(len(reduction.get_json()["models"][0]["details"]["components"]), 2)
        self.assertNotIn("singular_values", reduction.get_json()["models"][0]["details"], "NMF does not expose singular values")

        anomaly_id = self.upload(DATASET_DIR / "anomaly_patterns.csv", "unsupervised")
        anomaly = self.client.post("/api/unsupervised", json={"dataset_id": anomaly_id, "config": {
            "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "algorithms": ["one_class_svm"],
            "roles": {"x": "num", "y": "num", "anomaly_reference": "drop", "reference_kind": "drop"},
            "reference_column": "anomaly_reference", "random_state": 42,
        }})
        self.assertEqual(anomaly.status_code, 200, anomaly.get_json())
        self.assertEqual(anomaly.get_json()["models"][0]["status"], "success")
        self.assertEqual(anomaly.get_json()["models"][0]["details"]["input_dimensions"], 2)
        anomaly_model = anomaly.get_json()["models"][0]
        self.assertEqual(anomaly_model["details"]["anomaly_score_convention"], "higher_is_more_anomalous")
        self.assertEqual(anomaly_model["details"]["anomaly_score_threshold"], 0.0)
        self.assertEqual(len(anomaly_model["details"]["anomaly_scores"]), len(anomaly_model["details"]["labels"]))

        semi_id = self.upload(DATASET_DIR / "semi_supervised.csv", "semi_supervised")
        semi = self.client.post("/api/semi-supervised", json={"dataset_id": semi_id, "config": {
            "learning_paradigm": "semi_supervised", "task_type": "classification", "algorithms": ["label_propagation"],
            "roles": {**{f"feature_{index:02d}": "num" for index in range(1, 7)}, "class_label": "target_clf"},
            "labeled_ratio": 0.75, "random_state": 42,
        }})
        self.assertEqual(semi.status_code, 200, semi.get_json())
        self.assertEqual(semi.get_json()["models"][0]["status"], "success")
        self.assertGreaterEqual(semi.get_json()["unlabeled_sample_count"], 20)
        semi_details = semi.get_json()["models"][0]["details"]
        self.assertLessEqual(len(semi_details["training_samples"]), 300)
        self.assertEqual(len({row["row_index"] for row in semi_details["training_samples"]}), len(semi_details["training_samples"]))
        self.assertTrue(all(row["original_label"] is None for row in semi_details["training_samples"] if row["label_withheld"] or row["naturally_unlabeled"]))

        self_id = self.upload(DATASET_DIR / "self_supervised.csv", "self_supervised")
        self_result = self.client.post("/api/self-supervised", json={"pretraining_dataset_id": self_id, "config": {
            "learning_paradigm": "self_supervised", "task_type": "representation_learning",
            "algorithms": ["linear_autoencoder"], "feature_columns": [f"feature_{index:02d}" for index in range(1, 7)],
            "algorithm_params": {"linear_autoencoder": {"embedding_dim": 2, "epochs": 3}}, "random_state": 42,
        }})
        self.assertEqual(self_result.status_code, 200, self_result.get_json())
        self.assertEqual(self_result.get_json()["models"][0]["status"], "success")

        with (DATASET_DIR / "reinforcement.json").open(encoding="utf-8") as stream:
            rl_config = json.load(stream)
        rl_config["algorithms"] = ["q_learning"]
        rl_config["episodes"] = 3
        rl_config["evaluation_episodes"] = 2
        rl_config["max_steps_per_episode"] = 12
        rl = self.client.post("/api/reinforcement", json={"config": rl_config})
        self.assertEqual(rl.status_code, 200, rl.get_json())
        self.assertEqual(rl.get_json()["models"][0]["status"], "success")

    def test_precomputed_kernel_dataset_executes_through_existing_benchmark_api(self):
        path = DATASET_DIR / "precomputed_kernel_train.csv"
        dataset_id = self.upload(path, "supervised")
        columns = pd.read_csv(path, nrows=0).columns
        roles = {"sample_id": "kernel_id", "class_reference": "target_clf"}
        roles.update({column: "kernel" for column in columns if column.startswith("kernel::")})
        config = {"task": "classification", "algorithms": ["svm"],
                  "algorithm_params": {"svm": {"kernel": "precomputed"}}, "roles": roles,
                  "evaluation_method": "stratified_kfold", "n_splits": 3, "random_state": 42,
                  "preprocessing": {"scaling": "none", "discretization": "none"}}
        config["workload_confirmation"] = {
            "accepted": True, "estimated_fit_units": 5000,
            "configuration_digest": workload_configuration_digest(config),
        }
        response = self.client.post("/api/benchmark", data={
            "dataset_id": dataset_id, "config": json.dumps(config),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["input_contract"]["mode"], "precomputed_kernel")
        self.assertEqual(result["models"][0]["status"], "success")

        config["workload_confirmation"] = {
            "accepted": True, "estimated_fit_units": 5000,
            "configuration_digest": workload_configuration_digest(config),
        }
        trained = self.client.post("/api/models/train-final", json={
            "algorithm_id": "svm", "dataset_id": dataset_id, "config": config,
            "name": "Phase 06 precomputed kernel example",
        })
        self.assertEqual(trained.status_code, 201, trained.get_json())
        model_id = trained.get_json()["model"]["model_id"]
        try:
            prediction_path = DATASET_DIR / "precomputed_kernel_prediction.csv"
            predicted = self.client.post(f"/api/models/{model_id}/predict-batch", data={
                "dataset": (io.BytesIO(prediction_path.read_bytes()), prediction_path.name),
            }, content_type="multipart/form-data")
            self.assertEqual(predicted.status_code, 200, predicted.get_json())
            self.assertEqual(predicted.get_json()["row_count"], 6)
        finally:
            self.client.delete(f"/api/models/{model_id}")


if __name__ == "__main__":
    unittest.main()
