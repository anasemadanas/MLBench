import unittest
import io
import time

import numpy as np
import pandas as pd

from benchmark import run_benchmark
import tree_visualization


def classification_frame(rows=60):
    x = np.linspace(-3, 3, rows)
    return pd.DataFrame({
        "signal": x,
        "curve": x ** 2,
        "target": np.where(x > 0, "positive", "negative"),
    })


def regression_frame(rows=60):
    x = np.linspace(-2, 2, rows)
    return pd.DataFrame({"signal": x, "curve": x ** 2, "target": 2 * x - x ** 2})


class SupervisedExpansion03Tests(unittest.TestCase):
    def config(self, task="classification", algorithms=None, **overrides):
        return {
            "task": task,
            "roles": {"signal": "num", "curve": "num", "target": "target_clf" if task == "classification" else "target_reg"},
            "algorithms": algorithms or (["logistic_regression"] if task == "classification" else ["linear_regression"]),
            "evaluation_method": "stratified_kfold" if task == "classification" else "kfold",
            "n_splits": 5,
            "random_state": 42,
            "debug_details": True,
            **overrides,
        }

    def test_all_requested_outer_fold_counts_are_supported(self):
        frame = classification_frame()
        for folds in (2, 3, 5, 10):
            with self.subTest(folds=folds):
                result = run_benchmark(frame, self.config(n_splits=folds))
                self.assertEqual(result["n_splits"], folds)
                self.assertEqual(result["split_count"], folds)
                self.assertEqual(result["models"][0]["status"], "success")

    def test_custom_fold_count_and_class_feasibility_are_server_validated(self):
        frame = classification_frame()
        self.assertEqual(run_benchmark(frame, self.config(n_splits=7))["split_count"], 7)
        with self.assertRaisesRegex(ValueError, "Number of folds"):
            run_benchmark(frame, self.config(n_splits=21))
        rare = pd.DataFrame({"signal": range(24), "curve": np.arange(24) ** 2,
                             "target": ["a"] * 20 + ["b"] * 4})
        with self.assertRaisesRegex(ValueError, "smallest class has 4"):
            run_benchmark(rare, self.config(n_splits=5))

    def test_irrelevant_fold_count_is_not_applied_to_holdout(self):
        result = run_benchmark(classification_frame(), self.config(evaluation_method="holdout", n_splits=1))
        self.assertIsNone(result["n_splits"])
        self.assertEqual(result["models"][0]["status"], "success")

    def test_same_algorithm_instances_fit_independently_on_identical_outer_splits(self):
        tree_visualization.clear()
        instance_id = "cfg_12345678abcdef"
        config = self.config(
            algorithms=["logistic_regression"],
            algorithm_params={"logistic_regression": {"solver": "lbfgs", "max_iter": 300}},
            algorithm_instances=[{
                "instance_id": instance_id,
                "algorithm_id": "logistic_regression",
                "label": "SAGA alternate",
                "parameters": {"solver": "saga", "max_iter": 500},
            }],
        )
        result = run_benchmark(classification_frame(), config, artifact_owner="expansion03-test")
        self.assertEqual(len(result["models"]), 2)
        first, second = result["models"]
        self.assertEqual({model["algorithm_id"] for model in result["models"]}, {"logistic_regression"})
        self.assertEqual({model["configuration_instance_id"] for model in result["models"]}, {"logistic_regression", instance_id})
        self.assertEqual(first["status"], "success")
        self.assertEqual(second["status"], "success")
        self.assertEqual(second["configuration_label"], "SAGA alternate")
        self.assertTrue(all(model["inspection_available"] is True for model in result["models"]))
        split_rows = lambda model: [(row["fold"], row["row_index"]) for row in model["debug_predictions"]]
        self.assertEqual(split_rows(first), split_rows(second))
        self.assertNotEqual(first["algorithm_configuration"]["parameters"]["solver"], second["algorithm_configuration"]["parameters"]["solver"])
        self.assertEqual(result["estimated_fit_units"], 10)

    def test_instances_accept_separate_search_spaces_and_count_them(self):
        instance_id = "cfg_abcdefgh1234"
        config = self.config(
            algorithms=["logistic_regression"],
            algorithm_params={"logistic_regression": {"solver": "lbfgs"}},
            algorithm_instances=[{"instance_id": instance_id, "algorithm_id": "logistic_regression",
                                  "parameters": {"solver": "saga", "max_iter": 500}}],
            optimization={"method": "grid_search", "cv": 2, "n_iter": 2, "scoring": "accuracy",
                          "parameter_spaces": {"logistic_regression": {"C": [0.5, 1.0]}, instance_id: {"C": [0.25, 1.0]}}},
        )
        result = run_benchmark(classification_frame(), config)
        self.assertEqual(len(result["models"]), 2)
        self.assertTrue(all(model["status"] == "success" for model in result["models"]))
        self.assertGreater(result["estimated_fit_units"], 10)

    def test_repeated_cross_validation_keeps_instances_separate(self):
        result = run_benchmark(classification_frame(), self.config(
            algorithms=["decision_tree_clf"],
            evaluation_method="repeated_kfold", n_splits=2, repeats=2,
            algorithm_instances=[{"instance_id": "cfg_repeat12", "algorithm_id": "decision_tree_clf",
                                  "parameters": {"max_depth": 1}}],
        ))
        self.assertEqual(len(result["models"]), 2)
        self.assertEqual({item["configuration_instance_id"] for item in result["models"]}, {"decision_tree_clf", "cfg_repeat12"})
        self.assertTrue(all(item["status"] == "success" and len(item["repeat_results"]) == 2 for item in result["models"]))
        self.assertEqual(result["estimated_fit_units"], 8)

    def test_instance_validation_and_regression_are_preserved(self):
        config = self.config(algorithms=["logistic_regression"], algorithm_instances=[
            {"instance_id": "cfg_abcdefgh", "algorithm_id": "logistic_regression", "parameters": {}},
            {"instance_id": "cfg_abcdefgh", "algorithm_id": "logistic_regression", "parameters": {}},
        ])
        with self.assertRaisesRegex(ValueError, "unique"):
            run_benchmark(classification_frame(), config)
        result = run_benchmark(regression_frame(), self.config("regression", algorithms=["linear_regression"],
            algorithm_instances=[{"instance_id": "cfg_regression1", "algorithm_id": "linear_regression",
                                  "parameters": {"fit_intercept": False}}]))
        self.assertEqual(len(result["models"]), 2)
        self.assertTrue(all(model["status"] == "success" for model in result["models"]))

    def test_configuration_instances_survive_background_job_api_serialization(self):
        import app as flask_app
        import dataset_store

        client = flask_app.app.test_client()
        uploaded = client.post("/api/preview", data={
            "dataset": (io.BytesIO(b"x,target\n-4,a\n-3,a\n-2,a\n-1,a\n1,b\n2,b\n3,b\n4,b\n"), "expansion03.csv"),
            "paradigm": "supervised",
        }, content_type="multipart/form-data")
        self.assertEqual(uploaded.status_code, 200, uploaded.get_json())
        dataset_id = uploaded.get_json()["dataset_id"]
        self.addCleanup(dataset_store.remove_dataset, dataset_id)
        submitted = client.post("/api/jobs", json={"operation": "supervised", "payload": {
            "dataset_id": dataset_id,
            "config": {
                "task": "classification", "roles": {"x": "num", "target": "target_clf"},
                "algorithms": ["decision_tree_clf"], "evaluation_method": "holdout",
                "test_size": 0.25, "random_state": 42,
                "algorithm_params": {"decision_tree_clf": {"max_depth": 3}},
                "algorithm_instances": [{"instance_id": "cfg_jobtree1234", "algorithm_id": "decision_tree_clf",
                                          "label": "Shallow tree", "parameters": {"max_depth": 1}}],
            },
        }})
        self.assertEqual(submitted.status_code, 202, submitted.get_json())
        job_id = submitted.get_json()["job"]["job_id"]
        deadline = time.time() + 8
        state = None
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}?include_result=1").get_json()["job"]
            if state["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        self.assertEqual(state["status"], "completed", state.get("error"))
        models = state["result"]["models"]
        self.assertEqual(len(models), 2)
        self.assertEqual({model["configuration_instance_id"] for model in models}, {"decision_tree_clf", "cfg_jobtree1234"})
        self.assertTrue(all(model["status"] == "success" and model["inspection_available"] for model in models))
        for key in ("decision_tree_clf", "cfg_jobtree1234"):
            artifact = client.get(f"/api/visualizations/{state['result']['run_id']}/{key}?repeat=0&fold=1")
            self.assertEqual(artifact.status_code, 200, artifact.get_json())
            tree = artifact.get_json().get("tree", {})
            self.assertTrue(tree.get("nodes"), artifact.get_json())
            self.assertEqual(artifact.get_json().get("selected_tree_index"), 0)


if __name__ == "__main__":
    unittest.main()
