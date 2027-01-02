import importlib.util
import io
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import run_benchmark
from core.discovery import discover, load_algorithm
from core.model_inspection import inspect_fitted
from core.common.optimization import validate_specialized_estimator_work
from app import app
import dataset_store
import model_store


class OptionalSupervisedRegistryTests(unittest.TestCase):
    def test_optional_estimators_are_registered_without_being_required_for_core_availability(self):
        catalog = discover(refresh=True)
        by_id = {item["id"]: item for item in catalog["algorithms"]}
        self.assertEqual(len(by_id), 139)
        self.assertEqual(catalog["diagnostics"], [])
        for algorithm_id, module_name in {
            "xgboost_clf": "xgboost", "xgboost_reg": "xgboost",
            "lightgbm_clf": "lightgbm", "lightgbm_reg": "lightgbm",
            "catboost_clf": "catboost", "catboost_reg": "catboost",
            "ebm_clf": "interpret", "ebm_reg": "interpret",
        }.items():
            item = by_id[algorithm_id]
            self.assertEqual(item["implementation_status"], "implemented")
            self.assertIn(item["availability"], {"available", "unavailable"})
            self.assertEqual(item["availability"] == "available", importlib.util.find_spec(module_name) is not None)
            if item["availability"] == "unavailable":
                with self.assertRaisesRegex(ValueError, "requirements-"):
                    load_algorithm(algorithm_id)


@unittest.skipUnless(
    all(importlib.util.find_spec(name) is not None for name in ("xgboost", "lightgbm", "catboost", "interpret")),
    "Optional supervised backend packages are absent",
)
class OptionalSupervisedRuntimeTests(unittest.TestCase):
    def test_native_models_run_in_benchmark_with_string_labels_and_regression_targets(self):
        rows = 48
        features = pd.DataFrame({"x": np.arange(rows, dtype=float), "z": np.arange(rows, dtype=float) % 5})
        labels = np.array(["rare" if index % 4 == 0 else "common" for index in range(rows)])
        regression = np.arange(rows, dtype=float) + (np.arange(rows) % 3)
        cases = [
            ("xgboost_clf", "classification", labels, {"n_estimators": 8}),
            ("lightgbm_clf", "classification", labels, {"n_estimators": 8}),
            ("catboost_clf", "classification", labels, {"iterations": 8}),
            ("ebm_clf", "classification", labels, {"max_rounds": 12, "outer_bags": 1}),
            ("xgboost_reg", "regression", regression, {"n_estimators": 8}),
            ("lightgbm_reg", "regression", regression, {"n_estimators": 8}),
            ("catboost_reg", "regression", regression, {"iterations": 8}),
            ("ebm_reg", "regression", regression, {"max_rounds": 12, "outer_bags": 1}),
        ]
        for algorithm_id, task, target, parameters in cases:
            with self.subTest(algorithm=algorithm_id):
                metadata, module = load_algorithm(algorithm_id)
                estimator = module.create_estimator({**metadata["default_parameters"], **parameters})
                clone(estimator)
                model = make_pipeline(StandardScaler(), estimator).fit(features, target)
                self.assertEqual(model.predict(features.iloc[:4]).shape, (4,))
                if task == "classification":
                    self.assertEqual(model.predict_proba(features.iloc[:4]).shape, (4, 2))

                frame = features.copy()
                frame["target"] = target
                config = {
                    "task": task,
                    "roles": {"x": "num", "z": "num", "target": "target_clf" if task == "classification" else "target_reg"},
                    "algorithms": [algorithm_id],
                    "algorithm_params": {algorithm_id: parameters},
                    "evaluation_method": "stratified_kfold" if task == "classification" else "kfold",
                    "n_splits": 3,
                    "random_state": 17,
                }
                result = run_benchmark(frame, config)
                self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))

        search_frame = features.copy()
        search_frame["target"] = labels
        searched = run_benchmark(search_frame, {
            "task": "classification", "roles": {"x": "num", "z": "num", "target": "target_clf"},
            "algorithms": ["xgboost_clf"], "algorithm_params": {"xgboost_clf": {"n_estimators": 6}},
            "evaluation_method": "stratified_kfold", "n_splits": 3, "random_state": 23,
            "optimization": {"method": "grid_search", "cv": 2, "parameter_spaces": {"xgboost_clf": {"max_depth": [2, 3]}}},
        })
        self.assertEqual(searched["models"][0]["status"], "success", searched["models"][0].get("error"))

    def test_final_model_api_training_prediction_export_and_delete(self):
        client = app.test_client()
        model_store.clear()
        dataset_ids = []
        try:
            for task, ids in (
                ("classification", ("xgboost_clf", "lightgbm_clf", "catboost_clf", "ebm_clf")),
                ("regression", ("xgboost_reg", "lightgbm_reg", "catboost_reg", "ebm_reg")),
            ):
                rows = []
                for index in range(48):
                    target = ("positive" if index % 4 else "negative") if task == "classification" else float(index) + index % 3
                    rows.append({"x": float(index), "z": float(index % 5), "target": target})
                frame = pd.DataFrame(rows)
                upload = client.post(
                    "/api/preview",
                    data={"paradigm": "supervised", "dataset": (io.BytesIO(frame.to_csv(index=False).encode()), "optional-supervised-backends.csv")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(upload.status_code, 200, upload.get_data(as_text=True))
                dataset_id = upload.json["dataset_id"]
                dataset_ids.append(dataset_id)
                for algorithm_id in ids:
                    params = {"max_rounds": 8, "outer_bags": 1} if algorithm_id.startswith("ebm_") else {"iterations": 8} if algorithm_id.startswith("catboost_") else {"n_estimators": 8}
                    config = {
                        "learning_paradigm": "supervised", "task": task,
                        "roles": {"x": "num", "z": "num", "target": "target_clf" if task == "classification" else "target_reg"},
                        "algorithms": [algorithm_id], "algorithm_params": {algorithm_id: params},
                        "evaluation_method": "stratified_kfold" if task == "classification" else "kfold",
                        "n_splits": 3, "max_rows": "All rows", "random_state": 17,
                        "preprocessing": {"numeric_imputation": "median", "scaling": "standard", "encoding": "onehot"},
                        "feature_selection": {"method": "none"}, "optimization": None,
                    }
                    trained = client.post("/api/models/train-final", json={"algorithm_id": algorithm_id, "dataset_id": dataset_id, "config": config, "name": algorithm_id})
                    self.assertEqual(trained.status_code, 201, trained.get_data(as_text=True))
                    model_id = trained.json["model"]["model_id"]
                    prediction = client.post(f"/api/models/{model_id}/predict", json={"values": {"x": 12.0, "z": 2.0}})
                    self.assertEqual(prediction.status_code, 200, prediction.get_data(as_text=True))
                    if task == "classification":
                        self.assertEqual(set(prediction.json["class_probabilities"]), {"negative", "positive"})
                    exported = client.get(f"/api/models/{model_id}/download")
                    self.assertEqual(exported.status_code, 200)
                    self.assertGreater(len(exported.data), 0)
                    deleted = client.delete(f"/api/models/{model_id}")
                    self.assertEqual(deleted.status_code, 200, deleted.get_data(as_text=True))
        finally:
            for dataset_id in dataset_ids:
                dataset_store.remove_dataset(dataset_id)
            model_store.clear()

    def test_ebm_inspection_reads_retained_terms_without_refitting(self):
        metadata, module = load_algorithm("ebm_clf")
        estimator = module.create_estimator({**metadata["default_parameters"], "max_rounds": 8, "outer_bags": 1})
        X = np.arange(40, dtype=float).reshape(20, 2)
        y = np.array(["a", "b"] * 10)
        estimator.fit(X, y)
        summary = inspect_fitted(estimator, ["first", "second"], algorithm_id="ebm_clf", provenance=metadata["implementation_metadata"])
        terms = summary["inspection"]["explainable_boosting_terms"]
        self.assertGreater(terms["term_count"], 0)
        self.assertTrue(terms["terms"])

    def test_external_boosting_resource_guard_rejects_extreme_fit_before_training(self):
        with self.assertRaisesRegex(ValueError, "estimated boosting work"):
            validate_specialized_estimator_work(
                ["xgboost_clf"], {"xgboost_clf": {"n_estimators": 1_000_000}},
                rows=5_000, features=100,
            )
