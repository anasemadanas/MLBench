import io
import unittest
import zipfile
from unittest.mock import patch

import pandas as pd
from sklearn.dummy import DummyClassifier

import app as app_module
import dataset_store
import model_store
from app import app
from core.common.optimization import workload_configuration_digest
from core.model_management import _json_value, capabilities


def classification_csv():
    rows = []
    for index in range(60):
        rows.append({
            "signal": index / 10,
            "aux": float(index % 7),
            "kind": "blue" if index % 2 else "red",
            "label": "positive" if index >= 30 else "negative",
        })
    return pd.DataFrame(rows).to_csv(index=False).encode()


def regression_csv():
    return pd.DataFrame([
        {"signal": index / 10, "aux": float(index % 5), "kind": "blue" if index % 2 else "red", "label": 1.7 * index / 10 - 0.4 * (index % 5)}
        for index in range(60)
    ]).to_csv(index=False).encode()


def supervised_config(task="classification", algorithm="logistic_regression"):
    target_role = "target_clf" if task == "classification" else "target_reg"
    return {
        "learning_paradigm": "supervised",
        "task": task,
        "roles": {"signal": "num", "aux": "num", "kind": "cat", "label": target_role},
        "algorithms": [algorithm],
        "algorithm_params": {algorithm: {}},
        "evaluation_method": "stratified_kfold" if task == "classification" else "kfold",
        "n_splits": 5,
        "repeats": 1,
        "max_rows": "All rows",
        "custom_max_rows": None,
        "random_state": 42,
        "preprocessing": {
            "numeric_imputation": "median", "categorical_imputation": "most_frequent",
            "scaling": "standard", "encoding": "onehot", "max_categories": 100,
        },
        "feature_selection": {"method": "none"},
        "optimization": None,
    }


class ModelManagementApiTests(unittest.TestCase):
    def setUp(self):
        model_store.clear()
        self.client = app.test_client()
        upload = self.client.post(
            "/api/preview",
            data={"paradigm": "supervised", "dataset": (io.BytesIO(classification_csv()), "model-test.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload.status_code, 200, upload.get_data(as_text=True))
        self.dataset_id = upload.json["dataset_id"]

    def tearDown(self):
        dataset_store.remove_dataset(self.dataset_id)
        model_store.clear()

    def train(self, config=None, algorithm="logistic_regression", name="API test model"):
        return self.client.post("/api/models/train-final", json={
            "algorithm_id": algorithm,
            "dataset_id": self.dataset_id,
            "config": config or supervised_config(algorithm=algorithm),
            "name": name,
            "description": "small integration fixture",
        })

    def test_one_request_catalog_lists_all_algorithms_and_truthful_capabilities(self):
        manager_page = self.client.get("/model-manager.html")
        self.assertEqual(manager_page.status_code, 200)
        self.assertIn(b"Model Manager", manager_page.data)
        manager_page.close()
        response = self.client.get("/api/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json["capabilities"]), 139)
        optional_available = sum(item["availability"] == "available" and item["id"] in {
            "xgboost_clf", "xgboost_reg", "lightgbm_clf", "lightgbm_reg",
            "catboost_clf", "catboost_reg", "ebm_clf", "ebm_reg",
        } for item in response.json["capabilities"])
        supported = [item for item in response.json["capabilities"] if item["model_export_supported"]]
        self.assertEqual(len(supported), 71 + optional_available)
        svc = next(item for item in supported if item["algorithm_id"] == "svm")
        self.assertFalse(svc["probability_supported"])
        self.assertFalse(svc["anomaly_scoring_method"])
        self.assertTrue(next(item for item in response.json["capabilities"] if item["algorithm_id"] == "one_class_svm")["anomaly_scoring_method"])
        self.assertTrue(next(item for item in supported if item["algorithm_id"] == "categorical_id3")["prediction_supported"])
        self.assertTrue(any(item["learning_paradigm"] == "reinforcement" and not item["prediction_supported"] for item in response.json["capabilities"]))

    def test_classification_round_trip_schema_batch_order_export_and_session_isolation(self):
        trained = self.train()
        self.assertEqual(trained.status_code, 201, trained.get_data(as_text=True))
        model = trained.json["model"]
        self.assertEqual(model["task"], "classification")
        self.assertEqual(model["dataset"]["id"], self.dataset_id)
        self.assertIn("scipy", model["runtime_versions"])
        self.assertEqual(model["preprocessing_configuration"]["resolved_encoding"], "onehot")
        self.assertEqual([item["name"] for item in model["features"]], model["feature_order"])
        self.assertNotIn("label", model["feature_order"])

        single = self.client.post(f"/api/models/{model['model_id']}/predict", json={"values": {"kind": "blue", "aux": 2, "signal": 1.5}})
        self.assertEqual(single.status_code, 200, single.get_data(as_text=True))
        self.assertEqual(set(single.json["class_probabilities"]), {"negative", "positive"})

        batch_csv = pd.DataFrame([
            {"kind": "blue", "aux": 2, "signal": 1.5, "label": "positive"},
            {"kind": "red", "aux": 3, "signal": 4.2, "label": "negative"},
        ]).to_csv(index=False).encode()
        batch = self.client.post(
            f"/api/models/{model['model_id']}/predict-batch",
            data={"dataset": (io.BytesIO(batch_csv), "batch.csv"), "target_column": "label", "include_features": "true"},
            content_type="multipart/form-data",
        )
        self.assertEqual(batch.status_code, 200, batch.get_data(as_text=True))
        self.assertEqual([row["row"] for row in batch.json["rows"]], [1, 2])
        self.assertEqual([row["actual"] for row in batch.json["rows"]], ["positive", "negative"])
        self.assertEqual(batch.json["class_order"], ["negative", "positive"])
        self.assertEqual(batch.json["rows"][0]["features"], {"signal": 1.5, "aux": 2.0, "kind": "blue"})
        self.assertIn("positive", batch.json["rows"][0]["decision_scores"])

        excel = io.BytesIO()
        pd.DataFrame([{"signal": 0.3, "aux": 1, "kind": "blue"}, {"signal": 4.1, "aux": 4, "kind": "red"}]).to_excel(excel, index=False, engine="openpyxl")
        excel_result = self.client.post(
            f"/api/models/{model['model_id']}/predict-batch",
            data={"dataset": (io.BytesIO(excel.getvalue()), "batch.xlsx")},
            content_type="multipart/form-data",
        )
        self.assertEqual(excel_result.status_code, 200, excel_result.get_data(as_text=True))
        self.assertEqual(excel_result.json["row_count"], 2)
        self.assertNotIn("features", excel_result.json["rows"][0])

        expanded_workbook = io.BytesIO()
        with zipfile.ZipFile(expanded_workbook, "w", compression=zipfile.ZIP_DEFLATED) as workbook:
            workbook.writestr("expanded.xml", b"0" * (32 * 1024 * 1024 + 1))
        rejected_workbook = self.client.post(
            f"/api/models/{model['model_id']}/predict-batch",
            data={"dataset": (io.BytesIO(expanded_workbook.getvalue()), "expanded.xlsx")},
            content_type="multipart/form-data",
        )
        self.assertEqual(rejected_workbook.status_code, 413)

        downloaded = self.client.get(f"/api/models/{model['model_id']}/download")
        self.assertEqual(downloaded.status_code, 200)
        original = self.client.post(f"/api/models/{model['model_id']}/predict", json={"values": {"signal": 1.5, "aux": 2, "kind": "blue"}}).json
        import pickle
        restored = pickle.loads(downloaded.data)
        restored_prediction = restored.predict(pd.DataFrame([{"signal": 1.5, "aux": 2, "kind": "blue"}]))[0]
        self.assertEqual(restored_prediction, original["prediction"])

        other_client = app.test_client()
        self.assertEqual(other_client.get(f"/api/models/{model['model_id']}").status_code, 404)
        self.assertEqual(other_client.get(f"/api/models/{model['model_id']}/download").status_code, 404)
        self.assertEqual(other_client.get("/api/models").json["models"], [])
        self.assertIn(other_client.post("/api/models/import", data=b"malicious pickle").status_code, {404, 405})
        self.assertEqual(self.client.get("/api/models/../../uploads/test.pkl").status_code, 404)

        updated = self.client.patch(f"/api/models/{model['model_id']}", json={"name": "Renamed", "description": "updated"})
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json["model"]["name"], "Renamed")
        self.assertEqual(self.client.delete(f"/api/models/{model['model_id']}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/models/{model['model_id']}").status_code, 404)

    def test_final_model_prediction_reuses_fitted_preprocessing_for_unseen_categories(self):
        from core.common.preprocessing import BoundedPCA, BoundedQuantileTransformer

        config = supervised_config()
        config["preprocessing"] = {
            "numeric_imputation": "median", "categorical_imputation": "most_frequent",
            "encoding": "frequency", "missing_indicators": True,
            "numeric_transform": "quantile", "quantile_n_quantiles": 20,
            "feature_extraction": "pca", "feature_components": 2,
        }
        fit_counts = {"pca": 0, "quantile": 0}
        original_pca = BoundedPCA.fit_transform
        original_quantile = BoundedQuantileTransformer.fit_transform

        def count_pca(transformer, *args, **kwargs):
            fit_counts["pca"] += 1
            return original_pca(transformer, *args, **kwargs)

        def count_quantile(transformer, *args, **kwargs):
            fit_counts["quantile"] += 1
            return original_quantile(transformer, *args, **kwargs)

        with patch.object(BoundedPCA, "fit_transform", new=count_pca), patch.object(
            BoundedQuantileTransformer, "fit_transform", new=count_quantile,
        ):
            trained = self.train(config)
            self.assertEqual(trained.status_code, 201, trained.get_data(as_text=True))
            self.assertEqual(fit_counts, {"pca": 1, "quantile": 1})
            model_id = trained.json["model"]["model_id"]
            prediction = self.client.post(
                f"/api/models/{model_id}/predict",
                json={"values": {"signal": 1.5, "aux": 2.0, "kind": "never-seen"}},
            )
            self.assertEqual(prediction.status_code, 200, prediction.get_data(as_text=True))
            self.assertIn(prediction.json["prediction"], {"negative", "positive"})
            self.assertEqual(fit_counts, {"pca": 1, "quantile": 1}, "prediction must only transform, never refit")
        self.assertEqual(self.client.delete(f"/api/models/{model_id}").status_code, 200)

    def test_hashed_categorical_buckets_keep_model_identity_prediction_and_export_contract(self):
        from core.common.preprocessing import CategoricalHashEncoder

        config = supervised_config(algorithm="decision_tree_clf")
        config["preprocessing"] = {
            "encoding": "hashing", "hashing_features": 64,
            "numeric_imputation": "median", "categorical_imputation": "most_frequent",
        }
        fit_rows = []
        original_fit = CategoricalHashEncoder.fit

        def count_fit(encoder, values, *args, **kwargs):
            fit_rows.append(int(values.shape[0]))
            return original_fit(encoder, values, *args, **kwargs)

        with patch.object(CategoricalHashEncoder, "fit", new=count_fit):
            trained = self.train(config, algorithm="decision_tree_clf")
            self.assertEqual(trained.status_code, 201, trained.get_data(as_text=True))
            self.assertEqual(fit_rows, [60])
            model = trained.json["model"]
            model_id = model["model_id"]
            names = model["transformed_feature_names"]
            self.assertEqual(len(names), 66)
            self.assertIn("categorical__hash_bucket_0", names)
            self.assertFalse(any("kind=" in name for name in names))

            prediction = self.client.post(
                f"/api/models/{model_id}/predict",
                json={"values": {"signal": 1.5, "aux": 2.0, "kind": "category-not-seen-at-training"}},
            )
            self.assertEqual(prediction.status_code, 200, prediction.get_data(as_text=True))
            batch_frame = pd.DataFrame([
                {"signal": 1.5, "aux": 2.0, "kind": "category-not-seen-at-training"},
                {"signal": 4.0, "aux": 1.0, "kind": "another-unseen-category"},
            ])
            batch = self.client.post(f"/api/models/{model_id}/predict-batch", data={
                "dataset": (io.BytesIO(batch_frame.to_csv(index=False).encode()), "hash-batch.csv"),
            }, content_type="multipart/form-data")
            self.assertEqual(batch.status_code, 200, batch.get_data(as_text=True))
            self.assertEqual(batch.json["row_count"], 2)
            inspection = self.client.get(f"/api/models/{model_id}?include_inspection=true")
            self.assertEqual(inspection.status_code, 200, inspection.get_data(as_text=True))
            tree_data = inspection.json["inspection"]["tree_data"]
            self.assertTrue(all("hash_bucket_" in item["feature"] for item in tree_data["feature_importances"]))
            exported = self.client.get(f"/api/models/{model_id}/download")
            self.assertEqual(exported.status_code, 200)
            self.assertGreater(len(exported.data), 0)
            self.assertEqual(fit_rows, [60], "prediction, inspection, and export must not refit hashing")
            self.assertEqual(self.client.delete(f"/api/models/{model_id}").status_code, 200)

    def test_workload_confirmation_is_configuration_bound_and_hard_limit_remains(self):
        config = supervised_config()
        with patch("core.model_management.estimated_total_model_fits", return_value=6000):
            confirmation = self.train(config)
        self.assertEqual(confirmation.status_code, 409)
        self.assertEqual(confirmation.json["code"], "workload_confirmation_required")
        self.assertEqual(model_store.stats()["models"], 0)
        config["workload_confirmation"] = {
            "accepted": True,
            "estimated_fit_units": 6000,
            "configuration_digest": workload_configuration_digest(config),
        }
        with patch("core.model_management.estimated_total_model_fits", return_value=6000):
            accepted = self.train(config)
        self.assertEqual(accepted.status_code, 201, accepted.get_data(as_text=True))
        model_store.clear()

        config["workload_confirmation"]["estimated_fit_units"] = 15001
        with patch("core.model_management.estimated_total_model_fits", return_value=15001):
            rejected = self.train(config)
        self.assertGreaterEqual(rejected.status_code, 400)
        self.assertEqual(model_store.stats()["models"], 0)

    def test_expansion04_final_models_predict_export_and_delete(self):
        cases = [
            ("extra_tree_clf", "classification"), ("perceptron", "classification"),
            ("nearest_centroid", "classification"), ("radius_neighbors_clf", "classification"),
            ("extra_tree_reg", "regression"), ("radius_neighbors_reg", "regression"),
            ("poisson_reg", "regression"), ("gamma_reg", "regression"),
            ("tweedie_reg", "regression"), ("quantile_reg", "regression"),
            ("ransac_reg", "regression"), ("theil_sen_reg", "regression"),
        ]
        regression_upload = self.client.post(
            "/api/preview",
            data={"paradigm": "supervised", "dataset": (io.BytesIO(pd.DataFrame([
                {"signal": i / 10, "aux": float(i % 5), "kind": "blue" if i % 2 else "red", "label": 0.5 + i / 10}
                for i in range(60)
            ]).to_csv(index=False).encode()), "exp04-final-reg.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(regression_upload.status_code, 200, regression_upload.get_data(as_text=True))
        regression_dataset_id = regression_upload.json["dataset_id"]
        try:
            for algorithm_id, task in cases:
                # Prediction quotas are session-scoped; reset only the test limiter between independent cases.
                app_module._AUTH_ATTEMPTS.clear()
                dataset_id = self.dataset_id if task == "classification" else regression_dataset_id
                config = supervised_config(task, algorithm_id)
                if algorithm_id.startswith("radius_neighbors"):
                    config["algorithm_params"][algorithm_id] = {"radius": 100.0}
                response = self.client.post("/api/models/train-final", json={
                    "algorithm_id": algorithm_id, "dataset_id": dataset_id, "config": config,
                    "name": f"Expansion 04 {algorithm_id}", "description": "Sequential API integration fixture",
                })
                self.assertEqual(response.status_code, 201, f"{algorithm_id}: {response.get_data(as_text=True)}")
                model = response.json["model"]
                self.assertEqual(model["algorithm_id"], algorithm_id)
                self.assertEqual(model["task"], task)
                model_id = model["model_id"]
                retained = self.client.get(f"/api/models/{model_id}")
                self.assertEqual(retained.status_code, 200, f"{algorithm_id}: {retained.get_data(as_text=True)}")

                single = self.client.post(f"/api/models/{model_id}/predict", json={"values": {"signal": 1.5, "aux": 2.0, "kind": "blue"}})
                self.assertEqual(single.status_code, 200, f"{algorithm_id}: {single.get_data(as_text=True)}")
                self.assertEqual(single.json["algorithm_id"], algorithm_id)
                self.assertIn("prediction", single.json)
                if task == "classification":
                    if algorithm_id in {"extra_tree_clf", "radius_neighbors_clf"}:
                        self.assertIn("class_probabilities", single.json)
                    else:
                        self.assertTrue(single.json.get("probability_unavailable_reason") or "class_probabilities" in single.json)

                batch_frame = pd.DataFrame([{"signal": 1.5, "aux": 2.0, "kind": "blue"}, {"signal": 2.0, "aux": 1.0, "kind": "red"}])
                batch = self.client.post(f"/api/models/{model_id}/predict-batch", data={
                    "dataset": (io.BytesIO(batch_frame.to_csv(index=False).encode()), "exp04-batch.csv")
                }, content_type="multipart/form-data")
                self.assertEqual(batch.status_code, 200, f"{algorithm_id}: {batch.get_data(as_text=True)}")
                self.assertEqual(batch.json["row_count"], 2)
                self.assertEqual(len(batch.json["rows"]), 2)

                exported = self.client.get(f"/api/models/{model_id}/download")
                self.assertEqual(exported.status_code, 200, algorithm_id)
                self.assertGreater(len(exported.data), 0)
                if algorithm_id in {"extra_tree_clf", "extra_tree_reg"}:
                    detail = self.client.get(f"/api/models/{model_id}?include_inspection=true")
                    self.assertEqual(detail.status_code, 200, detail.get_data(as_text=True))
                    self.assertIn("tree", detail.json["inspection"].get("available_sections", []))
                    self.assertEqual(detail.json["inspection"]["tree_data"]["task"], task)
                    self.assertTrue(detail.json["inspection"]["tree_data"]["trees"][0]["nodes"])
                    self.assertEqual(detail.json["inspection"]["estimator_class"].split(".")[-1],
                                     "ExtraTreeClassifier" if task == "classification" else "ExtraTreeRegressor")
                deleted = self.client.delete(f"/api/models/{model_id}")
                self.assertEqual(deleted.status_code, 200, algorithm_id)
                self.assertEqual(self.client.get(f"/api/models/{model_id}").status_code, 404)
        finally:
            dataset_store.remove_dataset(regression_dataset_id)

    def test_radius_neighbors_no_neighbor_prediction_is_explicit(self):
        upload = self.client.post("/api/preview", data={
            "paradigm": "supervised", "dataset": (io.BytesIO(regression_csv()), "radius-reg.csv")
        }, content_type="multipart/form-data")
        self.assertEqual(upload.status_code, 200)
        regression_id = upload.json["dataset_id"]
        for algorithm_id, task in (("radius_neighbors_clf", "classification"), ("radius_neighbors_reg", "regression")):
            config = supervised_config(task, algorithm_id)
            config["algorithm_params"][algorithm_id] = {"radius": 0.000001}
            trained = self.client.post("/api/models/train-final", json={
                "algorithm_id": algorithm_id,
                "dataset_id": self.dataset_id if task == "classification" else regression_id,
                "config": config, "name": algorithm_id, "description": "no-neighbor check",
            })
            self.assertEqual(trained.status_code, 201, trained.get_data(as_text=True))
            model_id = trained.json["model"]["model_id"]
            result = self.client.post(f"/api/models/{model_id}/predict", json={
                "values": {"signal": 10000.0, "aux": 10000.0, "kind": "unseen"},
            })
            self.assertEqual(result.status_code, 400)
            self.assertIn("no training neighbors", result.json["error"].lower())
            self.assertEqual(self.client.delete(f"/api/models/{model_id}").status_code, 200)
        dataset_store.remove_dataset(regression_id)

    def test_regression_prediction_and_custom_categorical_model(self):
        regression_upload = self.client.post(
            "/api/preview",
            data={"paradigm": "supervised", "dataset": (io.BytesIO(regression_csv()), "regression-test.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(regression_upload.status_code, 200)
        regression_id = regression_upload.json["dataset_id"]
        try:
            config = supervised_config("regression", "linear_regression")
            config["roles"]["kind"] = "cat"
            result = self.client.post("/api/models/train-final", json={
                "algorithm_id": "linear_regression", "dataset_id": regression_id,
                "config": config, "name": "Regression API model",
            })
            self.assertEqual(result.status_code, 201, result.get_data(as_text=True))
            model_id = result.json["model"]["model_id"]
            prediction = self.client.post(f"/api/models/{model_id}/predict", json={"values": {"signal": 2.2, "aux": 1, "kind": "blue"}})
            self.assertEqual(prediction.status_code, 200, prediction.get_data(as_text=True))
            self.assertIsInstance(prediction.json["prediction"], (float, int))
            self.assertNotIn("class_probabilities", prediction.json)

            custom = self.train(algorithm="categorical_id3", name="Categorical ID3 final model")
            self.assertEqual(custom.status_code, 201, custom.get_data(as_text=True))
            custom_id = custom.json["model"]["model_id"]
            self.assertEqual(custom.json["model"]["preprocessing_configuration"]["resolved_encoding"], "not_applied_to_categorical_frame")
            custom_prediction = self.client.post(f"/api/models/{custom_id}/predict", json={"values": {"signal": 1.5, "aux": 2, "kind": "blue"}})
            self.assertEqual(custom_prediction.status_code, 200, custom_prediction.get_data(as_text=True))
            self.assertIn(custom_prediction.json["prediction"], {"positive", "negative"})
        finally:
            dataset_store.remove_dataset(regression_id)

    def test_final_search_uses_internal_cv_and_records_refit_procedure(self):
        config = supervised_config()
        config["optimization"] = {
            "method": "grid_search", "cv": 3, "n_iter": 2,
            "scoring": "accuracy",
            "parameter_spaces": {"logistic_regression": {"fit_intercept": [True, False]}},
        }
        result = self.train(config, name="Tuned final model")
        self.assertEqual(result.status_code, 201, result.get_data(as_text=True))
        details = result.json["model"]["final_tuning"]
        self.assertEqual(details["candidate_count"], 2)
        self.assertEqual(details["cv"], 3)
        self.assertIn("refit on all selected training rows", details["procedure"])
        self.assertNotIn("outer-test", details["procedure"].lower().replace("no outer-test", ""))


class ModelManagementUnitTests(unittest.TestCase):
    def setUp(self):
        model_store.clear()

    def tearDown(self):
        model_store.clear()

    def test_capability_helper_matches_discovery(self):
        records = capabilities()
        self.assertEqual(len(records), 139)
        optional_available = sum(item["availability"] == "available" for item in records if item["algorithm_id"] in {
            "xgboost_clf", "xgboost_reg", "lightgbm_clf", "lightgbm_reg",
            "catboost_clf", "catboost_reg", "ebm_clf", "ebm_reg",
        })
        self.assertEqual(sum(item["prediction_supported"] for item in records), 71 + optional_available)
        self.assertFalse(next(item for item in records if item["algorithm_id"] == "svm")["probability_supported"])
        with self.assertRaises(ValueError):
            _json_value(float("nan"))

    def test_model_storage_limits_and_expiration(self):
        with patch.object(model_store, "MAX_MODELS_PER_SESSION", 1):
            first = model_store.save("owner-a", DummyClassifier(), {"name": "one"})
            with self.assertRaises(model_store.ModelStoreError):
                model_store.save("owner-a", DummyClassifier(), {"name": "two"})
            self.assertIsNotNone(model_store.get("owner-a", first["model_id"]))
        with patch.object(model_store, "MAX_ARTIFACT_BYTES", 32):
            with self.assertRaises(model_store.ModelStoreError):
                model_store.save("owner-b", DummyClassifier(), {"name": "oversized"})
        model_store.clear()
        with patch.object(model_store, "MAX_TOTAL_ARTIFACT_BYTES", 1):
            with self.assertRaises(model_store.ModelStoreError):
                model_store.save("owner-b", DummyClassifier(), {"name": "aggregate limit"})
        item = model_store.save("owner-a", DummyClassifier(), {"name": "expires"})
        model_store._STORE[item["model_id"]]["created_monotonic"] -= 10
        with patch.object(model_store, "MODEL_TTL_SECONDS", 1):
            self.assertIsNone(model_store.get("owner-a", item["model_id"]))
            self.assertEqual(model_store.stats()["models"], 0)


if __name__ == "__main__":
    unittest.main()

