import io
import unittest

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import dataset_store
import model_store
from app import app
from core import explainability


def fitted_fixture(kind="linear", task="classification", multiclass=False):
    frame = pd.DataFrame({
        "signal": np.linspace(-2, 2, 48),
        "aux": np.tile([-1.0, 1.0, 0.5], 16),
        "target": ["high" if x > 0 else "low" for x in np.linspace(-2, 2, 48)],
    })
    transform = ColumnTransformer([("numeric", StandardScaler(), ["signal", "aux"])])
    if task == "regression":
        y = 1.8 * frame.signal - 0.4 * frame.aux
        estimator = LinearRegression()
    else:
        y = (pd.cut(frame.signal, [-np.inf, -0.7, 0.7, np.inf], labels=["low", "middle", "high"]).astype(str)
             if multiclass else frame.target)
        estimator = DecisionTreeClassifier(max_depth=3, random_state=42) if kind.startswith("tree") else LogisticRegression(random_state=42)
    pipeline = Pipeline([("preprocessor", transform), ("model", estimator)])
    pipeline.fit(frame[["signal", "aux"]], y)
    task_name = "regression" if task == "regression" else "classification"
    metadata = {
        "task": task_name, "learning_paradigm": "supervised", "algorithm_id": kind,
        "implementation_provenance": {"class": estimator.__class__.__name__},
        "feature_order": ["signal", "aux"], "transformed_feature_names": ["numeric__signal", "numeric__aux"],
        "features": [{"name": "signal", "type": "numeric"}, {"name": "aux", "type": "numeric"}],
        "dataset": {"id": "fixture"},
    }
    return pipeline, metadata, frame


class ExplainabilityTests(unittest.TestCase):
    def setUp(self):
        explainability.clear_cache()

    def test_tree_and_linear_shap_additivity_and_original_feature_mapping(self):
        for kind, task in (("tree", "classification"), ("linear", "classification"), ("linear", "regression")):
            with self.subTest(kind=kind, task=task):
                model, metadata, frame = fitted_fixture(kind, task)
                model_id = f"{kind}-{task}"
                result = explainability.explain_fitted_model("owner-a", model_id, model, metadata, frame, {
                    "method": "shap", "shap_method": "auto", "background_size": 16,
                    "explained_count": 1, "sample_index": 8, "max_features": 2,
                    "evaluation_budget": 32, "random_seed": 42,
                })
                sample = result["samples"][0]
                self.assertEqual({item["name"] for item in sample["features"]}, {"signal", "aux"})
                self.assertAlmostEqual(sample["baseline"] + sum(item["contribution"] for item in sample["features"]), sample["output_value"], places=5)
                self.assertEqual(sample["prediction"], model.predict(frame[["signal", "aux"]].iloc[[8]])[0])

    def test_model_agnostic_shap_and_lime_are_reproducible_and_bounded(self):
        model, metadata, frame = fitted_fixture("linear")
        shap_config = {"method": "shap", "shap_method": "model_agnostic", "background_size": 8,
                       "explained_count": 1, "sample_index": 5, "max_features": 2,
                       "evaluation_budget": 8, "random_seed": 42}
        first = explainability.explain_fitted_model("owner-a", "model", model, metadata, frame, shap_config)
        self.assertTrue(np.isfinite([x["contribution"] for x in first["samples"][0]["features"]]).all())
        self.assertLessEqual(first["prediction_rows"], explainability.MAX_PREDICTION_ROWS)
        lime_config = {**shap_config, "method": "lime", "perturbations": 120, "explained_count": 2}
        lime_first = explainability.explain_fitted_model("owner-a", "lime-model", model, metadata, frame, lime_config)
        self.assertEqual(lime_first["samples"][0]["prediction"], model.predict(frame[["signal", "aux"]].iloc[[5]])[0])
        self.assertEqual(len(lime_first["samples"]), 2)
        self.assertEqual(lime_first["samples"][0]["sample_index"], 5)
        self.assertTrue(np.isfinite(lime_first["samples"][0]["local_surrogate_prediction"]))
        self.assertIn("not causal", lime_first["interpretation"])
        explainability.clear_cache()
        lime_repeat = explainability.explain_fitted_model("owner-a", "lime-model", model, metadata, frame, lime_config)
        self.assertEqual(lime_first["samples"][0]["features"], lime_repeat["samples"][0]["features"])
        self.assertEqual([item["sample_index"] for item in lime_first["samples"]], [item["sample_index"] for item in lime_repeat["samples"]])
        regression_model, regression_metadata, regression_frame = fitted_fixture("linear-regression", "regression")
        regression_lime = explainability.explain_fitted_model("owner-a", "regression-lime", regression_model, regression_metadata, regression_frame, lime_config)
        self.assertEqual(regression_lime["output_space"], "target units")
        self.assertTrue(np.isfinite(regression_lime["samples"][0]["local_surrogate_prediction"]))

    def test_multiclass_tree_shap_selects_class_and_matches_its_probability(self):
        model, metadata, frame = fitted_fixture("tree-multiclass", multiclass=True)
        result = explainability.explain_fitted_model("owner-a", "tree-multiclass", model, metadata, frame, {
            "method": "shap", "shap_method": "tree", "background_size": 16, "explained_count": 1,
            "sample_index": 10, "max_features": 2, "evaluation_budget": 32, "random_seed": 42,
            "class_label": "low",
        })
        sample = result["samples"][0]
        self.assertEqual(result["selected_class"], "low")
        self.assertAlmostEqual(sample["baseline"] + sum(item["contribution"] for item in sample["features"]), sample["output_value"], places=5)
        self.assertAlmostEqual(sample["output_value"], model.predict_proba(frame[["signal", "aux"]].iloc[[10]])[0, list(model.classes_).index("low")], places=6)

    def test_cache_is_configuration_and_owner_scoped_and_invalid_budgets_are_rejected(self):
        model, metadata, frame = fitted_fixture("linear")
        config = {"method": "shap", "shap_method": "linear", "background_size": 8,
                  "explained_count": 1, "sample_index": 5, "max_features": 2,
                  "evaluation_budget": 8, "random_seed": 42, "class_label": "high"}
        first = explainability.explain_fitted_model("owner-a", "model", model, metadata, frame, config)
        self.assertTrue(explainability.explain_fitted_model("owner-a", "model", model, metadata, frame, config)["cached"])
        self.assertFalse(explainability.explain_fitted_model("owner-b", "model", model, metadata, frame, config)["cached"])
        other = {**config, "class_label": "low"}
        self.assertFalse(explainability.explain_fitted_model("owner-a", "model", model, metadata, frame, other)["cached"])
        self.assertNotEqual(first["selected_class"], explainability.explain_fitted_model("owner-a", "model", model, metadata, frame, other)["selected_class"])
        with self.assertRaisesRegex(explainability.ExplanationError, "evaluation_budget"):
            explainability.explain_fitted_model("owner-a", "other", model, metadata, frame, {**config, "shap_method": "model_agnostic", "evaluation_budget": 4})
        with self.assertRaisesRegex(explainability.ExplanationError, "feature cells"):
            explainability._estimate_shap_rows({"shap_method": "model_agnostic", "explained_count": 2, "background_size": 50, "evaluation_budget": 201}, 100)
        with self.assertRaisesRegex(explainability.ExplanationError, "TreeExplainer is unavailable"):
            explainability.explain_fitted_model("owner-a", "other-tree", model, metadata, frame, {**config, "shap_method": "tree"})

    def test_capability_matrix_covers_catalog_and_reports_missing_libraries(self):
        algorithms = [{"id": f"alg-{index}", "name": f"Algorithm {index}", "learning_paradigm": "supervised",
                       "task_type": "classification", "origin": "built-in", "implementation_metadata": {"class": "RandomForestClassifier"}}
                      for index in range(77)]
        result = explainability.capability_matrix(algorithms, {"shap": False, "lime": False})
        self.assertEqual(len(result["algorithms"]), 77)
        self.assertTrue(all(not row["supported"] and row["limitations"] for row in result["algorithms"]))


class ExplainabilityApiTests(unittest.TestCase):
    def setUp(self):
        explainability.clear_cache()
        model_store.clear()
        self.client = app.test_client()
        data = pd.DataFrame({"signal": np.linspace(-2, 2, 60), "aux": np.tile([-1.0, 1.0], 30),
                             "target": ["high" if x > 0 else "low" for x in np.linspace(-2, 2, 60)]})
        response = self.client.post("/api/preview", data={"paradigm": "supervised", "dataset": (io.BytesIO(data.to_csv(index=False).encode()), "explain.csv")}, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        self.dataset_id = response.json["dataset_id"]
        config = {"learning_paradigm": "supervised", "task": "classification",
                  "roles": {"signal": "num", "aux": "num", "target": "target_clf"},
                  "algorithms": ["decision_tree_clf"], "algorithm_params": {"decision_tree_clf": {"max_depth": 3}},
                  "evaluation_method": "stratified_kfold", "n_splits": 3, "repeats": 1,
                  "max_rows": "All rows", "random_state": 42,
                  "preprocessing": {"numeric_imputation": "median", "categorical_imputation": "most_frequent", "scaling": "standard", "encoding": "onehot"},
                  "feature_selection": {"method": "none"}, "optimization": None}
        trained = self.client.post("/api/models/train-final", json={"algorithm_id": "decision_tree_clf", "dataset_id": self.dataset_id, "config": config, "name": "Explanation API model"})
        self.assertEqual(trained.status_code, 201, trained.get_data(as_text=True))
        self.model_id = trained.json["model"]["model_id"]

    def tearDown(self):
        dataset_store.remove_dataset(self.dataset_id)
        model_store.clear()
        explainability.clear_cache()

    def test_api_matrix_and_owned_explicit_explanation_cache(self):
        catalog = self.client.get("/api/models").json
        self.assertEqual(len(catalog["explainability"]["algorithms"]), len(catalog["capabilities"]))
        request = {"config": {"method": "shap", "shap_method": "tree", "background_size": 12,
                              "explained_count": 1, "sample_index": 4, "max_features": 2,
                              "evaluation_budget": 32, "random_seed": 42, "class_label": "high"}}
        url = f"/api/models/{self.model_id}/explain"
        first = self.client.post(url, json=request)
        self.assertEqual(first.status_code, 200, first.get_data(as_text=True))
        self.assertFalse(first.json["cached"])
        second = self.client.post(url, json=request)
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json["cached"])
        self.assertEqual(app.test_client().post(url, json=request).status_code, 404)


if __name__ == "__main__":
    unittest.main()
