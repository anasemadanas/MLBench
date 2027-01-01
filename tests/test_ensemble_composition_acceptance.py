import io
import json
import unittest
from unittest.mock import patch

import dataset_store
from app import app
from core.common.cost_metadata import cost_metadata
from core.common.optimization import model_fit_units
from core.discovery import discover, load_algorithm
from core.execution.supervised_factory import create_builtin_model
from core.parameter_validation import validate_algorithm_parameters
from sklearn.linear_model import LogisticRegression


class EnsembleCompositionAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = []

    def tearDown(self):
        for dataset_id in self.dataset_ids:
            dataset_store.remove_dataset(dataset_id)

    def _upload(self, csv_text, filename):
        response = self.client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(csv_text.encode("utf-8")), filename), "paradigm": "supervised"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids.append(dataset_id)
        return dataset_id

    def _run(self, dataset_id, task, target_role, algorithm_id, parameters=None):
        config = {
            "learning_paradigm": "supervised", "task": task,
            "roles": {"x1": "num", "x2": "num", "target": target_role},
            "algorithms": [algorithm_id], "evaluation_method": "holdout",
            "test_size": 0.2, "random_state": 42,
        }
        if parameters is not None:
            config["algorithm_params"] = {algorithm_id: parameters}
        response = self.client.post(
            "/api/benchmark",
            data={"dataset_id": dataset_id, "config": json.dumps(config)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["models"][0]

    def test_default_and_custom_stacking_classifier_compositions_execute_through_api(self):
        rows = [f"{index},{index % 3},{'yes' if index % 2 else 'no'}" for index in range(40)]
        dataset_id = self._upload("x1,x2,target\n" + "\n".join(rows), "stacking-classification.csv")

        classifier = self._run(dataset_id, "classification", "target_clf", "logistic_regression")
        self.assertEqual(classifier["status"], "success", classifier.get("error"))

        default_model = self._run(dataset_id, "classification", "target_clf", "stacking_clf")
        self.assertEqual(default_model["status"], "success", default_model.get("error"))
        defaults = validate_algorithm_parameters(
            {item["id"]: item for item in discover(refresh=True)["algorithms"]}["stacking_clf"], {},
        )
        self.assertEqual(defaults["base_estimators"], ["logistic_regression", "extra_trees_clf", "naive_bayes"])

        selected = ["logistic_regression", "decision_tree_clf", "naive_bayes"]
        custom_model = self._run(dataset_id, "classification", "target_clf", "stacking_clf", {
            "base_estimators": selected, "cv": 2,
        })
        self.assertEqual(custom_model["status"], "success", custom_model.get("error"))
        self.assertEqual(json.loads(json.dumps({"base_estimators": selected}))["base_estimators"], selected)

    def test_voting_and_stacking_regression_compositions_execute_through_api(self):
        rows = [f"{index},{index % 5},{2 * index + (index % 3) * 0.25}" for index in range(40)]
        dataset_id = self._upload("x1,x2,target\n" + "\n".join(rows), "ensemble-regression.csv")
        regressor = self._run(dataset_id, "regression", "target_reg", "linear_regression")
        voting = self._run(dataset_id, "regression", "target_reg", "voting_reg", {
            "base_estimators": ["ridge_regression", "linear_regression"],
        })
        stacking = self._run(dataset_id, "regression", "target_reg", "stacking_reg", {
            "base_estimators": ["ridge_regression", "decision_tree_reg", "knn_reg"],
            "n_neighbors": 3, "cv": 2,
        })
        self.assertEqual(regressor["status"], "success", regressor.get("error"))
        self.assertEqual(voting["status"], "success", voting.get("error"))
        self.assertEqual(stacking["status"], "success", stacking.get("error"))

    def test_invalid_composition_values_are_rejected_and_stacking_cv_is_checked_before_fit(self):
        catalog = {item["id"]: item for item in discover(refresh=True)["algorithms"]}
        metadata = catalog["stacking_clf"]
        for value, expected in (
            (["logistic_regression", "unknown_estimator"], "2–4 distinct supported estimator IDs"),
            (["logistic_regression", "logistic_regression"], "2–4 distinct supported estimator IDs"),
            (["logistic_regression", {"id": "naive_bayes"}], "2–4 distinct supported estimator IDs"),
            ("logistic_regression,naive_bayes", "2–4 distinct supported estimator IDs"),
            ([], "2–4 distinct supported estimator IDs"),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, expected):
                validate_algorithm_parameters(metadata, {"base_estimators": value})

        rows = [f"{index},{index % 3},{'yes' if index % 2 else 'no'}" for index in range(16)]
        dataset_id = self._upload("x1,x2,target\n" + "\n".join(rows), "stacking-cv-limit.csv")
        with patch.object(LogisticRegression, "fit", wraps=LogisticRegression.fit) as fit:
            invalid = self._run(dataset_id, "classification", "target_clf", "stacking_clf", {
                "base_estimators": ["logistic_regression", "invalid_estimator"], "cv": 2,
            })
            self.assertEqual(invalid["status"], "error")
            self.assertIn("distinct supported estimator IDs", invalid["error"])
            fit.assert_not_called()
            model = self._run(dataset_id, "classification", "target_clf", "stacking_clf", {
                "base_estimators": ["logistic_regression", "naive_bayes"], "cv": 7,
            })
            self.assertEqual(model["status"], "error")
            self.assertIn("internal stratified cv=7 exceeds the smallest class count", model["error"])
            fit.assert_not_called()

    def test_nested_fit_estimates_and_composite_parallelism_are_bounded(self):
        catalog = {item["id"]: item for item in discover(refresh=True)["algorithms"]}
        stacking_parameters = validate_algorithm_parameters(catalog["stacking_clf"], {
            "base_estimators": ["random_forest_clf", "naive_bayes"],
            "n_estimators": 4, "cv": 2,
        })
        self.assertEqual(model_fit_units(catalog["stacking_clf"], stacking_parameters), 16)

        composites = (
            ("voting_clf", "classification", {"base_estimators": ["logistic_regression", "naive_bayes"]}),
            ("voting_reg", "regression", {"base_estimators": ["ridge_regression", "linear_regression"]}),
        )
        for algorithm_id, task, parameters in composites:
            estimator, _ = create_builtin_model(algorithm_id, task, parameters)
            self.assertEqual(estimator.n_jobs, 1)

        for algorithm_id, task in (("stacking_clf", "classification"), ("stacking_reg", "regression")):
            metadata, module = load_algorithm(algorithm_id)
            parameters = validate_algorithm_parameters(metadata, {})
            estimator, _ = module.create_model_with_context(parameters, ["x1", "x2"], [], {})
            self.assertEqual(estimator.n_jobs, 1)

        for algorithm_id in ("logistic_regression", "knn", "knn_reg", "radius_neighbors_clf", "radius_neighbors_reg",
                             "svm", "mlp_clf", "random_forest_clf", "ransac_reg", "gaussian_process_reg"):
            metadata = cost_metadata(algorithm_id)
            self.assertNotEqual(metadata["level"], "ordinary", algorithm_id)
            if algorithm_id != "gaussian_process_reg":
                self.assertFalse(metadata["high_cost"], algorithm_id)
        self.assertIn("newton-cholesky", cost_metadata("logistic_regression")["explanation"])


if __name__ == "__main__":
    unittest.main()
