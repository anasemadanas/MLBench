import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import tree_visualization
from app import app
from benchmark import run_benchmark


class TreeVisualizationTests(unittest.TestCase):
    def setUp(self):
        tree_visualization.clear()

    def tearDown(self):
        tree_visualization.clear()

    def test_extracts_classification_tree_labels_samples_and_impurity(self):
        estimator = DecisionTreeClassifier(max_depth=2, random_state=3)
        estimator.fit([[0], [1], [2], [3], [4], [5]], ["a", "a", "b", "b", "c", "c"])

        data = tree_visualization.build_visualization(estimator, ["score"], "decision_tree_clf", "classification")
        root = data["trees"][0]["nodes"][0]

        self.assertEqual(data["criterion"], estimator.criterion)
        self.assertEqual(data["feature_names"], ["score"])
        self.assertEqual(root["feature"], "score")
        self.assertIsInstance(root["threshold"], float)
        self.assertEqual(root["samples"], 6)
        self.assertIn("a", root["class_distribution"])
        self.assertAlmostEqual(sum(root["class_distribution"].values()), 6)
        self.assertIn(root["predicted_class"], {"a", "b", "c"})
        self.assertIsInstance(root["impurity"], float)

    def test_extracts_regression_leaf_values(self):
        estimator = DecisionTreeRegressor(max_depth=2, random_state=3)
        estimator.fit([[0], [1], [2], [3]], [1.5, 2.5, 5.5, 8.5])

        data = tree_visualization.build_visualization(estimator, ["x"], "decision_tree_reg", "regression")
        leaf = next(node for node in data["trees"][0]["nodes"] if node["is_leaf"])

        self.assertEqual(data["task"], "regression")
        self.assertIn("predicted_value", leaf)
        self.assertIsInstance(leaf["predicted_value"], float)

    def test_random_forest_data_contains_separate_trees_and_sorted_importance(self):
        estimator = RandomForestClassifier(n_estimators=4, max_depth=2, random_state=4)
        X = np.asarray([[index, index % 3] for index in range(24)])
        y = np.asarray(["yes" if index > 10 else "no" for index in range(24)])
        estimator.fit(X, y)

        data = tree_visualization.build_visualization(estimator, ["signal", "group"], "random_forest_clf", "classification")

        self.assertEqual(data["tree_count"], 4)
        self.assertEqual(len(data["trees"]), 4)
        self.assertEqual(
            [item["importance"] for item in data["feature_importances"]],
            sorted((item["importance"] for item in data["feature_importances"]), reverse=True),
        )

    def test_random_forest_regression_visualization_uses_leaf_values(self):
        estimator = RandomForestRegressor(n_estimators=3, max_depth=2, random_state=4)
        X = np.asarray([[index, index % 3] for index in range(18)])
        y = np.asarray([float(index * 2) for index in range(18)])
        estimator.fit(X, y)

        data = tree_visualization.build_visualization(estimator, ["signal", "group"], "random_forest_reg", "regression")

        self.assertEqual(data["task"], "regression")
        self.assertEqual(data["tree_count"], 3)
        self.assertTrue(all("predicted_value" in node for node in data["trees"][0]["nodes"] if node["is_leaf"]))

    def test_store_retrieves_exact_run_algorithm_repeat_and_fold(self):
        artifact = {"tree_count": 1, "trees": [{"root": 0, "nodes": []}]}
        self.assertTrue(tree_visualization.save("run-a", "decision_tree_clf", 2, 3, artifact))

        self.assertEqual(tree_visualization.get("run-a", "decision_tree_clf", 2, 3), artifact)
        self.assertIsNone(tree_visualization.get("run-a", "decision_tree_clf", 1, 3))
        self.assertEqual(
            tree_visualization.contexts("run-a", "decision_tree_clf"),
            [{"repeat": 2, "fold": 3}],
        )

    def test_expired_or_oversized_artifacts_are_not_retained(self):
        with patch.object(tree_visualization, "_MAX_ARTIFACT_BYTES", 1):
            self.assertFalse(tree_visualization.save("large", "decision_tree_clf", 0, 1, {"tree": "too large"}))
        self.assertEqual(tree_visualization.contexts("large", "decision_tree_clf"), [])

        self.assertTrue(tree_visualization.save("expired", "decision_tree_clf", 0, 1, {"trees": [{}]}))
        with patch.object(tree_visualization, "_TTL_SECONDS", -1):
            self.assertEqual(tree_visualization.contexts("expired", "decision_tree_clf"), [])

    def test_benchmark_artifacts_match_each_evaluation_repeat_and_fold(self):
        frame = pd.DataFrame({
            "x": np.arange(30, dtype=float),
            "z": np.arange(30, dtype=float) % 4,
            "target": ["left", "right"] * 15,
        })
        roles = {"x": "num", "z": "num", "target": "target_clf"}
        cases = [
            ("holdout", 2, [(0, 1)]),
            ("kfold", 3, [(0, 1), (0, 2), (0, 3)]),
            ("stratified_kfold", 3, [(0, 1), (0, 2), (0, 3)]),
            ("repeated_random_split", 2, [(1, 1), (2, 1)]),
            ("repeated_kfold", 3, [(repeat, fold) for repeat in (1, 2) for fold in (1, 2, 3)]),
        ]
        for method, folds, expected in cases:
            with self.subTest(method=method):
                tree_visualization.clear()
                config = {
                    "task": "classification",
                    "roles": roles,
                    "algorithms": ["decision_tree_clf"],
                    "evaluation_method": method,
                    "n_splits": folds,
                    "repeats": 2,
                    "random_state": 11,
                }
                result = run_benchmark(frame, config)
                self.assertEqual(result["models"][0]["status"], "success")
                self.assertEqual(
                    tree_visualization.contexts(result["run_id"], "decision_tree_clf"),
                    [{"repeat": repeat, "fold": fold} for repeat, fold in expected],
                )
                for repeat, fold in expected:
                    saved = tree_visualization.get(result["run_id"], "decision_tree_clf", repeat, fold)
                    self.assertEqual((saved["run_id"], saved["repeat"], saved["fold"]), (result["run_id"], repeat, fold))

    def test_random_forest_regressor_is_available_to_the_benchmark(self):
        frame = pd.DataFrame({
            "x": np.arange(12, dtype=float),
            "target": np.arange(12, dtype=float) * 1.5 + 2,
        })
        result = run_benchmark(frame, {
            "task": "regression",
            "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["random_forest_reg"],
            "evaluation_method": "holdout",
            "test_size": 0.25,
        })

        model = result["models"][0]
        artifact = tree_visualization.get(result["run_id"], "random_forest_reg", 0, 1)
        self.assertEqual(model["status"], "success")
        self.assertIsNotNone(artifact)
        self.assertEqual(artifact["task"], "regression")
        self.assertEqual(artifact["tree_count"], 200)

    def test_api_selects_one_forest_tree_and_reports_expired_data(self):
        tree_visualization.save(
            "run-b",
            "random_forest_clf",
            0,
            1,
            {
                "tree_count": 2,
                "trees": [{"tree_id": 0}, {"tree_id": 1}],
                "feature_importances": [{"feature": "x", "importance": 1.0}],
            },
        )
        client = app.test_client()

        response = client.get("/api/visualizations/run-b/random_forest_clf?repeat=0&fold=1&tree_index=1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["tree"], {"tree_id": 1})
        self.assertNotIn("trees", response.json)
        self.assertEqual(response.json["tree_count"], 2)

        missing = client.get("/api/visualizations/missing/random_forest_clf")
        self.assertEqual(missing.status_code, 404)
        self.assertIn("expired", missing.json["error"])
        invalid = client.get("/api/visualizations/run-b/random_forest_clf?repeat=0&fold=1&tree_index=2")
        self.assertEqual(invalid.status_code, 400)

    def test_visualization_page_and_assets_are_served(self):
        client = app.test_client()

        page = client.get("/tree-visualization.html")
        stylesheet = client.get("/css/tree-visualization.css")
        module = client.get("/js/tree-visualization-page.js")

        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Fitted Tree Explorer", page.data)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertEqual(module.status_code, 200)
        page.close()
        stylesheet.close()
        module.close()


if __name__ == "__main__":
    unittest.main()
