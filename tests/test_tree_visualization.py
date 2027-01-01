import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from algorithms.supervised.classification.categorical_id3 import CategoricalID3Classifier
from core.model_inspection import inspect_fitted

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

    def test_categorical_id3_produces_interactive_multiway_tree_data(self):
        estimator = CategoricalID3Classifier().fit(
            pd.DataFrame({"weather": ["sun", "sun", "rain", "rain", "cloud"], "wind": ["low"] * 5}),
            ["go", "stay", "go", "stay", "go"],
        )
        data = tree_visualization.build_visualization(estimator, ["weather", "wind"], "categorical_id3", "classification")
        root = data["trees"][0]["nodes"][0]
        self.assertEqual(data["tree_count"], 1)
        self.assertTrue(root["categorical"])
        self.assertEqual(root["feature"], "weather")
        self.assertEqual({item["branch_value"] for item in root["children"]}, {"sun", "rain", "cloud"})
        self.assertIn("go", root["class_distribution"])

    def test_random_forest_data_contains_separate_trees_and_sorted_importance(self):
        estimator = RandomForestClassifier(n_estimators=4, max_depth=2, random_state=4)
        X = np.asarray([[index, index % 3] for index in range(24)])
        y = np.asarray(["yes" if index > 10 else "no" for index in range(24)])
        estimator.fit(X, y)

        data = tree_visualization.build_visualization(estimator, ["signal", "group"], "random_forest_clf", "classification")

        self.assertEqual(data["tree_count"], 4)
        self.assertEqual(data["estimator_count_total"], 4)
        self.assertEqual(data["visualizable_tree_count"], 4)
        self.assertEqual(len(data["trees"]), 4)
        for tree in data["trees"]:
            nodes = {node["id"]: node for node in tree["nodes"]}
            self.assertGreater(len(nodes), 1, "the fitted forest fixture must contain real split structure")
            for node in nodes.values():
                if node["is_leaf"]:
                    continue
                self.assertIn(node["left"], nodes)
                self.assertIn(node["right"], nodes)
        self.assertEqual(
            [item["importance"] for item in data["feature_importances"]],
            sorted((item["importance"] for item in data["feature_importances"]), reverse=True),
        )

    def test_forest_feature_importance_payload_is_bounded_and_reports_truncation(self):
        estimator = RandomForestClassifier(n_estimators=2, max_depth=2, random_state=3)
        values = np.arange(1200, dtype=float).reshape(8, 150)
        target = np.asarray([0, 1] * 4)
        estimator.fit(values, target)
        data = tree_visualization.build_visualization(
            estimator, [f"feature-{index}" for index in range(150)], "random_forest_clf", "classification"
        )
        self.assertEqual(len(data["feature_importances"]), 100)
        self.assertEqual(data["feature_importances_total"], 150)
        self.assertTrue(data["feature_importances_truncated"])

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

    def test_wide_categorical_id3_reports_actual_structure_and_discloses_bounded_siblings(self):
        values = np.arange(80, dtype=float)
        estimator = CategoricalID3Classifier().fit(pd.DataFrame({"continuous": values}), ["a", "b"] * 40)
        summary = inspect_fitted(estimator, ["continuous"], algorithm_id="categorical_id3")["inspection"]["categorical_id3_tree"]
        self.assertEqual(summary["total_node_count"], 81)
        self.assertEqual(summary["max_depth"], 1)
        self.assertEqual(summary["root_branch_count"], 80)
        self.assertTrue(summary["truncated"])
        data = tree_visualization.build_visualization(estimator, ["continuous"], "categorical_id3", "classification")
        root = data["trees"][0]["nodes"][0]
        self.assertEqual(root["child_count"], 80)
        self.assertEqual(root["omitted_child_count"], 30)
        self.assertEqual(len(root["children"]), 50)
        self.assertTrue(data["trees"][0]["truncated"])

    def test_expired_or_oversized_artifacts_are_not_retained(self):
        with patch.object(tree_visualization, "_MAX_ARTIFACT_BYTES", 1):
            self.assertFalse(tree_visualization.save("large", "decision_tree_clf", 0, 1, {"tree": "too large"}))
        self.assertEqual(tree_visualization.contexts("large", "decision_tree_clf"), [])

        self.assertTrue(tree_visualization.save("expired", "decision_tree_clf", 0, 1, {"trees": [{}]}))
        with patch.object(tree_visualization, "_TTL_SECONDS", -1):
            self.assertEqual(tree_visualization.contexts("expired", "decision_tree_clf"), [])

    def test_capacity_evicts_oldest_artifact_and_keeps_recent_run_artifacts(self):
        with patch.object(tree_visualization, "_MAX_ARTIFACTS", 2):
            self.assertTrue(tree_visualization.save("old", "decision_tree_clf", 0, 1, {"value": "old"}))
            self.assertTrue(tree_visualization.save("recent-a", "decision_tree_clf", 0, 1, {"value": "a"}))
            self.assertTrue(tree_visualization.save("recent-b", "decision_tree_clf", 0, 1, {"value": "b"}))
            self.assertIsNone(tree_visualization.get("old", "decision_tree_clf", 0, 1))
            self.assertEqual(tree_visualization.get("recent-a", "decision_tree_clf", 0, 1)["value"], "a")
            self.assertEqual(tree_visualization.get("recent-b", "decision_tree_clf", 0, 1)["value"], "b")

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
        self.assertEqual(artifact["tree_count"], 100)

    def test_categorical_id3_benchmark_retains_tree_for_existing_visualization_route(self):
        frame = pd.DataFrame({
            "weather": ["sun", "rain", "cloud"] * 20,
            "wind": ["low", "high"] * 30,
            "target": ["go", "stay", "go"] * 20,
        })
        result = run_benchmark(frame, {
            "task": "classification",
            "roles": {"weather": "cat", "wind": "cat", "target": "target_clf"},
            "algorithms": ["categorical_id3"],
            "evaluation_method": "holdout",
            "test_size": 0.25,
            "random_state": 7,
        })
        model = result["models"][0]
        artifact = tree_visualization.get(result["run_id"], "categorical_id3", 0, 1)
        self.assertEqual(model["status"], "success")
        self.assertTrue(model["inspection_available"])
        self.assertTrue(artifact["trees"][0]["nodes"][0]["categorical"])

    def test_api_selects_one_forest_tree_and_reports_expired_data(self):
        client = app.test_client()
        with client.session_transaction() as session_data:
            session_data["mlbench_model_owner"] = "a" * 32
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
            owner="a" * 32,
        )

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

        other_client = app.test_client()
        self.assertEqual(other_client.get("/api/visualizations/run-b/random_forest_clf").status_code, 404)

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
