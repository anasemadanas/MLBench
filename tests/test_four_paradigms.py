import json
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from unittest.mock import patch
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from core.discovery import ALGORITHM_ROOT, discover, load_algorithm, validate_module
from core.unsupervised import _matrix, run_unsupervised
from core.semi_supervised import run_semi_supervised
from core.reinforcement import run_reinforcement
from environments.examples.gridworld import GridWorld
import tree_visualization


class FourParadigmTests(unittest.TestCase):
    def test_discovery_finds_builtin_and_validates_metadata(self):
        discovered = discover()
        ids = {item["id"] for item in discovered["algorithms"]}
        self.assertIn("kmeans", ids)
        self.assertIn("pca", ids)
        self.assertIn("self_training", ids)
        self.assertIn("q_learning", ids)
        self.assertEqual(len(ids), 134)
        self.assertEqual(discovered["diagnostics"], [])
        self.assertEqual(discovered["installed_versions"]["scikit-learn"], sklearn.__version__)

    def test_self_training_controls_follow_native_criterion_semantics(self):
        self_training = next(item for item in discover()["algorithms"] if item["id"] == "self_training")
        schema = self_training["parameter_schema"]
        self.assertEqual(schema["threshold"]["requires"], {"criterion": ["threshold"]})
        self.assertEqual(schema["k_best"]["requires"], {"criterion": ["k_best"]})
        self.assertIn("Confidence cutoff", schema["threshold"]["help"])

    def test_native_constructor_defaults_are_json_safe_and_separate_from_mlbench_values(self):
        discovered = discover()
        algorithms = [item for item in discovered["algorithms"] if not item.get("compatibility_alias_of") and item.get("availability") != "unavailable"]
        native = [item for item in algorithms if (item.get("implementation_metadata") or {}).get("implementation") == "native" and (item.get("implementation_metadata") or {}).get("library") == "scikit-learn"]
        verified = [item for item in native if (item["implementation_metadata"].get("native_defaults_status") or "").startswith("verified")]
        unavailable = [item for item in native if item["implementation_metadata"].get("native_defaults_status") == "unavailable_constructor_signature"]
        self.assertEqual(len(native), 103)
        self.assertEqual(len(verified), 102)
        self.assertEqual([item["id"] for item in unavailable], ["polynomial_reg"])
        tree = next(item for item in algorithms if item["id"] == "decision_tree_clf")
        metadata = tree["implementation_metadata"]
        self.assertIsNone(metadata["native_constructor_defaults"]["max_depth"])
        self.assertEqual(tree["parameters"]["max_depth"], 0)
        forest = next(item for item in algorithms if item["id"] == "random_forest_clf")
        self.assertIsNone(forest["implementation_metadata"]["native_constructor_defaults"]["random_state"])
        self.assertEqual(forest["parameters"]["random_state"], 42)
        self.assertIn("__mlbench_special_value__", json.dumps(discovered, allow_nan=False))
        json.dumps(discovered, allow_nan=False)
        tree = next(item for item in discovered["algorithms"] if item["id"] == "decision_tree_clf")
        self.assertEqual(tree["implementation_metadata"]["implementation_id"],
                         "native:sklearn.tree.DecisionTreeClassifier")
        self.assertEqual(tree["implementation_metadata"]["installed_versions"]["scikit-learn"], sklearn.__version__)

    def test_invalid_module_metadata_is_diagnostic(self):
        with self.assertRaisesRegex(ValueError, "Missing algorithm metadata"):
            validate_module("ALGORITHM = {'id': 'bad'}", "unsupervised", "clustering")

    def test_duplicate_algorithm_id_is_reported_without_hiding_valid_algorithms(self):
        duplicate = ALGORITHM_ROOT / "unsupervised" / "clustering" / "duplicate_kmeans_test.py"
        duplicate.write_text(
            """
ALGORITHM = {
    "id": "kmeans",
    "name": "Duplicate K-Means",
    "description": "Duplicate discovery test module.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "default_parameters": {},
}
""",
            encoding="utf-8",
        )
        try:
            result = discover(refresh=True)
            self.assertIn("kmeans", {item["id"] for item in result["algorithms"]})
            self.assertTrue(any(
                item["file"] == str(duplicate)
                and "Duplicate algorithm ID" in item["error"]
                for item in result["diagnostics"]
            ))
        finally:
            duplicate.unlink(missing_ok=True)
            discover(refresh=True)

    def test_unsupervised_clustering_and_pca(self):
        frame = pd.DataFrame({
            "x": [0, 0, 10, 10, 1, 9],
            "y": [0, 1, 10, 11, 1, 10],
        })
        clustering = run_unsupervised(frame, {
            "task_type": "clustering",
            "algorithms": ["kmeans"],
            "algorithm_params": {"kmeans": {"n_clusters": 2}},
            "roles": {"x": "num", "y": "num"},
        })
        self.assertEqual(clustering["models"][0]["status"], "success")
        self.assertEqual(clustering["models"][0]["metrics"]["number_of_clusters"], 2)
        cluster_artifact = tree_visualization.get(clustering["run_id"], "kmeans", 0, 1)
        self.assertIsNotNone(cluster_artifact)
        self.assertIn("cluster_centers", cluster_artifact["inspection_summary"]["inspection"])
        pca = run_unsupervised(frame, {
            "task_type": "dimensionality_reduction",
            "algorithms": ["pca"],
            "roles": {"x": "num", "y": "num"},
        })
        self.assertEqual(pca["models"][0]["status"], "success")
        self.assertEqual(pca["models"][0]["metrics"]["number_of_output_dimensions"], 2)
        pca_artifact = tree_visualization.get(pca["run_id"], "pca", 0, 1)
        self.assertIsNotNone(pca_artifact)
        self.assertIn("components", pca_artifact["inspection_summary"]["inspection"])

    def test_clustering_reference_metrics_exclude_reference_from_features(self):
        frame = pd.DataFrame({
            "x": [0.0, 0.1, -0.1, 10.0, 9.9, 10.1],
            "category": ["a", "a", "a", "b", "b", "b"],
            "reference": ["left"] * 3 + ["right"] * 3,
        })
        result = run_unsupervised(frame, {
            "task_type": "clustering", "algorithms": ["kmeans"],
            "roles": {"x": "num", "category": "cat", "reference": "cat"},
            "reference_column": "reference", "random_state": 7,
            "algorithm_params": {"kmeans": {"n_clusters": 2}},
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertAlmostEqual(model["metrics"]["adjusted_rand_index"], 1.0)
        self.assertAlmostEqual(model["metrics"]["normalized_mutual_info"], 1.0)
        self.assertEqual(model["details"]["input_dimensions"], 3)
        matrix = _matrix(frame, {
            "roles": {"x": "num", "category": "cat", "reference": "cat"},
            "reference_column": "reference",
        })
        labels = np.asarray(model["details"]["labels"])
        self.assertAlmostEqual(model["metrics"]["silhouette_score"], silhouette_score(matrix, labels))
        self.assertAlmostEqual(model["metrics"]["davies_bouldin_index"], davies_bouldin_score(matrix, labels))
        self.assertAlmostEqual(model["metrics"]["calinski_harabasz_index"], calinski_harabasz_score(matrix, labels))

    def test_semi_supervised_isolation_and_metrics(self):
        frame = pd.DataFrame({
            "x": np.arange(40),
            "y": np.tile([0, 1], 20),
            "target": np.tile(["a", "b"], 20),
        })
        result = run_semi_supervised(frame, {
            "algorithms": ["label_spreading"],
            "roles": {"x": "num", "y": "num", "target": "target_clf"},
            "labeled_ratio": 0.3,
            "random_state": 42,
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertGreaterEqual(result["labeled_sample_count"], 1)
        self.assertGreater(result["unlabeled_sample_count"], 0)
        if model["status"] == "success":
            self.assertIn("confusion_matrix", model["details"])
            self.assertIn("accuracy", model["metrics"])
            samples = model["details"]["training_samples"]
            self.assertEqual(model["details"]["training_samples_source_count"], len(samples))
            self.assertEqual(len({row["row_index"] for row in samples}), len(samples))
            self.assertTrue(all(row["original_label"] is None for row in samples if row["label_withheld"] or row["naturally_unlabeled"]))
            self.assertEqual(len(model["details"]["evaluation_samples"]), len(model["details"]["actual"]))
            for row in model["details"]["evaluation_samples"]:
                self.assertEqual(row["evaluation_label"], frame.iloc[row["row_index"]]["target"])

    def test_semi_supervised_label_encoder_sees_only_revealed_training_labels(self):
        frame = pd.DataFrame({
            "x": np.arange(60, dtype=float),
            "target": np.tile(["a", "b", "c"], 20),
        })
        seed = 19
        ratio = 0.4
        labeled_positions = np.flatnonzero(frame["target"].notna().to_numpy())
        labels = frame["target"].iloc[labeled_positions]
        train_labeled, _ = train_test_split(
            labeled_positions, test_size=0.2, random_state=seed, stratify=labels,
        )
        y_train = frame["target"].iloc[train_labeled]
        revealed_positions, _ = train_test_split(
            train_labeled, train_size=ratio, random_state=seed, stratify=y_train,
        )
        expected_revealed = frame["target"].iloc[revealed_positions].tolist()
        observed = []
        from core import semi_supervised
        original_encoder = semi_supervised.LabelEncoder

        class RecordingLabelEncoder(original_encoder):
            def fit(self, values, *args, **kwargs):
                observed.append(list(values))
                return super().fit(values, *args, **kwargs)

        with patch("core.semi_supervised.LabelEncoder", RecordingLabelEncoder):
            result = run_semi_supervised(frame, {
                "algorithms": ["label_spreading"],
                "roles": {"x": "num", "target": "target_clf"},
                "labeled_ratio": ratio, "random_state": seed,
            })
        self.assertEqual(result["models"][0]["status"], "success", result["models"][0].get("error"))
        self.assertEqual(observed, [expected_revealed])

    def test_semi_supervised_rejects_too_small_labeled_mask_before_preprocessing(self):
        frame = pd.DataFrame({"x": np.arange(60, dtype=float), "target": np.tile(["a", "b", "c"], 20)})
        with patch("core.semi_supervised.make_preprocessor") as make_preprocessor:
            with self.assertRaisesRegex(ValueError, "one labeled training sample per class"):
                run_semi_supervised(frame, {
                    "algorithms": ["label_spreading"],
                    "roles": {"x": "num", "target": "target_clf"},
                    "labeled_ratio": 0.05, "random_state": 19,
                })
        make_preprocessor.assert_not_called()

    def test_semi_supervised_confusion_matrix_includes_predicted_only_class(self):
        frame = pd.DataFrame({"x": np.arange(40, dtype=float), "target": ["a"] * 39 + ["b"]})
        metadata, _ = load_algorithm("label_spreading")

        class PredictOtherKnownClass:
            def fit(self, matrix, labels):
                self.transduction_ = np.zeros(len(labels), dtype=int)
                return self

            def predict(self, matrix):
                return np.ones(len(matrix), dtype=int)

        module = SimpleNamespace(create_estimator=lambda params: PredictOtherKnownClass())
        with patch("core.semi_supervised.load_algorithm", return_value=(metadata, module)):
            result = run_semi_supervised(frame, {
                "algorithms": ["label_spreading"], "roles": {"x": "num", "target": "target_clf"},
                "labeled_ratio": 0.5, "evaluation_test_size": 0.2, "random_state": 0,
            })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertEqual(model["details"]["labels"], ["a", "b"])
        self.assertEqual(sum(map(sum, model["details"]["confusion_matrix"])), model["metrics"]["evaluated_samples"])

    def test_semi_supervised_sample_artifacts_are_bounded_and_aligned(self):
        frame = pd.DataFrame({
            "x": np.arange(720, dtype=float),
            "y": np.arange(720, dtype=float) % 9,
            "target": np.where(np.arange(720) % 2, "yes", "no"),
        })
        frame.loc[::7, "target"] = None
        result = run_semi_supervised(frame, {
            "algorithms": ["label_propagation"],
            "roles": {"x": "num", "y": "num", "target": "target_clf"},
            "labeled_ratio": 0.5, "random_state": 42,
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        details = model["details"]
        self.assertEqual(details["training_samples_source_count"], 596)
        self.assertTrue(details["training_samples_sampled"])
        self.assertEqual(len(details["training_samples"]), 300)
        self.assertEqual(len({sample["row_index"] for sample in details["training_samples"]}), 300)
        self.assertTrue(all(sample["original_label"] is None for sample in details["training_samples"] if not sample["used_as_training_label"]))

    def test_semi_supervised_keeps_missing_target_rows_unlabeled(self):
        frame = pd.DataFrame({
            "numeric": np.arange(60),
            "category": ["red", "blue", "green"] * 20,
            "target": ["left", "right"] * 20 + [None] * 20,
        })
        result = run_semi_supervised(frame, {
            "algorithms": ["label_spreading"],
            "roles": {"numeric": "num", "category": "cat", "target": "target_clf"},
            "labeled_ratio": 0.6,
            "random_state": 11,
        })
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertGreaterEqual(model["metrics"]["unlabeled_sample_count"], 20)
        self.assertEqual(model["details"]["actual"].count(None), 0)

    def test_anomaly_threshold_uses_displayed_higher_is_more_anomalous_score(self):
        frame = pd.DataFrame({
            "x": np.concatenate([np.linspace(-1, 1, 32), [8.0, 9.0]]),
            "y": np.concatenate([np.linspace(-0.5, 0.5, 32), [8.0, -9.0]]),
        })
        for algorithm in ("one_class_svm", "local_outlier_factor"):
            result = run_unsupervised(frame, {
                "task_type": "anomaly_detection", "roles": {"x": "num", "y": "num"},
                "algorithms": [algorithm], "random_state": 42,
            })
            model = result["models"][0]
            self.assertEqual(model["status"], "success", model.get("error"))
            details = model["details"]
            self.assertEqual(details["anomaly_score_convention"], "higher_is_more_anomalous")
            self.assertIsInstance(details["anomaly_score_threshold"], float)
            scores = np.asarray(details["anomaly_scores"])
            labels = np.asarray(details["labels"])
            np.testing.assert_array_equal(scores > details["anomaly_score_threshold"], labels == -1)

    def test_gridworld_and_q_learning_sarsa(self):
        env = GridWorld(4, 4)
        observation, _ = env.reset(seed=42)
        next_observation, reward, terminated, truncated, info = env.step(3)
        self.assertIsInstance(observation, int)
        self.assertIsInstance(reward, float)
        self.assertFalse(terminated)

        result = run_reinforcement({
            "algorithms": ["q_learning", "sarsa"],
            "episodes": 20,
            "max_steps_per_episode": 30,
            "learning_rate": 0.1,
            "discount_factor": 0.95,
            "epsilon": 0.1,
            "random_state": 42,
            "rows": 4,
            "columns": 4,
        })
        self.assertEqual(len(result["models"]), 2)
        self.assertTrue(all(model["status"] in ("success", "error") for model in result["models"]))
        for model in result["models"]:
            if model["status"] == "success":
                self.assertEqual(model["metrics"]["episode_count"], 20)
                self.assertIn("moving_average_rewards", model["details"])
                artifact = tree_visualization.get(result["run_id"], model["algorithm_id"], 0, 1)
                self.assertIn("q_table", artifact["inspection_summary"]["inspection"])


if __name__ == "__main__":
    unittest.main()
