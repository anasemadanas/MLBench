import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from core.discovery import ALGORITHM_ROOT, discover, validate_module
from core.unsupervised import run_unsupervised
from core.semi_supervised import run_semi_supervised
from core.reinforcement import run_reinforcement
from environments.examples.gridworld import GridWorld


class FourParadigmTests(unittest.TestCase):
    def test_discovery_finds_builtin_and_validates_metadata(self):
        discovered = discover()
        ids = {item["id"] for item in discovered["algorithms"]}
        self.assertIn("kmeans", ids)
        self.assertIn("pca", ids)
        self.assertIn("self_training", ids)
        self.assertIn("q_learning", ids)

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
        pca = run_unsupervised(frame, {
            "task_type": "dimensionality_reduction",
            "algorithms": ["pca"],
            "roles": {"x": "num", "y": "num"},
        })
        self.assertEqual(pca["models"][0]["status"], "success")
        self.assertEqual(pca["models"][0]["metrics"]["number_of_output_dimensions"], 2)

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
        self.assertIn(model["status"], ("success", "error"))
        self.assertGreaterEqual(result["labeled_sample_count"], 1)
        self.assertGreater(result["unlabeled_sample_count"], 0)
        if model["status"] == "success":
            self.assertIn("confusion_matrix", model["details"])
            self.assertIn("accuracy", model["metrics"])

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


if __name__ == "__main__":
    unittest.main()
