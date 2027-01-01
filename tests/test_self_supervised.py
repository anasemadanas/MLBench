import unittest

import numpy as np
import pandas as pd

from core.discovery import ALGORITHM_ROOT, discover, validate_module
from core.self_supervised import run_self_supervised
import tree_visualization


class SelfSupervisedTests(unittest.TestCase):
    def test_built_in_ssl_algorithms_are_discovered(self):
        result = discover(refresh=True)
        algorithms = {item["id"] for item in result["algorithms"]}
        self.assertIn("linear_autoencoder", algorithms)
        self.assertIn("linear_contrastive", algorithms)
        self.assertTrue(all(
            item["learning_paradigm"] == "self_supervised"
            for item in result["algorithms"]
            if item["id"] in {"linear_autoencoder", "linear_contrastive"}
        ))

    def test_pretraining_uses_only_selected_unlabeled_features(self):
        inputs = np.arange(60, dtype=float).reshape(20, 3)
        first = pd.DataFrame(inputs, columns=["a", "b", "c"])
        first["secret_label"] = ["x", "y"] * 10
        second = first.copy()
        second["secret_label"] = ["different"] * 20
        config = {
            "learning_paradigm": "self_supervised",
            "algorithms": ["linear_autoencoder"],
            "feature_columns": ["a", "b", "c"],
            "algorithm_params": {"linear_autoencoder": {
                "embedding_dim": 2, "epochs": 20, "learning_rate": 0.01,
            }},
            "random_state": 3,
        }
        output_a = run_self_supervised(first, config)
        output_b = run_self_supervised(second, config)
        model_a = output_a["models"][0]
        model_b = output_b["models"][0]
        self.assertEqual(model_a["status"], "success", model_a.get("error"))
        self.assertEqual(model_a["metrics"]["pretraining"], model_b["metrics"]["pretraining"])
        self.assertEqual(model_a["details"]["pretraining"]["embeddings"],
                         model_b["details"]["pretraining"]["embeddings"])
        self.assertIsNone(model_a["metrics"]["downstream"])
        artifact = tree_visualization.get(output_a["run_id"], "linear_autoencoder", 0, 1)
        self.assertIsNotNone(artifact)
        self.assertEqual(artifact["provenance"], "self-supervised fitted representation model")

    def test_downstream_evaluation_is_optional_and_separate(self):
        pretraining = pd.DataFrame({
            "x": np.linspace(-2, 2, 30),
            "y": np.sin(np.linspace(-2, 2, 30)),
        })
        downstream = pd.DataFrame({
            "x": np.linspace(-2, 2, 24),
            "y": np.sin(np.linspace(-2, 2, 24)),
            "label": ["low" if x < 0 else "high" for x in np.linspace(-2, 2, 24)],
        })
        config = {
            "learning_paradigm": "self_supervised",
            "algorithms": ["linear_autoencoder"],
            "feature_columns": ["x", "y"],
            "evaluation_feature_columns": ["x", "y"],
            "evaluation_target": "label",
            "algorithm_params": {"linear_autoencoder": {
                "embedding_dim": 1, "epochs": 10, "learning_rate": 0.01,
            }},
            "random_state": 9,
        }
        result = run_self_supervised(pretraining, config, downstream)
        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        self.assertIn("accuracy", model["metrics"]["downstream"])
        self.assertEqual(result["pretraining_samples"], len(pretraining))

    def test_invalid_external_ssl_interface_is_rejected(self):
        invalid = """
ALGORITHM = {
    "id": "missing_ssl_factory",
    "name": "Bad",
    "description": "Invalid interface",
    "learning_paradigm": "self_supervised",
    "task_type": "reconstruction",
    "default_parameters": {},
}
"""
        with self.assertRaisesRegex(ValueError, "create_algorithm"):
            validate_module(invalid, "self_supervised", "reconstruction")

    def test_invalid_external_ssl_module_becomes_discovery_diagnostic(self):
        folder = ALGORITHM_ROOT / "self_supervised" / "representation_learning"
        path = folder / "test_invalid_ssl_temporary.py"
        path.write_text("""
ALGORITHM = {
    "id": "test_invalid_ssl_temporary",
    "name": "Invalid SSL",
    "description": "Missing factory",
    "learning_paradigm": "self_supervised",
    "task_type": "representation_learning",
    "default_parameters": {},
}
""", encoding="utf-8")
        try:
            result = discover(refresh=True)
            self.assertTrue(any(
                item["file"] == str(path) and "create_algorithm" in item["error"]
                for item in result["diagnostics"]
            ))
        finally:
            path.unlink(missing_ok=True)
            discover(refresh=True)

    def test_external_ssl_file_is_discovered_without_registry_changes(self):
        folder = ALGORITHM_ROOT / "self_supervised" / "representation_learning"
        folder.mkdir(parents=True, exist_ok=True)
        module_path = folder / "test_external_ssl_temporary.py"
        module_path.write_text("""
ALGORITHM = {
    "id": "test_external_ssl_temporary",
    "name": "External SSL test",
    "description": "Temporary discovery check",
    "learning_paradigm": "self_supervised",
    "task_type": "representation_learning",
    "default_parameters": {},
}
class Model:
    def fit(self, X): return self
    def transform(self, X): return X
def create_algorithm(parameters=None): return Model()
""", encoding="utf-8")
        try:
            discovered = discover(refresh=True)
            ids = {item["id"] for item in discovered["algorithms"]}
            self.assertIn("test_external_ssl_temporary", ids)
        finally:
            module_path.unlink(missing_ok=True)
            discover(refresh=True)


if __name__ == "__main__":
    unittest.main()
