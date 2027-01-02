import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.discovery import load_algorithm
from core.unsupervised import run_unsupervised


class FixedLabelDetector:
    def __init__(self, label):
        self.label = label

    def fit_predict(self, matrix):
        return np.full(len(matrix), self.label, dtype=int)

    def decision_function(self, matrix):
        return np.linspace(1.0, -1.0, len(matrix))


class Phase23DegenerateAnomalyTests(unittest.TestCase):
    def test_all_normal_and_all_anomalous_detector_labels_keep_defined_reference_metrics(self):
        frame = pd.DataFrame({
            "x": np.arange(12, dtype=float),
            "z": np.arange(12, dtype=float) % 4,
            "truth": np.tile([0, 1], 6),
        })
        metadata, _ = load_algorithm("isolation_forest")
        for label, expected_count, expected_fraction in ((1, 0, 0.0), (-1, 12, 1.0)):
            with self.subTest(label=label):
                module = SimpleNamespace(create_estimator=lambda _params, value=label: FixedLabelDetector(value))
                with patch("core.unsupervised.load_algorithm", return_value=(metadata, module)):
                    result = run_unsupervised(frame, {
                        "task_type": "anomaly_detection", "algorithms": ["isolation_forest"],
                        "roles": {"x": "num", "z": "num", "truth": "ignore"},
                        "reference_column": "truth", "random_state": 11,
                    })
                model = result["models"][0]
                self.assertEqual(model["status"], "success", model.get("error"))
                np.testing.assert_array_equal(model["details"]["labels"], np.full(12, label))
                self.assertEqual(model["metrics"]["outlier_count"], expected_count)
                self.assertEqual(model["metrics"]["outlier_fraction"], expected_fraction)
                self.assertEqual(model["metrics"]["reference_anomaly_evaluation_status"], "defined")
                self.assertTrue(np.isfinite(model["metrics"]["roc_auc"]))
                self.assertTrue(np.isfinite(model["metrics"]["average_precision"]))


if __name__ == "__main__":
    unittest.main()
