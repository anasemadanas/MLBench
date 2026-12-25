"""Reproducible Orange Test & Score comparison for the 14-row Play Tennis data."""

import unittest

import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from benchmark import run_benchmark


PLAY_TENNIS = [
    ("Sunny", "Hot", "High", "Weak", "No"),
    ("Sunny", "Hot", "High", "Strong", "No"),
    ("Overcast", "Hot", "High", "Weak", "Yes"),
    ("Rain", "Mild", "High", "Weak", "Yes"),
    ("Rain", "Cool", "Normal", "Weak", "Yes"),
    ("Rain", "Cool", "Normal", "Strong", "No"),
    ("Overcast", "Cool", "Normal", "Strong", "Yes"),
    ("Sunny", "Mild", "High", "Weak", "No"),
    ("Sunny", "Cool", "Normal", "Weak", "Yes"),
    ("Rain", "Mild", "Normal", "Weak", "Yes"),
    ("Sunny", "Mild", "Normal", "Strong", "Yes"),
    ("Overcast", "Mild", "High", "Strong", "Yes"),
    ("Overcast", "Hot", "Normal", "Weak", "Yes"),
    ("Rain", "Mild", "High", "Strong", "No"),
]


def comparison_result(random_state=0):
    frame = pd.DataFrame(
        [(f"Day-{index:02}", *values) for index, values in enumerate(PLAY_TENNIS, 1)],
        columns=["Day", "Outlook", "Temp.", "Humidity", "Wind", "Decision"],
    )
    roles = {
        "Day": "drop",
        "Outlook": "cat",
        "Temp.": "cat",
        "Humidity": "cat",
        "Wind": "cat",
        "Decision": "target_clf",
    }
    return run_benchmark(frame, {
        "task": "classification",
        "roles": roles,
        "algorithms": ["categorical_id3", "categorical_naive_bayes"],
        "evaluation_method": "stratified_kfold",
        "n_splits": 5,
        "random_state": random_state,
        "auc_aggregation": "pooled_oof",
        "debug_details": True,
    })


class OrangeCompatibilityTests(unittest.TestCase):
    def test_orange_seed_zero_fold_assignments_match_sklearn(self):
        result = comparison_result(0)
        expected = [
            (test_index + 1).tolist()
            for _, test_index in StratifiedKFold(
                n_splits=5, shuffle=True, random_state=0
            ).split(PLAY_TENNIS, [row[-1] for row in PLAY_TENNIS])
        ]
        actual = [fold["test_row_indices"] for fold in result["fold_distribution"]]
        self.assertEqual(actual, expected)
        self.assertEqual(actual, [[2, 4, 10], [5, 6, 13], [1, 3, 7], [8, 9, 11], [12, 14]])

    def test_debug_results_preserve_oof_rows_probabilities_and_recomputed_metrics(self):
        result = comparison_result(42)
        self.assertEqual(result["evaluated_samples"], 14)
        for model in result["models"]:
            self.assertEqual(model["status"], "success", model.get("error"))
            records = sorted(model["debug_predictions"], key=lambda row: row["row_index"])
            self.assertEqual([record["row_index"] for record in records], list(range(1, 15)))
            self.assertTrue(all(record["probabilities"] is not None for record in records))
            self.assertTrue(all(abs(sum(record["probabilities"].values()) - 1) < 1e-10 for record in records))
            actual = [record["actual"] for record in records]
            predicted = [record["predicted"] for record in records]
            probabilities = [record["probabilities"]["Yes"] for record in records]
            self.assertEqual(
                confusion_matrix(actual, predicted, labels=["No", "Yes"]).tolist(),
                model["details"]["confusion_matrix"],
            )
            self.assertAlmostEqual(model["metrics"]["accuracy"], accuracy_score(actual, predicted))
            self.assertAlmostEqual(model["metrics"]["precision"], precision_score(actual, predicted, average="weighted", zero_division=0))
            self.assertAlmostEqual(model["metrics"]["recall"], recall_score(actual, predicted, average="weighted", zero_division=0))
            self.assertAlmostEqual(model["metrics"]["f1_score"], f1_score(actual, predicted, average="weighted", zero_division=0))
            self.assertAlmostEqual(model["metrics"]["mcc"], matthews_corrcoef(actual, predicted))
            self.assertAlmostEqual(model["metrics"]["auc"], roc_auc_score(actual, probabilities))


if __name__ == "__main__":
    unittest.main()
