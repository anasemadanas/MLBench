import unittest

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score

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


def benchmark(debug_details=True):
    columns = ["Outlook", "Temperature", "Humidity", "Wind", "Play"]
    frame = pd.DataFrame(PLAY_TENNIS, columns=columns)
    return run_benchmark(frame, {
        "task": "classification",
        "roles": {**{column: "cat" for column in columns[:-1]}, "Play": "target_clf"},
        "algorithms": ["decision_tree_id3", "naive_bayes"],
        "evaluation_method": "stratified_kfold",
        "n_splits": 5,
        "random_state": 0,
        "debug_details": debug_details,
    })


def benchmark_with_auc(aggregation):
    columns = ["Outlook", "Temperature", "Humidity", "Wind", "Play"]
    frame = pd.DataFrame(PLAY_TENNIS, columns=columns)
    return run_benchmark(frame, {
        "task": "classification",
        "roles": {**{column: "cat" for column in columns[:-1]}, "Play": "target_clf"},
        "algorithms": ["categorical_id3", "categorical_naive_bayes"],
        "evaluation_method": "stratified_kfold",
        "n_splits": 5,
        "random_state": 0,
        "auc_aggregation": aggregation,
        "algorithm_params": {"categorical_naive_bayes": {"alpha": 1.0}},
    })


class ResultDiagnosticsTests(unittest.TestCase):
    def test_play_tennis_predictions_are_oof_once_and_bound_to_each_algorithm(self):
        result = benchmark()
        self.assertEqual(result["evaluated_samples"], 14)
        test_rows = [row for fold in result["fold_distribution"] for row in fold["test_row_indices"]]
        self.assertEqual(sorted(test_rows), list(range(1, 15)))
        self.assertEqual(len(test_rows), len(set(test_rows)))

        by_id = {model["algorithm"]: model for model in result["models"]}
        expected_matrices = {
            "decision_tree_id3": [[3, 2], [3, 6]],
            "naive_bayes": [[4, 1], [4, 5]],
        }
        for algorithm_id, model in by_id.items():
            self.assertEqual(model["status"], "success", model.get("error"))
            details = model["details"]
            records = model["debug_predictions"]
            self.assertEqual(len(records), 14)
            self.assertEqual({record["algorithm_id"] for record in records}, {algorithm_id})
            self.assertEqual({record["row_index"] for record in records}, set(range(1, 15)))
            self.assertEqual(details["confusion_matrix"], expected_matrices[algorithm_id])

            records.sort(key=lambda record: record["row_index"])
            actual = [record["actual"] for record in records]
            predicted = [record["predicted"] for record in records]
            self.assertEqual(confusion_matrix(actual, predicted, labels=details["labels"]).tolist(), details["confusion_matrix"])
            self.assertAlmostEqual(model["metrics"]["accuracy"], accuracy_score(actual, predicted))
            self.assertAlmostEqual(model["metrics"]["precision"], precision_score(actual, predicted, average="weighted", zero_division=0))
            self.assertAlmostEqual(model["metrics"]["recall"], recall_score(actual, predicted, average="weighted", zero_division=0))
            self.assertAlmostEqual(model["metrics"]["f1_score"], f1_score(actual, predicted, average="weighted", zero_division=0))
            self.assertAlmostEqual(model["metrics"]["mcc"], matthews_corrcoef(actual, predicted))
            for record in records:
                fold = result["fold_distribution"][record["fold"] - 1]
                self.assertIn(record["row_index"], fold["test_row_indices"])
                self.assertNotIn(record["row_index"], fold["train_row_indices"])

    def test_debug_output_is_omitted_when_disabled(self):
        result = benchmark(debug_details=False)
        self.assertFalse(result["debug_details_enabled"])
        for fold in result["fold_distribution"]:
            self.assertNotIn("test_row_indices", fold)
            self.assertNotIn("train_row_indices", fold)
        for model in result["models"]:
            self.assertNotIn("debug_predictions", model)

    def test_categorical_variants_preserve_oof_and_mean_valid_fold_auc(self):
        pooled = benchmark_with_auc("pooled_oof")
        mean_folds = benchmark_with_auc("mean_valid_folds")
        self.assertEqual(pooled["fold_distribution"], mean_folds["fold_distribution"])
        self.assertEqual({model["algorithm"] for model in mean_folds["models"]}, {"categorical_id3", "categorical_naive_bayes"})
        pooled_by_id = {model["algorithm"]: model for model in pooled["models"]}
        for model in mean_folds["models"]:
            self.assertEqual(model["status"], "success", model.get("error"))
            self.assertEqual(model["metrics"]["evaluated_samples"], 14)
            valid_scores = [fold["metrics"]["auc"] for fold in model["fold_results"] if fold["metrics"]["auc"] is not None]
            self.assertAlmostEqual(model["metrics"]["auc"], sum(valid_scores) / len(valid_scores))
            self.assertEqual(model["details"]["auc_method"], "mean_of_valid_fold_auc")
            self.assertEqual(pooled_by_id[model["algorithm"]]["details"]["auc_aggregation"], "pooled_oof")
            self.assertNotAlmostEqual(model["metrics"]["auc"], pooled_by_id[model["algorithm"]]["metrics"]["auc"])


if __name__ == "__main__":
    unittest.main()
