import unittest

import numpy as np
import pandas as pd

from core.common.categories import categorical_key
from core.common.preprocessing import make_preprocessor, numeric_feature_matrix
from core.common.random_state import read_random_state
from core.result_schema import failed_result, run_result


class SharedExecutionUtilitiesTests(unittest.TestCase):
    def test_shared_categorical_key_preserves_types_and_missing_policy(self):
        self.assertEqual(categorical_key(1), ("int", "1"))
        self.assertEqual(categorical_key("1"), ("str", "1"))
        self.assertIsNone(categorical_key(None))
        self.assertEqual(categorical_key(None, "__missing__"), "__missing__")

    def test_numeric_preprocessor_reuses_training_statistics_for_evaluation_data(self):
        training = pd.DataFrame({"feature": [1.0, np.nan, 3.0]})
        evaluation = pd.DataFrame({"feature": [5.0]})

        training_matrix, fitted = numeric_feature_matrix(training, ["feature"])
        evaluation_matrix, same_fitted = numeric_feature_matrix(
            evaluation, ["feature"], fitted
        )

        self.assertIs(same_fitted, fitted)
        self.assertTrue(np.isfinite(training_matrix).all())
        self.assertAlmostEqual(float(training_matrix.mean()), 0.0)
        self.assertGreater(float(evaluation_matrix[0, 0]), 1.0)

    def test_shared_preprocessor_handles_missing_values_and_unseen_categories(self):
        training = pd.DataFrame({
            "numeric": [1.0, np.nan, 3.0],
            "category": ["a", "b", "a"],
        })
        evaluation = pd.DataFrame({
            "numeric": [2.0],
            "category": ["unseen"],
        })
        preprocessor = make_preprocessor(["numeric"], ["category"], scale=True)

        training_matrix = preprocessor.fit_transform(training)
        evaluation_matrix = preprocessor.transform(evaluation)

        self.assertEqual(training_matrix.shape[1], evaluation_matrix.shape[1])
        self.assertTrue(np.isfinite(np.asarray(evaluation_matrix)).all())

    def test_shared_run_result_preserves_paradigm_fields_and_partial_status(self):
        models = [{"status": "success"}, {"status": "error"}]

        result = run_result(
            "unsupervised", "clustering", {"algorithms": ["kmeans"]}, models,
            rows_used=12,
        )

        self.assertEqual(result["learning_paradigm"], "unsupervised")
        self.assertEqual(result["paradigm"], "unsupervised")
        self.assertEqual(result["task_type"], "clustering")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["execution_status"], "success")
        self.assertEqual(result["models"], models)
        self.assertEqual(result["rows_used"], 12)

    def test_shared_run_result_reports_error_when_no_model_succeeds(self):
        result = run_result("reinforcement", "value_based", {}, [{"status": "error"}])

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["execution_status"], "error")

    def test_failed_result_uses_the_common_error_schema(self):
        result = failed_result(
            "self_supervised", "representation_learning", "invalid_algo",
            0.25, {"random_state": 3}, ValueError("invalid interface"),
        )

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["algorithm_id"], "invalid_algo")
        self.assertEqual(result["algorithm_name"], "invalid_algo")
        self.assertEqual(result["error"], "invalid interface")
        self.assertEqual(result["execution_time"], 0.25)

    def test_failed_registered_algorithm_keeps_its_discovery_display_name(self):
        result = failed_result(
            "supervised", "classification", "random_forest_clf",
            0.1, {}, RuntimeError("fit failed"),
        )
        self.assertEqual(result["algorithm_name"], "Random Forest")
        self.assertEqual(result["name"], result["algorithm_name"])

    def test_random_state_validation_is_shared_and_rejects_non_integer_values(self):
        self.assertEqual(read_random_state({"random_state": "7"}), 7)
        for value in (True, -1, 2.5, "invalid"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-negative integer"):
                read_random_state({"random_state": value})


if __name__ == "__main__":
    unittest.main()
