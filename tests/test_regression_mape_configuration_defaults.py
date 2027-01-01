import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor

from benchmark import run_benchmark


class RegressionMapeAndDefaultConfigurationTests(unittest.TestCase):
    def test_native_gamma_parent_selection_runs_one_fit_per_outer_fold(self):
        frame = pd.DataFrame({
            "signal": np.linspace(0.2, 4.0, 25),
            "curve": np.linspace(1.0, 3.0, 25) ** 2,
            "demand": np.linspace(40.0, 140.0, 25),
        })
        config = {
            "task": "regression",
            "roles": {"signal": "num", "curve": "num", "demand": "target_reg"},
            "algorithms": ["gamma_reg"],
            "evaluation_method": "kfold",
            "n_splits": 5,
            "random_state": 42,
        }
        original_fit = GammaRegressor.fit
        fit_calls = 0

        def count_fit(estimator, *args, **kwargs):
            nonlocal fit_calls
            fit_calls += 1
            return original_fit(estimator, *args, **kwargs)

        with patch.object(GammaRegressor, "fit", count_fit):
            result = run_benchmark(frame, config)

        self.assertEqual(result["split_count"], 5)
        self.assertEqual(fit_calls, 5)
        self.assertEqual([model["name"] for model in result["models"]], ["Gamma Regression"])
        self.assertEqual(result["models"][0]["status"], "success")


if __name__ == "__main__":
    unittest.main()
