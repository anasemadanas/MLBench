import unittest

import numpy as np
import pandas as pd

from benchmark import run_benchmark
from core.result_schema import dataframe_fingerprint
from core.semi_supervised import run_semi_supervised
from core.self_supervised import run_self_supervised
from core.unsupervised import run_unsupervised


class Phase23ProvenanceTests(unittest.TestCase):
    def test_fingerprint_is_stable_and_distinguishes_values_order_and_schema(self):
        frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": ["a", "b", "a"]})
        fingerprint = dataframe_fingerprint(frame)
        self.assertEqual(fingerprint, dataframe_fingerprint(frame.copy()))
        self.assertNotEqual(fingerprint["sha256"], dataframe_fingerprint(frame.iloc[::-1])["sha256"])
        changed = frame.copy()
        changed.loc[0, "x"] = 1.5
        self.assertNotEqual(fingerprint["sha256"], dataframe_fingerprint(changed)["sha256"])
        category_a = pd.DataFrame({"kind": pd.Categorical(["a", "b"], categories=["a", "b", "unused"], ordered=True)})
        category_b = pd.DataFrame({"kind": pd.Categorical(["a", "b"], categories=["a", "b"], ordered=True)})
        self.assertNotEqual(dataframe_fingerprint(category_a)["sha256"],
                            dataframe_fingerprint(category_b)["sha256"])
        self.assertEqual((fingerprint["rows"], fingerprint["columns"]), (3, 2))

    def test_supervised_result_distinguishes_training_and_external_test_data(self):
        training = pd.DataFrame({"x": np.arange(20, dtype=float), "target": np.arange(20, dtype=float) * 2})
        external = pd.DataFrame({"x": [30.0, 31.0, 32.0, 33.0], "target": [60.0, 62.0, 64.0, 66.0]})
        result = run_benchmark(training, {
            "task": "regression", "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["linear_regression"], "evaluation_method": "external_test",
            "test_size": 0.25, "random_state": 17,
        }, external_test_frame=external)
        self.assertEqual(result["data_fingerprint"], dataframe_fingerprint(training))
        self.assertEqual(result["external_test_fingerprint"], dataframe_fingerprint(external))
        self.assertNotEqual(result["data_fingerprint"]["sha256"], result["external_test_fingerprint"]["sha256"])

    def test_non_supervised_data_runners_include_the_input_fingerprint(self):
        unsupervised = pd.DataFrame({"x": [0., 0.1, 4., 4.1, 0.2, 4.2], "z": [0., 0.2, 4., 4.2, 0.1, 4.1]})
        clustered = run_unsupervised(unsupervised, {
            "task_type": "clustering", "algorithms": ["kmeans"],
            "roles": {"x": "num", "z": "num"}, "random_state": 5,
            "algorithm_params": {"kmeans": {"n_clusters": 2, "n_init": 1}},
        })
        self.assertEqual(clustered["data_fingerprint"], dataframe_fingerprint(unsupervised))

        semi = pd.DataFrame({"x": np.arange(40, dtype=float), "target": np.tile(["a", "b"], 20)})
        semi_result = run_semi_supervised(semi, {
            "algorithms": ["label_spreading"], "roles": {"x": "num", "target": "target_clf"},
            "labeled_ratio": 0.4, "random_state": 7,
        })
        self.assertEqual(semi_result["data_fingerprint"], dataframe_fingerprint(semi))

        pretraining = pd.DataFrame({"x": np.linspace(-1, 1, 16), "z": np.arange(16, dtype=float)})
        downstream = pretraining.iloc[:12].copy()
        downstream["label"] = ["low", "high"] * 6
        self_result = run_self_supervised(pretraining, {
            "algorithms": ["linear_autoencoder"], "feature_columns": ["x", "z"],
            "evaluation_feature_columns": ["x", "z"], "evaluation_target": "label",
            "algorithm_params": {"linear_autoencoder": {"embedding_dim": 1, "epochs": 4}},
            "random_state": 3,
        }, evaluation_frame=downstream)
        self.assertEqual(self_result["data_fingerprint"], dataframe_fingerprint(pretraining))
        self.assertEqual(self_result["evaluation_data_fingerprint"], dataframe_fingerprint(downstream))


if __name__ == "__main__":
    unittest.main()
