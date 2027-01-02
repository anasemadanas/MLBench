from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from core.discovery import discover
from core.unsupervised import run_unsupervised


class UnsupervisedMetricApplicabilityTests(unittest.TestCase):
    def test_silhouette_is_computed_when_noise_leaves_valid_two_cluster_sample(self):
        labels = np.array([0, 0, 1, -1])

        class FixedLabelsEstimator:
            def fit_predict(self, matrix):
                self.labels_ = labels
                return labels

        metadata = next(
            item for item in discover()["algorithms"] if item["id"] == "dbscan"
        )
        fake_module = SimpleNamespace(
            create_estimator=lambda _parameters: FixedLabelsEstimator()
        )
        frame = pd.DataFrame({"feature": [0.0, 0.2, 5.0, 100.0]})
        config = {
            "algorithms": ["dbscan"],
            "algorithm_params": {"dbscan": {"min_samples": 2}},
            "task_type": "clustering",
            "roles": {"feature": "num"},
        }

        with patch(
            "core.unsupervised.load_algorithm",
            return_value=(metadata, fake_module),
        ):
            result = run_unsupervised(frame, config)

        model = result["models"][0]
        self.assertEqual(model["status"], "success")
        self.assertEqual(model["metrics"]["number_of_clusters"], 2)
        self.assertEqual(model["metrics"]["noise_points"], 1)
        filtered = model["details"]["visualization_points"]
        expected = silhouette_score(np.asarray(filtered)[:3], labels[:3])
        self.assertAlmostEqual(model["metrics"]["silhouette_score"], expected)

    def test_unsupervised_api_executes_one_bounded_clustering_run(self):
        from app import app

        client = app.test_client()
        response = client.post(
            "/api/unsupervised",
            json={
                "data": {"x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2]},
                "config": {
                    "learning_paradigm": "unsupervised",
                    "algorithms": ["kmeans"],
                    "task_type": "clustering",
                    "roles": {"x": "num"},
                    "algorithm_params": {"kmeans": {"n_clusters": 2}},
                },
            },
        )

        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(len(payload["models"]), 1)
        self.assertEqual(payload["models"][0]["status"], "success")
        self.assertEqual(payload["models"][0]["metrics"]["number_of_clusters"], 2)


if __name__ == "__main__":
    unittest.main()
