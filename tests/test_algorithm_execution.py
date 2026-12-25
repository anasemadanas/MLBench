import io
import json
import unittest
from pathlib import Path

from app import app, validate_paradigm_file
from benchmark import CLASSIFICATION, REGRESSION
import dataset_store
from core.discovery import ALGORITHM_ROOT, discover, load_algorithm


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = (
    "x,z,category,target\n"
    + "".join(
        f"{index},{index % 7},{'red' if index % 2 else 'blue'},{'yes' if index % 2 else 'no'}\n"
        for index in range(40)
    )
).encode()


class AlgorithmExecutionTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.dataset_ids = {}
        self._upload("supervised")
        for paradigm in ("unsupervised", "semi_supervised", "self_supervised"):
            self._upload(paradigm)

    def tearDown(self):
        for dataset_id in self.dataset_ids.values():
            dataset_store.remove_dataset(dataset_id)

    def _upload(self, paradigm):
        endpoint = "/api/preview" if paradigm == "supervised" else f"/api/paradigms/{paradigm}/datasets"
        response = self.client.post(
            endpoint,
            data={
                "dataset": (io.BytesIO(SAMPLE_CSV), f"{paradigm}.csv"),
                **({"paradigm": paradigm} if paradigm == "supervised" else {}),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        dataset_id = response.get_json()["dataset_id"]
        self.dataset_ids[paradigm] = dataset_id
        return dataset_id

    def _run(self, paradigm, algorithms, algorithm_params=None):
        dataset_id = self.dataset_ids.get(paradigm)
        if paradigm == "supervised":
            config = {
                "learning_paradigm": "supervised",
                "task": "classification",
                "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
                "algorithms": algorithms,
                "evaluation_method": "holdout",
                "test_size": 0.25,
                "random_state": 3,
                **({"algorithm_params": algorithm_params} if algorithm_params is not None else {}),
            }
            response = self.client.post(
                "/api/benchmark",
                data={"dataset_id": dataset_id, "config": json.dumps(config)},
                content_type="multipart/form-data",
            )
        elif paradigm == "unsupervised":
            config = {
                "learning_paradigm": paradigm,
                "task_type": "clustering",
                "roles": {"x": "num", "z": "num"},
                "algorithms": algorithms,
                "algorithm_params": {"dbscan": {"min_samples": 3}},
                "random_state": 3,
            }
            response = self.client.post(
                "/api/unsupervised", json={"dataset_id": dataset_id, "config": config}
            )
        elif paradigm == "semi_supervised":
            config = {
                "learning_paradigm": paradigm,
                "task_type": "classification",
                "roles": {"x": "num", "z": "num", "category": "cat", "target": "target_clf"},
                "algorithms": algorithms,
                "labeled_ratio": 0.5,
                "random_state": 3,
            }
            response = self.client.post(
                "/api/semi-supervised", json={"dataset_id": dataset_id, "config": config}
            )
        elif paradigm == "self_supervised":
            config = {
                "learning_paradigm": paradigm,
                "task_type": "representation_learning",
                "feature_columns": ["x", "z"],
                "algorithms": algorithms,
                "algorithm_params": {
                    "linear_autoencoder": {"embedding_dim": 1, "epochs": 4, "learning_rate": 0.01},
                    "linear_contrastive": {"embedding_dim": 1, "epochs": 4, "learning_rate": 0.01},
                },
                "random_state": 3,
            }
            response = self.client.post(
                "/api/self-supervised",
                json={"pretraining_dataset_id": dataset_id, "config": config},
            )
        else:
            config = {
                "learning_paradigm": paradigm,
                "task_type": "value_based",
                "algorithms": algorithms,
                "episodes": 4,
                "max_steps_per_episode": 12,
                "environment": {"type": "GridWorld", "rows": 4, "columns": 4},
                "random_state": 3,
            }
            response = self.client.post("/api/reinforcement", json={"config": config})
        return response

    def test_api_runs_single_and_multiple_selected_algorithms_for_each_paradigm(self):
        selections = {
            "supervised": (["knn"], ["knn", "logistic_regression"]),
            "unsupervised": (["kmeans"], ["kmeans", "dbscan"]),
            "semi_supervised": (["label_spreading"], ["label_spreading", "self_training"]),
            "self_supervised": (["linear_autoencoder"], ["linear_autoencoder", "linear_contrastive"]),
            "reinforcement": (["q_learning"], ["q_learning", "sarsa"]),
        }
        for paradigm, (single, multiple) in selections.items():
            with self.subTest(paradigm=paradigm, count="single"):
                single_response = self._run(paradigm, single)
                self.assertEqual(single_response.status_code, 200, single_response.get_json())
                single_result = single_response.get_json()
                self.assertEqual(single_result["learning_paradigm"], paradigm)
                self.assertEqual(
                    [model.get("algorithm_id", model.get("algorithm")) for model in single_result["models"]],
                    single,
                )
                self.assertEqual(single_result["models"][0]["status"], "success", single_result["models"][0])

            with self.subTest(paradigm=paradigm, count="multiple"):
                multi_response = self._run(paradigm, multiple)
                self.assertEqual(multi_response.status_code, 200, multi_response.get_json())
                multi_result = multi_response.get_json()
                self.assertEqual(multi_result["learning_paradigm"], paradigm)
                self.assertEqual(
                    {model.get("algorithm_id", model.get("algorithm")) for model in multi_result["models"]},
                    set(multiple),
                )
                self.assertTrue(all(model["status"] == "success" for model in multi_result["models"]))

    def test_frontend_shaped_request_runs_every_current_supervised_algorithm(self):
        metadata = {item["id"]: item for item in discover()["algorithms"]}
        parameters = {
            algorithm_id: metadata[algorithm_id]["parameters"]
            for algorithm_id in CLASSIFICATION
        }
        response = self._run("supervised", CLASSIFICATION, parameters)
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(
            {model["algorithm"] for model in models},
            set(CLASSIFICATION),
        )
        self.assertTrue(all(model["status"] == "success" for model in models), models)

    def test_knn_accepts_valid_k_and_rejects_invalid_or_oversized_values(self):
        for k in (1, 5, 15):
            with self.subTest(k=k):
                result = self._run(
                    "supervised",
                    ["knn"],
                    {"knn": {"n_neighbors": k}},
                ).get_json()["models"][0]
                self.assertEqual(result["status"], "success", result)
                self.assertEqual(
                    result["algorithm_configuration"]["parameters"]["n_neighbors"],
                    k,
                )

        for k in (0, -1, 2.5, True):
            with self.subTest(invalid_k=k):
                result = self._run(
                    "supervised",
                    ["knn"],
                    {"knn": {"n_neighbors": k}},
                ).get_json()["models"][0]
                self.assertEqual(result["status"], "error")
                self.assertIn("positive integer", result["error"])
                self.assertIn("ValueError", result["traceback"])

        response = self._run(
            "supervised",
            ["knn", "logistic_regression"],
            {"knn": {"n_neighbors": 31}},
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        models = {model["algorithm"]: model for model in response.get_json()["models"]}
        knn = models["knn"]
        logistic = models["logistic_regression"]
        self.assertEqual(knn["status"], "error")
        self.assertIn("training sample count (30)", knn["error"])
        self.assertEqual(logistic["status"], "success", logistic)

    def test_invalid_selection_is_reported_without_discarding_compatible_results(self):
        selections = {
            "supervised": ["knn", "invalid_algorithm"],
            "unsupervised": ["kmeans", "invalid_algorithm"],
            "semi_supervised": ["label_spreading", "invalid_algorithm"],
            "self_supervised": ["linear_autoencoder", "invalid_algorithm"],
            "reinforcement": ["q_learning", "invalid_algorithm"],
        }
        for paradigm, algorithms in selections.items():
            with self.subTest(paradigm=paradigm):
                response = self._run(paradigm, algorithms)
                self.assertEqual(response.status_code, 200, response.get_json())
                models = response.get_json()["models"]
                self.assertEqual(models[0]["status"], "success", models[0])
                self.assertEqual(models[1]["status"], "error")
                self.assertTrue(models[1]["error"])
                self.assertIn(models[1]["error"], models[1]["traceback"])
                self.assertIn("Traceback (most recent call last)", models[1]["traceback"])

    def test_all_failed_run_returns_each_algorithm_error_and_traceback(self):
        response = self._run("supervised", ["missing_one", "missing_two"])
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["execution_status"], "error")
        self.assertEqual(len(result["models"]), 2)
        for model in result["models"]:
            with self.subTest(algorithm=model["algorithm"]):
                self.assertEqual(model["status"], "error")
                self.assertIn("Unknown discovered algorithm", model["error"])
                self.assertIn(model["error"], model["traceback"])

    def test_selected_algorithm_from_another_unsupervised_task_is_not_routed_to_clustering(self):
        response = self._run("unsupervised", ["kmeans", "pca"])
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(models[0]["status"], "success", models[0])
        self.assertEqual(models[1]["status"], "error")
        self.assertIn("not clustering", models[1]["error"])

    def test_builtin_algorithms_are_listed_and_implementation_sources_are_in_algorithms(self):
        response = self.client.get("/api/algorithms")
        self.assertEqual(response.status_code, 200)
        listed = {item["id"] for item in response.get_json()["algorithms"]}
        expected = set(CLASSIFICATION) | set(REGRESSION) | {
            "kmeans", "dbscan", "agglomerative", "pca", "tsne",
            "self_training", "label_propagation", "label_spreading",
            "linear_autoencoder", "linear_contrastive", "q_learning", "sarsa",
        }
        self.assertTrue(expected.issubset(listed))

        algorithm_root = (ROOT / "algorithms").resolve()
        sources = [path for path in algorithm_root.rglob("*.py") if path.name != "__init__.py"]
        self.assertTrue(sources)
        for source in sources:
            with self.subTest(source=source.relative_to(ROOT)):
                self.assertEqual(source.resolve().is_relative_to(algorithm_root), True)
        self.assertFalse(any((ROOT / "supervised").rglob("*.py")))

        discovered = discover()
        self.assertTrue(
            {item["id"] for item in discovered["algorithms"]}.issubset(listed)
        )
        self.assertTrue(any(
            item["origin"] == "built-in"
            for item in discovered["algorithms"]
            if item["learning_paradigm"] == "supervised"
        ))

    def test_trusted_supervised_extension_is_discovered_from_its_task_folder_and_executed(self):
        source = ROOT / "algorithms" / "supervised" / "classification" / "test_local_external_temporary.py"
        source.write_text(
            """
from sklearn.dummy import DummyClassifier

ALGORITHM = {
    "id": "local_external_temporary",
    "name": "Local External Test",
    "description": "Temporary trusted local extension test.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"strategy": "most_frequent"},
}

def create_estimator(parameters=None):
    return DummyClassifier(**dict(parameters or {}))
""",
            encoding="utf-8",
        )
        try:
            ids = {item["id"] for item in discover(refresh=True)["algorithms"]}
            self.assertIn("local_external_temporary", ids)
            response = self._run("supervised", ["knn", "local_external_temporary"])
            self.assertEqual(response.status_code, 200, response.get_json())
            models = response.get_json()["models"]
            self.assertEqual([model.get("algorithm_id", model.get("algorithm")) for model in models],
                             ["knn", "local_external_temporary"])
            self.assertTrue(all(model["status"] == "success" for model in models))
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)

    def test_new_builtin_supervised_algorithm_needs_no_registry_edit(self):
        source = ROOT / "algorithms" / "supervised" / "classification" / "test_local_builtin_temporary.py"
        source.write_text(
            """
from sklearn.dummy import DummyClassifier

ALGORITHM = {
    "id": "local_builtin_temporary",
    "name": "Local Built-in Test",
    "description": "Temporary built-in discovery test.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}

def create_model():
    return DummyClassifier(strategy="most_frequent"), False
""",
            encoding="utf-8",
        )
        try:
            discover(refresh=True)
            response = self._run("supervised", ["local_builtin_temporary"])
            self.assertEqual(response.status_code, 200, response.get_json())
            model = response.get_json()["models"][0]
            self.assertEqual(model["status"], "success", model)
            self.assertEqual(
                model.get("algorithm_id", model.get("algorithm")),
                "local_builtin_temporary",
            )
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)

    def test_algorithm_catalog_uses_discovery_without_plugin_management_routes(self):
        response = self.client.get("/api/algorithms")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertNotIn("plugins", body)
        self.assertTrue(body["algorithms"])
        self.assertTrue(all(item["origin"] != "plugin" for item in body["algorithms"]))
        ids = [item["id"] for item in body["algorithms"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(
            item["paradigm"] == item["learning_paradigm"]
            and item["category"] == item["task_type"]
            and item["task_type"] in item["supported_task_types"]
            for item in body["algorithms"]
        ))
        self.assertFalse(any(
            rule.rule.startswith("/api/plugins")
            for rule in app.url_map.iter_rules()
        ))

    def test_family_catalog_groups_only_real_implementations(self):
        response = self.client.get("/api/algorithms")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        families = {
            (family["paradigm"], family["category"], family["family_id"]): family
            for family in body["families"]
        }
        naive_bayes = families[("supervised", "classification", "naive_bayes")]
        self.assertEqual(
            {variant["id"] for variant in naive_bayes["variants"]},
            {"naive_bayes", "categorical_naive_bayes"},
        )
        self.assertEqual(
            {variant["variant_id"] for variant in naive_bayes["variants"]},
            {"gaussian", "categorical_laplace"},
        )
        decision_tree = families[("supervised", "classification", "decision_tree")]
        self.assertEqual(
            {variant["id"] for variant in decision_tree["variants"]},
            {"decision_tree_clf", "categorical_id3"},
        )
        self.assertIn("decision_tree_id3", {item["id"] for item in body["algorithms"]})
        legacy_entropy = next(item for item in body["algorithms"] if item["id"] == "decision_tree_id3")
        self.assertEqual(legacy_entropy["compatibility_alias_of"], "decision_tree_clf")
        for item in body["algorithms"]:
            self.assertTrue(item["family_id"])
            self.assertTrue(item["family_name"])
            self.assertTrue(item["variant_id"])
            self.assertTrue(item["variant_name"])
            self.assertEqual(item["implementation_status"], "implemented")
            self.assertEqual(item["availability"], "available")
            self.assertEqual(item["parameters"], item["default_parameters"])
            self.assertEqual(item["supported_tasks"], item["supported_task_types"])

        # Both selected variants preserve the original IDs and real factories.
        result = self._run("supervised", ["naive_bayes", "categorical_naive_bayes"])
        self.assertEqual(result.status_code, 200, result.get_json())
        models = result.get_json()["models"]
        self.assertEqual(
            [model.get("algorithm_id", model["algorithm"]) for model in models],
            ["naive_bayes", "categorical_naive_bayes"],
        )
        self.assertTrue(all(model["status"] == "success" for model in models), models)
        parameterized = self._run(
            "supervised",
            ["categorical_naive_bayes"],
            {"categorical_naive_bayes": {"alpha": 2.5}},
        ).get_json()["models"][0]
        self.assertEqual(parameterized["algorithm_configuration"]["parameters"]["alpha"], 2.5)

    def test_unimplemented_variant_is_listed_unavailable_and_cannot_load(self):
        source = ALGORITHM_ROOT / "supervised" / "classification" / "test_unimplemented_variant.py"
        source.write_text(
            """
ALGORITHM = {
    "id": "test_unimplemented_variant",
    "name": "Unimplemented test variant",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "test_unimplemented",
    "variant_name": "Unimplemented test variant",
    "description": "Metadata-only test case.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
    "implementation_status": "unimplemented",
}
""",
            encoding="utf-8",
        )
        try:
            discover(refresh=True)
            response = self.client.get("/api/algorithms")
            self.assertEqual(response.status_code, 200)
            item = next(
                item for item in response.get_json()["algorithms"]
                if item["id"] == "test_unimplemented_variant"
            )
            self.assertEqual(item["availability"], "unavailable")
            self.assertEqual(item["status"], "unavailable")
            with self.assertRaisesRegex(ValueError, "unavailable"):
                load_algorithm(item["id"])
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)

    def test_discovery_rejects_duplicate_variant_metadata(self):
        source = ALGORITHM_ROOT / "supervised" / "classification" / "test_duplicate_variant.py"
        source.write_text(
            """
ALGORITHM = {
    "id": "test_duplicate_variant",
    "name": "Duplicate test variant",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "gaussian",
    "variant_name": "Duplicate Gaussian",
    "description": "Duplicate metadata test case.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "implementation_status": "unimplemented",
}
""",
            encoding="utf-8",
        )
        try:
            discover(refresh=True)
            result = discover(refresh=True)
            self.assertNotIn(
                "test_duplicate_variant",
                {item["id"] for item in result["algorithms"]},
            )
            self.assertTrue(any(
                item["file"] == str(source) and "Duplicate algorithm variant" in item["error"]
                for item in result["diagnostics"]
            ))
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)


if __name__ == "__main__":
    unittest.main()
