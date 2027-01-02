import importlib.util
import unittest

import numpy as np
from scipy import sparse

from app import app
from core.common.optimization import validate_non_supervised_resource_work
from core.discovery import discover, load_algorithm
from core.parameter_validation import validate_algorithm_parameters


OPTIONAL_DIMENSIONALITY_BACKENDS = {"umap", "opentsne", "pacmap"}


class OptionalDimensionalityRegistryTests(unittest.TestCase):
    def test_optional_ids_are_lazy_and_have_exact_library_provenance(self):
        catalog = discover(refresh=True)
        by_id = {item["id"]: item for item in catalog["algorithms"]}
        self.assertEqual(len(by_id), 139)
        self.assertEqual(catalog["diagnostics"], [])
        self.assertEqual(OPTIONAL_DIMENSIONALITY_BACKENDS & by_id.keys(), OPTIONAL_DIMENSIONALITY_BACKENDS)
        modules = {"umap": "umap", "opentsne": "openTSNE", "pacmap": "pacmap"}
        for algorithm_id, module_name in modules.items():
            item = by_id[algorithm_id]
            self.assertEqual(item["task_type"], "dimensionality_reduction")
            self.assertEqual(item["availability"] == "available", importlib.util.find_spec(module_name) is not None)
            self.assertIn(item["implementation_metadata"]["class"], {"UMAP", "TSNE", "PaCMAP"})
            if item["availability"] == "unavailable":
                with self.assertRaisesRegex(ValueError, "requirements-"):
                    load_algorithm(algorithm_id)

    def test_each_exposed_configuration_is_validated_against_context(self):
        by_id = {item["id"]: item for item in discover()["algorithms"]}
        for algorithm_id in OPTIONAL_DIMENSIONALITY_BACKENDS:
            with self.subTest(algorithm_id=algorithm_id):
                metadata = by_id[algorithm_id]
                defaults = validate_algorithm_parameters(metadata, {}, {"samples": 80, "features": 5})
                self.assertEqual(defaults["n_components"], 2)
                with self.assertRaises(ValueError):
                    validate_algorithm_parameters(metadata, {"n_components": 1000}, {"samples": 80, "features": 5})


@unittest.skipUnless(all(importlib.util.find_spec(name) is not None for name in ("umap", "openTSNE", "pacmap")),
                     "Optional dimensionality reduction packages are absent")
class OptionalDimensionalityRuntimeTests(unittest.TestCase):
    @staticmethod
    def data():
        rng = np.random.default_rng(490)
        groups = [rng.normal(loc=offset, scale=0.35, size=(24, 5)) for offset in (-3, 0, 3)]
        return np.vstack(groups)

    def test_actual_native_fits_and_inductive_transform_align_and_stay_finite(self):
        values = self.data()
        new_values = values[:7] + 0.03
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        parameters = {
            "umap": {"n_neighbors": 8, "random_state": 17},
            "opentsne": {"perplexity": 8.0, "n_iter": 300, "random_state": 17},
            "pacmap": {"n_neighbors": 8, "random_state": 17},
        }
        for algorithm_id in sorted(OPTIONAL_DIMENSIONALITY_BACKENDS):
            with self.subTest(algorithm_id=algorithm_id):
                metadata, module = load_algorithm(algorithm_id)
                estimator = module.create_estimator(parameters[algorithm_id])
                fitted = estimator.fit_transform(values)
                transformed = estimator.transform(new_values)
                self.assertEqual(fitted.shape, (len(values), 2))
                self.assertEqual(transformed.shape, (len(new_values), 2))
                self.assertTrue(np.isfinite(fitted).all())
                self.assertTrue(np.isfinite(transformed).all())
                self.assertEqual(metadata["implementation_metadata"]["library"],
                                 {"umap": "umap-learn", "opentsne": "openTSNE", "pacmap": "PaCMAP, FAISS"}[algorithm_id])

    def test_api_runs_three_backends_with_independent_instance_and_bounded_optional_trustworthiness(self):
        values = self.data()
        columns = {f"x{index}": values[:, index].tolist() for index in range(values.shape[1])}
        response = app.test_client().post("/api/unsupervised", json={
            "data": columns,
            "config": {"learning_paradigm": "unsupervised", "task_type": "dimensionality_reduction",
                       "roles": {name: "num" for name in columns}, "algorithms": sorted(OPTIONAL_DIMENSIONALITY_BACKENDS),
                       "algorithm_instances": [{"instance_id": "cfg_umap_second", "algorithm_id": "umap",
                                                "parameters": {"n_neighbors": 10, "random_state": 17}}],
                       "algorithm_params": {"opentsne": {"perplexity": 15.0}},
                       "evaluate_trustworthiness": True, "random_state": 17},
        })
        self.assertEqual(response.status_code, 200, response.get_json())
        models = response.get_json()["models"]
        self.assertEqual(len(models), 4)
        self.assertTrue(all(item["status"] == "success" for item in models), models)
        self.assertEqual(len({item["configuration_instance_id"] for item in models}), 4)
        for item in models:
            details = item["details"]
            output = np.asarray(details["transformed_values"], dtype=float)
            self.assertEqual(output.shape, (len(values), 2))
            self.assertTrue(np.isfinite(output).all())
            self.assertEqual(details["output_dimensions"], 2)
            self.assertNotIn("explained_variance_ratio", item["metrics"])
            self.assertTrue(0.0 <= item["metrics"]["trustworthiness"] <= 1.0)
            self.assertEqual(item["metrics"]["trustworthiness_sample_count"], len(values))
            self.assertEqual(details["embedding_semantics"], "Coordinates are learned embedding axes; they do not identify original input features.")

    def test_umap_accepts_sparse_input_and_resource_guard_bounds_aggregate_fits(self):
        metadata, module = load_algorithm("umap")
        values = sparse.csr_matrix(self.data()[:40])
        embedding = module.create_estimator({"n_neighbors": 6, "n_epochs": 30, "random_state": 6}).fit_transform(values)
        self.assertEqual(embedding.shape, (40, 2))
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        ids = ["umap", "opentsne", "pacmap"]
        overrides = {"umap": {"n_epochs": 500}, "opentsne": {"n_iter": 2000}, "pacmap": {}}
        with self.assertRaisesRegex(ValueError, "temporary working memory|safety limit"):
            validate_non_supervised_resource_work(ids, catalog, overrides, 50_000, 300, "dimensionality_reduction")

    def test_opentsne_rejects_perplexity_that_native_fit_would_silently_lower(self):
        catalog = {item["id"]: item for item in discover()["algorithms"]}
        with self.assertRaisesRegex(ValueError, "native no-adjustment limit"):
            validate_non_supervised_resource_work(
                ["opentsne"], catalog, {"opentsne": {"perplexity": 30.0}},
                rows=72, features=5, task_type="dimensionality_reduction",
            )


