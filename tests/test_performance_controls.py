import io
import gzip
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from werkzeug.datastructures import FileStorage
from sklearn.tree import DecisionTreeClassifier

import dataset_store
import benchmark_report_store
import benchmark as benchmark_module
import core.reinforcement as reinforcement
import core.unsupervised as unsupervised
import core.semi_supervised as semi_supervised
import core.self_supervised as self_supervised
import core.common.optimization as optimization
import core.common.resource_limits as resource_limits
import numpy as np
from app import app, store_benchmark_report
from benchmark import run_benchmark
from core.common.optimization import (
    estimated_preprocessing_work, estimated_total_model_fits, model_fit_units, successive_halving_candidate_fits,
    estimated_permutation_work,
    validate_optimization,
    WorkloadConfirmationRequired, workload_configuration_digest,
    validate_workload_confirmation,
)


class PerformanceControlsTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.upload_dir = Path(self.temp_dir.name)
        self.upload_dir_patch = patch.object(dataset_store, "UPLOAD_DIR", self.upload_dir)
        self.upload_dir_patch.start()
        self.addCleanup(self.upload_dir_patch.stop)
        dataset_store.clear_parsed_cache()

    def tearDown(self):
        dataset_store.clear_parsed_cache()

    def _upload(self, content=b"x,target\n0,a\n1,a\n2,b\n3,b\n4,a\n5,b\n"):
        response = self.client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(content), "sample.csv"), "paradigm": "supervised"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["dataset_id"]

    def _benchmark(self, dataset_id):
        return self.client.post("/api/benchmark", data={
            "dataset_id": dataset_id,
            "config": '{"task":"classification","roles":{"x":"num","target":"target_clf"},"algorithms":["decision_tree_clf"],"evaluation_method":"holdout","test_size":0.25,"random_state":5}',
        })

    def test_preprocessing_workload_estimate_includes_all_fold_local_fits_and_enforces_bounds(self):
        work = estimated_preprocessing_work(
            ["decision_tree_clf"], 5, 100, preprocessing={"numeric_imputation": "knn"},
            numeric_features=2,
        )
        self.assertEqual(work, 0.1)
        with self.assertRaisesRegex(ValueError, "limited to 2,500 rows"):
            estimated_preprocessing_work(
                ["decision_tree_clf"], 5, 2501,
                preprocessing={"numeric_imputation": "knn"}, numeric_features=2,
            )

    def test_feature_selection_cost_is_included_in_estimator_fit_estimate(self):
        from core.common.optimization import model_fit_costs
        metadata = {"decision_tree_clf": {"id": "decision_tree_clf", "default_parameters": {}}}
        self.assertEqual(model_fit_costs(["decision_tree_clf"], metadata,
                                         feature_selection={"method": "select_from_model"})["decision_tree_clf"], 33)
        self.assertEqual(model_fit_costs(["decision_tree_clf"], metadata,
                                         feature_selection={"method": "rfe", "max_features": 3, "step": 0.5},
                                         feature_count=10)["decision_tree_clf"], 4)

    def test_permutation_importance_work_is_bounded_and_tuned_models_are_skipped(self):
        self.assertEqual(estimated_permutation_work(
            ["plain", "tuned"], [20] * 5, 3, True,
            {"parameter_spaces": {"tuned": {"C": [0.1, 1.0]}}},
        ), 1000)
        self.assertEqual(estimated_permutation_work(["wide"], [300] * 5, 201, True), 0)
        with self.assertRaisesRegex(ValueError, "held-out prediction evaluations"):
            estimated_permutation_work([f"model-{index}" for index in range(100)], [300] * 5, 200, True)

    def test_repeated_benchmarks_reuse_parsed_data_and_never_mutate_cache(self):
        from app import load_dataset as real_load_dataset

        with patch("app.load_dataset", wraps=real_load_dataset) as parser:
            dataset_id = self._upload()
            self.assertEqual(parser.call_count, 1)
            first = self._benchmark(dataset_id)
            second = self._benchmark(dataset_id)
        self.assertEqual(first.status_code, 200, first.get_json())
        self.assertEqual(second.status_code, 200, second.get_json())
        self.assertEqual(parser.call_count, 1)
        stored = dataset_store.get_dataset(dataset_id, "supervised")
        frame = dataset_store.get_cached_frame(dataset_id, "supervised", stored[0])
        self.assertEqual(frame["target"].tolist(), ["a", "a", "b", "b", "a", "b"])

    def test_cache_isolates_dataset_and_paradigm_and_returns_deep_copies(self):
        path = self.upload_dir / "cache.csv"
        path.write_bytes(b"data")
        source = pd.DataFrame({"value": [["original"]]})
        self.assertTrue(dataset_store.cache_frame("a" * 32, "supervised", path, source))
        returned = dataset_store.get_cached_frame("a" * 32, "supervised", path)
        returned.at[0, "value"].append("changed")
        self.assertEqual(
            dataset_store.get_cached_frame("a" * 32, "supervised", path).at[0, "value"],
            ["original"],
        )
        self.assertIsNone(dataset_store.get_cached_frame("b" * 32, "supervised", path))
        self.assertIsNone(dataset_store.get_cached_frame("a" * 32, "unsupervised", path))

    def test_cache_parallel_access_keeps_accounting_within_memory_limit(self):
        path = self.upload_dir / "parallel.csv"
        path.write_bytes(b"data")
        frame = pd.DataFrame({"value": list(range(10))})

        def access(index):
            dataset_id = f"{index:032x}"
            dataset_store.cache_frame(dataset_id, "supervised", path, frame)
            cached = dataset_store.get_cached_frame(dataset_id, "supervised", path)
            return cached is not None

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(access, range(20)))
        self.assertTrue(all(results))
        info = dataset_store.parsed_cache_info()
        self.assertLessEqual(info["bytes"], info["max_bytes"])

    def test_cache_ttl_and_memory_limit_safely_fall_back_to_parse(self):
        path = self.upload_dir / "cache.csv"
        path.write_bytes(b"data")
        frame = pd.DataFrame({"value": [1, 2, 3]})
        with patch.object(dataset_store, "PARSED_CACHE_MAX_BYTES", 1):
            self.assertFalse(dataset_store.cache_frame("a" * 32, "supervised", path, frame))
        with patch.object(dataset_store, "PARSED_CACHE_TTL_SECONDS", 0):
            self.assertFalse(dataset_store.cache_frame("a" * 32, "supervised", path, frame))
            self.assertIsNone(dataset_store.get_cached_frame("a" * 32, "supervised", path))

        frame_size = int(frame.memory_usage(index=True, deep=True).sum())
        with patch.object(dataset_store, "PARSED_CACHE_MAX_BYTES", frame_size):
            self.assertTrue(dataset_store.cache_frame("a" * 32, "supervised", path, frame))
            self.assertTrue(dataset_store.cache_frame("b" * 32, "supervised", path, frame))
            info = dataset_store.parsed_cache_info()
            self.assertLessEqual(info["bytes"], frame_size)
            self.assertEqual(info["entries"], 1)

        with patch.object(dataset_store, "PARSED_CACHE_TTL_SECONDS", 1), patch.object(
            dataset_store.time, "monotonic", side_effect=[100.0, 100.0, 102.0]
        ):
            dataset_store.clear_parsed_cache()
            self.assertTrue(dataset_store.cache_frame("a" * 32, "supervised", path, frame))
            self.assertIsNone(dataset_store.get_cached_frame("a" * 32, "supervised", path))

    def test_storage_limits_reject_upload_without_leaving_partial_files(self):
        upload = FileStorage(stream=io.BytesIO(b"too large"), filename="large.csv")
        with patch.object(dataset_store, "MAX_UPLOAD_BYTES", 2):
            with self.assertRaisesRegex(ValueError, "upload limit"):
                dataset_store.save_upload(upload, ".csv")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

        upload = FileStorage(stream=io.BytesIO(b"ok"), filename="small.csv")
        with patch.object(dataset_store, "MAX_STORAGE_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "storage is limited"):
                dataset_store.save_upload(upload, ".csv")
        self.assertEqual(list(self.upload_dir.iterdir()), [])

    def test_expiration_cleanup_removes_only_expired_safe_dataset_files(self):
        client = self.client
        old_response = client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(b"x,target\n0,a\n1,b\n"), "old.csv")},
            content_type="multipart/form-data",
        )
        current_response = client.post(
            "/api/preview",
            data={"dataset": (io.BytesIO(b"x,target\n0,a\n1,b\n"), "current.csv")},
            content_type="multipart/form-data",
        )
        old_id = old_response.get_json()["dataset_id"]
        current_id = current_response.get_json()["dataset_id"]
        old_meta = dataset_store._meta_path(old_id)
        os.utime(old_meta, (time.time() - 100, time.time() - 100))
        with patch.object(dataset_store, "RETENTION_SECONDS", 50):
            dataset_store.cleanup_expired()
            self.assertIsNone(dataset_store.get_dataset(old_id, "supervised"))
            self.assertIsNotNone(dataset_store.get_dataset(current_id, "supervised"))

    def test_aggregate_fit_budget_accounts_for_algorithms_folds_and_search(self):
        self.assertEqual(estimated_total_model_fits(["a", "b"], 3), 6)
        search_settings = {
            "method": "grid_search", "cv": 2, "n_iter": 2,
            "parameter_spaces": {"a": {"max_depth": [1, 2]}},
        }
        with patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 10):
            self.assertEqual(estimated_total_model_fits(["a", "b"], 2, search_settings), 12)

    def test_workload_confirmation_soft_limit_hard_limit_and_configuration_binding(self):
        config = {"algorithms": ["decision_tree_clf"], "n_splits": 5, "test_size": 0.2}
        with patch.object(optimization, "SOFT_WORKLOAD_FIT_LIMIT", 5), patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 20):
            validate_workload_confirmation(config, 5)
            with self.assertRaises(WorkloadConfirmationRequired) as missing:
                validate_workload_confirmation(config, 6)
            self.assertEqual(missing.exception.response["code"], "workload_confirmation_required")
            config["workload_confirmation"] = {
                "accepted": True, "estimated_fit_units": 6,
                "configuration_digest": workload_configuration_digest(config),
            }
            validate_workload_confirmation(config, 6)
            config["n_splits"] = 6
            with self.assertRaises(WorkloadConfirmationRequired):
                validate_workload_confirmation(config, 6)

    def test_server_higher_estimate_and_hard_limit_cannot_be_confirmed_away(self):
        config = {"algorithms": ["tree"], "workload_confirmation": {"accepted": True, "estimated_fit_units": 9}}
        with patch.object(optimization, "SOFT_WORKLOAD_FIT_LIMIT", 5), patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 15):
            with self.assertRaises(WorkloadConfirmationRequired) as mismatch:
                validate_workload_confirmation(config, 10)
            self.assertEqual(mismatch.exception.response["code"], "workload_estimate_mismatch")
        with patch.object(optimization, "SOFT_WORKLOAD_FIT_LIMIT", 5), patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 10):
            config["workload_confirmation"]["estimated_fit_units"] = 20
            config["workload_confirmation"]["configuration_digest"] = workload_configuration_digest(config)
            with self.assertRaisesRegex(ValueError, "above the hard limit"):
                validate_workload_confirmation(config, 11)

    def test_workload_configuration_digest_normalizes_integral_float_values(self):
        config = {"n_splits": 5, "training_size": 70.0}
        self.assertEqual(workload_configuration_digest(config), workload_configuration_digest({"training_size": 70, "n_splits": 5}))
        self.assertNotEqual(workload_configuration_digest({"metadata": {"workload_confirmation": "a"}}),
                            workload_configuration_digest({"metadata": {"workload_confirmation": "b"}}))
        for value, canonical in ((1e-6, '{"threshold":"0.000001"}'),
                                 (1.2e-7, '{"threshold":"1.2e-7"}'),
                                 (1e21, '{"threshold":"1e+21"}')):
            self.assertEqual(workload_configuration_digest({"threshold": value}),
                             hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    def test_insecure_context_fallback_digest_is_accepted_by_server(self):
        config = {"n": 1}
        digest = workload_configuration_digest(config, "fnv1a64")
        self.assertEqual(digest, "fnv1a64:b1a0f7bfb8e012ce")
        with patch.object(optimization, "SOFT_WORKLOAD_FIT_LIMIT", 0), patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 10):
            validate_workload_confirmation({**config, "workload_confirmation": {
                "accepted": True, "estimated_fit_units": 1, "configuration_digest": digest,
            }}, 1)

    def test_benchmark_api_workload_boundaries_use_confirmation_then_hard_rejection(self):
        client = self.client
        dataset_id = self._upload()

        def submit(units, accepted=False):
            config = {
                "task": "classification", "roles": {"x": "num", "target": "target_clf"},
                "algorithms": ["decision_tree_clf"], "evaluation_method": "holdout",
                "test_size": 0.25, "random_state": 5,
            }
            if accepted:
                config["workload_confirmation"] = {
                    "accepted": True,
                    "estimated_fit_units": units,
                    "configuration_digest": workload_configuration_digest(config),
                }
            with patch.object(optimization, "SOFT_WORKLOAD_FIT_LIMIT", 5000), \
                 patch.object(optimization, "HARD_WORKLOAD_FIT_LIMIT", 15000), \
                 patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 15000), \
                 patch.object(benchmark_module, "estimated_total_model_fits", return_value=units):
                return client.post("/api/benchmark", data={
                    "dataset_id": dataset_id, "config": json.dumps(config),
                })

        for units in (4999, 5000):
            with self.subTest(units=units, accepted=False):
                response = submit(units)
                self.assertEqual(response.status_code, 200, response.get_json())
        for units in (5001, 6950, 6965, 15000):
            with self.subTest(units=units, accepted=False):
                response = submit(units)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json()["code"], "workload_confirmation_required")
            with self.subTest(units=units, accepted=True):
                response = submit(units, accepted=True)
                self.assertEqual(response.status_code, 200, response.get_json())
        response = submit(15001, accepted=True)
        self.assertEqual(response.status_code, 400)
        self.assertIn("above the hard limit", response.get_json()["error"])

    def test_all_classification_algorithms_at_6950_units_pass_after_confirmation(self):
        client = self.client
        rows = ["x,target"] + [f"{index},{'a' if index % 2 else 'b'}" for index in range(80)]
        dataset_id = self._upload(("\n".join(rows) + "\n").encode("utf-8"))
        discovered = client.get("/api/algorithms").get_json()["algorithms"]
        algorithms = [item["id"] for item in discovered
                      if item.get("paradigm") == "supervised" and item.get("task") == "classification"
                      and item.get("implementation_status") != "unimplemented"
                      and item.get("availability") != "unavailable" and item.get("status") != "invalid"]
        config = {
            "task": "classification", "roles": {"x": "num", "target": "target_clf"},
            "algorithms": algorithms, "evaluation_method": "holdout", "test_size": 0.25, "random_state": 5,
        }
        with patch.object(optimization, "SOFT_WORKLOAD_FIT_LIMIT", 5000), \
             patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 15000), \
             patch.object(benchmark_module, "estimated_total_model_fits", return_value=6950), \
             patch.object(benchmark_module, "get_classifier", return_value=(DecisionTreeClassifier(random_state=5), False)) as factory:
            denied = client.post("/api/benchmark", data={"dataset_id": dataset_id, "config": json.dumps(config)})
            self.assertEqual(denied.status_code, 400)
            self.assertEqual(denied.get_json()["code"], "workload_confirmation_required")
            factory.assert_not_called()

            config["workload_confirmation"] = {
                "accepted": True, "estimated_fit_units": 6950,
                "configuration_digest": workload_configuration_digest(config),
            }
            accepted = client.post("/api/benchmark", data={"dataset_id": dataset_id, "config": json.dumps(config)})
            self.assertEqual(accepted.status_code, 200, accepted.get_json())
            result = accepted.get_json()
            self.assertEqual(len(result["models"]), len(algorithms))
            successful_ids = {model["algorithm"] for model in result["models"]}
            self.assertEqual(successful_ids, set(algorithms))
            self.assertEqual(result["execution_status"], "success")

    def test_successive_halving_estimate_matches_candidate_schedule_and_counts_refit(self):
        self.assertEqual(successive_halving_candidate_fits(2), 2)
        self.assertEqual(successive_halving_candidate_fits(3), 4)
        self.assertEqual(successive_halving_candidate_fits(10), 16)
        self.assertEqual(successive_halving_candidate_fits(100), 152)
        config = {
            "method": "grid_search", "cv": 2,
            "parameter_spaces": {"tree": {"max_depth": [2]}},
        }
        with patch.object(optimization, "MAX_SEARCH_FITS_PER_MODEL", 2):
            with self.assertRaisesRegex(ValueError, "per-model limit"):
                validate_optimization(config, ["tree"], 1, 10)

    def test_fit_budget_counts_stacking_and_ensemble_base_estimators(self):
        stacking = {
            "id": "stacking_clf",
            "default_parameters": {"cv": 5, "n_estimators": 100},
        }
        self.assertEqual(model_fit_units(stacking), 613)
        self.assertEqual(model_fit_units({
            "id": "voting_clf", "default_parameters": {"n_estimators": 100},
        }), 102)
        self.assertEqual(estimated_total_model_fits(["stacking_clf"], 2, fit_costs={"stacking_clf": 613}), 1226)

    def test_benchmark_fit_budget_includes_repeated_outer_folds(self):
        frame = pd.DataFrame({
            "x": list(range(16)),
            "target": ["a", "b"] * 8,
        })
        config = {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["decision_tree_clf"],
            "evaluation_method": "repeated_kfold",
            "n_splits": 2,
            "repeats": 3,
            "random_state": 7,
        }
        with patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 5):
            with self.assertRaisesRegex(ValueError, "above the hard limit"):
                run_benchmark(frame, config)

    def test_repeated_random_split_budget_uses_actual_repeat_count(self):
        frame = pd.DataFrame({
            "x": list(range(20)),
            "target": ["a", "b"] * 10,
        })
        config = {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["decision_tree_clf"],
            "evaluation_method": "repeated_random_split",
            "repeats": 2,
            "random_state": 9,
        }
        with patch.object(optimization, "MAX_TOTAL_MODEL_FITS", 2):
            result = run_benchmark(frame, config)
        self.assertEqual(result["models"][0]["status"], "success")

    def test_reinforcement_budget_aggregates_all_selected_agents(self):
        config = {
            "learning_paradigm": "reinforcement",
            "algorithms": ["q_learning", "sarsa"],
            "episodes": 500,
            "evaluation_episodes": 100,
            "max_steps_per_episode": 100,
            "environment": {"type": "GridWorld", "rows": 4, "columns": 4},
        }
        with patch.object(reinforcement, "MAX_TOTAL_RL_STEPS", 1000):
            with self.assertRaisesRegex(ValueError, "per-request limit"):
                reinforcement.run_reinforcement(config)

    def test_benchmark_handler_retains_an_in_flight_duplicate_guard(self):
        source = (Path(__file__).resolve().parents[1] / "static/js/app.js").read_text(encoding="utf-8")
        start = source.index("async function runBenchmark()")
        end = source.index('\n$("csvFile")', start)
        body = source[start:end]
        self.assertLess(body.index("if (state.runPending) return;"), body.index("state.runPending = true;"))
        self.assertIn('$("runBenchmark").disabled = true;', body)
        self.assertIn('state.runPending = false;', body)

    def test_process_benchmark_limit_rejects_concurrent_work_without_queueing(self):
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def controlled_run(frame, config, **kwargs):
            calls.append(1)
            entered.set()
            self.assertTrue(release.wait(5))
            return {"status": "success", "models": []}

        dataset_id = self._upload()
        with patch("app.run_benchmark", side_effect=controlled_run):
            with ThreadPoolExecutor(max_workers=2) as executor:
                first = executor.submit(self._benchmark, dataset_id)
                self.assertTrue(entered.wait(5))
                second = executor.submit(self._benchmark, dataset_id)
                second_response = second.result(timeout=5)
                release.set()
                first_response = first.result(timeout=5)
        self.assertEqual(first_response.status_code, 200)
        self.assertEqual(second_response.status_code, 429)
        self.assertEqual(len(calls), 1)

    def test_estimator_worker_counts_are_capped_and_reported(self):
        from sklearn.ensemble import RandomForestClassifier, VotingClassifier
        from sklearn.linear_model import LogisticRegression

        forest = RandomForestClassifier(n_estimators=2, n_jobs=-1)
        metadata = resource_limits.bound_estimator_jobs(forest)
        self.assertEqual(forest.n_jobs, resource_limits.MAX_ESTIMATOR_JOBS)
        self.assertEqual(metadata["requested"][0]["value"], -1)
        self.assertEqual(metadata["effective"][0]["value"], resource_limits.MAX_ESTIMATOR_JOBS)

        voting = VotingClassifier(
            estimators=[("forest", RandomForestClassifier(n_estimators=2, n_jobs=8)),
                        ("linear", LogisticRegression())],
            n_jobs=8,
        )
        resource_limits.bound_estimator_jobs(voting)
        self.assertEqual(voting.n_jobs, resource_limits.MAX_ESTIMATOR_JOBS)
        self.assertEqual(voting.estimators[0][1].n_jobs, resource_limits.MAX_ESTIMATOR_JOBS)

    def test_gzip_compression_preserves_discovery_response_contract(self):
        plain = app.test_client().get("/api/algorithms", headers={"Accept-Encoding": "identity"})
        compressed = app.test_client().get("/api/algorithms", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(plain.status_code, 200)
        self.assertEqual(compressed.headers.get("Content-Encoding"), "gzip")
        self.assertIn("Accept-Encoding", compressed.headers.get("Vary", ""))
        self.assertLess(len(compressed.data), len(plain.data))
        self.assertEqual(gzip.decompress(compressed.data), plain.data)
        self.assertEqual(json.loads(gzip.decompress(compressed.data)), plain.get_json())

    def test_report_storage_uses_result_metadata_without_duplicate_request_field(self):
        report_result = {"models": [], "report_metadata": {"dataset_name": "sample.csv", "configuration": {"random_state": 8}}}
        saved = []
        with patch.object(benchmark_report_store, "save", side_effect=lambda value, **kwargs: saved.append(value) or "report-id"):
            result_id = store_benchmark_report({"result": report_result})
            store_benchmark_report({"result": report_result, "metadata": {"dataset_name": "legacy-client.csv"}})
        self.assertEqual(result_id, "report-id")
        self.assertEqual(saved[0]["metadata"], report_result["report_metadata"])
        self.assertEqual(saved[1]["metadata"], {"dataset_name": "legacy-client.csv"})

    def test_all_data_learning_paradigms_apply_estimator_worker_limits(self):
        from core.unsupervised import run_unsupervised
        from core.semi_supervised import run_semi_supervised
        from core.self_supervised import run_self_supervised

        frame = pd.DataFrame({"x": np.arange(24, dtype=float), "y": np.tile([0, 1], 12),
                              "target": np.tile(["a", "b"], 12)})
        with patch.object(unsupervised, "bound_estimator_jobs", wraps=resource_limits.bound_estimator_jobs) as clamp:
            run_unsupervised(frame, {"task_type": "clustering", "algorithms": ["kmeans"],
                                     "algorithm_params": {"kmeans": {"n_clusters": 2}},
                                     "roles": {"x": "num", "y": "num"}})
            self.assertTrue(clamp.called)
        with patch.object(semi_supervised, "bound_estimator_jobs", wraps=resource_limits.bound_estimator_jobs) as clamp:
            run_semi_supervised(frame, {"algorithms": ["label_spreading"],
                                        "roles": {"x": "num", "y": "num", "target": "target_clf"},
                                        "random_state": 4})
            self.assertTrue(clamp.called)
        with patch.object(self_supervised, "bound_estimator_jobs", wraps=resource_limits.bound_estimator_jobs) as clamp:
            run_self_supervised(frame, {"algorithms": ["linear_autoencoder"],
                                        "feature_columns": ["x", "y"], "random_state": 4,
                                        "algorithm_params": {"linear_autoencoder": {"epochs": 2, "embedding_dim": 1}}})
            self.assertTrue(clamp.called)

    def test_every_execution_route_uses_shared_nonblocking_slot(self):
        for endpoint in ("benchmark", "unsupervised_benchmark", "semi_supervised_benchmark",
                         "self_supervised_benchmark", "reinforcement_benchmark"):
            self.assertTrue(callable(getattr(app.view_functions[endpoint], "__wrapped__", None)), endpoint)

    def test_shared_algorithm_request_and_browser_export_remove_api_calls(self):
        source = (Path(__file__).resolve().parents[1] / "static/js/api/benchmark-api.js").read_text(encoding="utf-8")
        self.assertIn("let algorithmsPromise = null;", source)
        self.assertIn('algorithmsPromise = request("/api/algorithms")', source)
        export_body = source.split("export async function exportParadigmFile", 1)[1].split("export function importReinforcementEnvironment", 1)[0]
        self.assertNotIn("fetch(", export_body)
        self.assertIn("JSON.stringify(exported", export_body)

        report_source = (Path(__file__).resolve().parents[1] / "static/js/benchmark-report-page.js").read_text(encoding="utf-8")
        inventory_start = report_source.index("async function loadVisualizationData() {")
        inventory_end = report_source.index("\nfunction render()", inventory_start)
        self.assertNotIn("fetchTree(", report_source[inventory_start:inventory_end])
        self.assertIn("new IntersectionObserver", report_source)
        main_source = (Path(__file__).resolve().parents[1] / "static/js/app.js").read_text(encoding="utf-8")
        report_body = main_source.split("async function generateBenchmarkReport()", 1)[1].split('\n$("generateReport")', 1)[0]
        self.assertIn("result: state.result", report_body)
        self.assertNotIn("metadata: state.result.report_metadata", report_body)


if __name__ == "__main__":
    unittest.main()
