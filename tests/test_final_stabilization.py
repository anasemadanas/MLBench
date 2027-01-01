import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from app import validate_paradigm_file
from benchmark import run_benchmark
from core.discovery import ALGORITHM_ROOT, PARADIGMS, discover, validate_module
from core.reinforcement import _run_episodes, run_reinforcement
from core.parameter_validation import validate_algorithm_parameters
from core.self_supervised import run_self_supervised
from core.semi_supervised import run_semi_supervised
from core.unsupervised import run_unsupervised


def selected_source_rows(result):
    return sorted({
        row - 1
        for fold in result["fold_distribution"]
        for key in ("train_row_indices", "test_row_indices")
        for row in fold.get(key, [])
    })


class FinalStabilizationTests(unittest.TestCase):
    def test_reinforcement_evaluation_stops_on_truncation_and_does_not_count_it_as_success(self):
        class TruncatingEnvironment:
            def __init__(self):
                self.reset_seeds = []
                self.step_count = 0

            def reset(self, seed=None):
                self.reset_seeds.append(seed)
                self.step_count = 0
                return 0, {}

            def step(self, action):
                self.step_count += 1
                truncated = self.step_count == 2
                return self.step_count, 0.5, False, truncated, {}

        class EvaluationAgent:
            def __init__(self):
                self.updates = 0

            def select_action(self, state):
                return 0

            def select_evaluation_action(self, state):
                return 0

            def update(self, *args):
                self.updates += 1

        environment = TruncatingEnvironment()
        agent = EvaluationAgent()
        result = _run_episodes(
            environment, agent, episode_count=3, max_steps=10, seed=9,
            train=False, requires_next_action=False,
        )

        self.assertEqual(environment.reset_seeds, [9, 10, 11])
        self.assertEqual(result["episode_lengths"], [2, 2, 2])
        self.assertEqual(result["episode_rewards"], [1.0, 1.0, 1.0])
        self.assertEqual(result["successes"], [0.0, 0.0, 0.0])
        self.assertEqual(agent.updates, 0)

    def test_classification_row_limit_is_reproducibly_stratified_before_splitting(self):
        frame = pd.DataFrame({
            "x": np.arange(120),
            "target": ["major"] * 90 + ["minor"] * 30,
        })
        config = {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["decision_tree_clf"],
            "evaluation_method": "stratified_kfold",
            "n_splits": 4,
            "max_rows": "40",
            "random_state": 31,
            "debug_details": True,
        }

        first = run_benchmark(frame, config)
        same_seed = run_benchmark(frame, config)
        changed_seed = run_benchmark(frame, {**config, "random_state": 32})
        selected = selected_source_rows(first)

        self.assertEqual(len(selected), 40)
        self.assertEqual(pd.Series(frame.iloc[selected]["target"]).value_counts().to_dict(),
                         {"major": 30, "minor": 10})
        self.assertEqual(selected, selected_source_rows(same_seed))
        self.assertNotEqual(selected, selected_source_rows(changed_seed))
        self.assertTrue(set(selected).issubset(set(range(len(frame)))))
        self.assertEqual(first["sampling"]["strategy"], "stratified")

    def test_regression_row_limit_uses_seeded_random_sampling(self):
        frame = pd.DataFrame({
            "x": np.arange(100, dtype=float),
            "target": np.arange(100, dtype=float) * 2,
        })
        config = {
            "task": "regression",
            "roles": {"x": "num", "target": "target_reg"},
            "algorithms": ["linear_regression"],
            "evaluation_method": "kfold",
            "n_splits": 5,
            "max_rows": "30",
            "random_state": 9,
            "debug_details": True,
        }

        first = run_benchmark(frame, config)
        same_seed = run_benchmark(frame, config)
        changed_seed = run_benchmark(frame, {**config, "random_state": 10})
        selected = selected_source_rows(first)

        self.assertEqual(len(selected), 30)
        self.assertEqual(selected, selected_source_rows(same_seed))
        self.assertNotEqual(selected, selected_source_rows(changed_seed))
        self.assertNotEqual(selected, list(range(30)))
        self.assertEqual(first["sampling"]["strategy"], "random")

    def test_rare_classes_cannot_be_sampled_below_the_evaluation_minimum(self):
        frame = pd.DataFrame({
            "x": np.arange(110),
            "target": ["major"] * 100 + ["minor"] * 8 + ["rare"] * 2,
        })
        with self.assertRaisesRegex(ValueError, "at least 5 rows in every class"):
            run_benchmark(frame, {
                "task": "classification",
                "roles": {"x": "num", "target": "target_clf"},
                "algorithms": ["decision_tree_clf"],
                "evaluation_method": "stratified_kfold",
                "n_splits": 5,
                "max_rows": "20",
                "random_state": 3,
            })

    def test_reinforcement_training_and_evaluation_are_separate_and_evaluation_does_not_update(self):
        updates = []

        class Agent:
            q_table = np.zeros((4, 4))

            def select_action(self, state):
                return 0

            def select_evaluation_action(self, state):
                return 0

            def update(self, *args):
                updates.append(args)

        metadata = {
            "id": "test_agent",
            "name": "Test Agent",
            "learning_paradigm": "reinforcement",
            "task_type": "value_based",
            "requires_next_action": False,
            "default_parameters": {
                "learning_rate": 0.1,
                "discount_factor": 0.95,
                "epsilon": 0.1,
            },
            "parameter_schema": {
                "learning_rate": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
                "discount_factor": {"type": "number", "minimum": 0, "maximum": 1},
                "epsilon": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "origin": "built-in",
        }
        module = SimpleNamespace(create_agent=lambda *args: Agent())
        with patch("core.reinforcement.load_algorithm", return_value=(metadata, module)):
            result = run_reinforcement({
                "algorithms": ["test_agent"],
                "episodes": 8,
                "evaluation_episodes": 5,
                "max_steps_per_episode": 4,
                "environment": {"type": "GridWorld", "rows": 2, "columns": 2},
                "random_state": 4,
            })

        model = result["models"][0]
        self.assertEqual(model["status"], "success", model.get("error"))
        training = model["metrics"]["training"]
        evaluation = model["metrics"]["evaluation"]
        self.assertEqual(training["episode_count"], 8)
        self.assertEqual(evaluation["episode_count"], 5)
        self.assertEqual(len(model["details"]["training"]["episode_rewards"]), 8)
        self.assertEqual(len(model["details"]["evaluation"]["episode_rewards"]), 5)
        self.assertEqual(len(updates), sum(model["details"]["training"]["episode_lengths"]))
        self.assertEqual(model["configuration"]["evaluation_episodes"], 5)
        self.assertFalse(model["metrics"]["evaluation_updates_policy"])

    def test_parameter_validation_covers_the_non_supervised_adapters(self):
        frame = pd.DataFrame({
            "x": np.arange(24, dtype=float),
            "z": np.arange(24, dtype=float) ** 2,
            "target": ["left", "right"] * 12,
        })
        cases = (
            (
                run_unsupervised,
                frame,
                {
                    "algorithms": ["kmeans"],
                    "task_type": "clustering",
                    "algorithm_params": {"kmeans": {"n_clusters": 0}},
                },
                "n_clusters",
            ),
            (
                run_semi_supervised,
                frame,
                {
                    "algorithms": ["self_training"],
                    "roles": {"x": "num", "z": "num", "target": "target_clf"},
                    "algorithm_params": {"self_training": {"threshold": 2}},
                },
                "threshold",
            ),
            (
                run_self_supervised,
                frame,
                {
                    "algorithms": ["linear_autoencoder"],
                    "feature_columns": ["x", "z"],
                    "algorithm_params": {"linear_autoencoder": {"embedding_dim": 0}},
                },
                "embedding_dim",
            ),
            (
                run_reinforcement,
                None,
                {
                    "algorithms": ["q_learning"],
                    "episodes": 1,
                    "evaluation_episodes": 1,
                    "algorithm_params": {"q_learning": {"learning_rate": 0}},
                },
                "learning_rate",
            ),
        )
        for runner, data, config, invalid_parameter in cases:
            with self.subTest(adapter=runner.__name__):
                result = runner(data, config) if data is not None else runner(config)
                model = result["models"][0]
                self.assertEqual(model["status"], "error")
                self.assertIn(invalid_parameter, model["error"])
                self.assertIn(model["algorithm"], model["error"])

    def test_discovery_rejects_task_types_without_execution_adapters(self):
        self.assertEqual(PARADIGMS["semi_supervised"], {"classification"})
        self.assertEqual(PARADIGMS["reinforcement"], {"value_based"})
        for paradigm, task in (
            ("semi_supervised", "regression"),
            ("reinforcement", "policy_based"),
            ("reinforcement", "actor_critic"),
        ):
            source = (
                "ALGORITHM = {'id': 'unsupported_task', 'name': 'Unsupported', "
                "'description': 'Unsupported task test', "
                f"'learning_paradigm': '{paradigm}', 'task_type': '{task}', "
                "'default_parameters': {}}"
            )
            with self.subTest(paradigm=paradigm, task=task):
                with self.assertRaisesRegex(ValueError, "Unsupported task type"):
                    validate_module(source, paradigm, task)

    def test_import_validation_rejects_tasks_without_execution_adapters(self):
        with self.assertRaisesRegex(ValueError, "classification only"):
            validate_paradigm_file("semi_supervised", "config", {
                "learning_paradigm": "semi_supervised",
                "task_type": "regression",
                "algorithms": ["self_training"],
            })
        with self.assertRaisesRegex(ValueError, "value_based agents only"):
            validate_paradigm_file("reinforcement", "config", {
                "learning_paradigm": "reinforcement",
                "task_type": "policy_based",
                "algorithms": ["q_learning"],
            })

    def test_decision_tree_criterion_is_a_parameter_and_legacy_id_still_runs(self):
        catalog = discover(refresh=True)
        tree_family = next(
            family for family in catalog["families"]
            if family["paradigm"] == "supervised"
            and family["category"] == "classification"
            and family["family_id"] == "decision_tree"
        )
        self.assertEqual(
            {variant["id"] for variant in tree_family["variants"]},
            {"decision_tree_clf", "categorical_id3"},
        )
        legacy = next(
            item for item in catalog["algorithms"]
            if item["id"] == "decision_tree_id3"
        )
        self.assertEqual(legacy["compatibility_alias_of"], "decision_tree_clf")

        frame = pd.DataFrame({"x": np.arange(40), "target": ["a", "b"] * 20})
        config = {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "evaluation_method": "stratified_kfold",
            "n_splits": 4,
        }
        entropy = run_benchmark(frame, {
            **config,
            "algorithms": ["decision_tree_clf"],
            "algorithm_params": {"decision_tree_clf": {"criterion": "entropy"}},
        })["models"][0]
        legacy_result = run_benchmark(frame, {
            **config,
            "algorithms": ["decision_tree_id3"],
        })["models"][0]
        self.assertEqual(entropy["status"], "success", entropy.get("error"))
        self.assertEqual(entropy["algorithm_configuration"]["parameters"]["criterion"], "entropy")
        self.assertEqual(legacy_result["status"], "success", legacy_result.get("error"))
        self.assertEqual(legacy_result["algorithm"], "decision_tree_id3")

    def test_parameter_schema_rejects_invalid_type_range_and_unknown_names_before_factory(self):
        frame = pd.DataFrame({"x": np.arange(40), "target": ["a", "b"] * 20})
        config = {
            "task": "classification",
            "roles": {"x": "num", "target": "target_clf"},
            "algorithms": ["knn"],
            "evaluation_method": "stratified_kfold",
            "n_splits": 4,
        }
        invalid_cases = (
            ({"n_neighbors": "5"}, "n_neighbors.*integer"),
            ({"n_neighbors": 0}, "n_neighbors.*at least 1"),
            ({"unsupported": 1}, "unsupported.*not supported"),
        )
        for parameters, message in invalid_cases:
            with self.subTest(parameters=parameters):
                with patch("benchmark.get_classifier") as factory:
                    model = run_benchmark(frame, {
                        **config,
                        "algorithm_params": {"knn": parameters},
                    })["models"][0]
                    factory.assert_not_called()
                self.assertEqual(model["status"], "error")
                self.assertRegex(model["error"], message)
                self.assertIn("knn", model["error"])

    def test_parameter_schema_rejects_missing_and_blank_required_values(self):
        metadata = {
            "id": "test_required",
            "name": "Required Test",
            "default_parameters": {},
            "parameter_schema": {
                "mode": {"type": "string", "required": True},
            },
        }
        with self.assertRaisesRegex(ValueError, "required parameter.*mode"):
            validate_algorithm_parameters(metadata, {})
        with self.assertRaisesRegex(ValueError, "required parameter.*mode"):
            validate_algorithm_parameters(metadata, {"mode": "  "})

    def test_catalog_cache_is_reused_and_explicit_refresh_replaces_it(self):
        source = ALGORITHM_ROOT / "supervised" / "classification" / f"cache_test_{uuid4().hex}.py"
        template = """ALGORITHM = {
    "id": "%s",
    "name": "Cache Test",
    "description": "%s",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
}

def create_estimator(parameters=None):
    from sklearn.dummy import DummyClassifier
    return DummyClassifier(strategy="most_frequent")
"""
        algorithm_id = source.stem
        try:
            source.write_text(template % (algorithm_id, "before refresh"), encoding="utf-8")
            first = discover(refresh=True)
            source.write_text(template % (algorithm_id, "after refresh"), encoding="utf-8")
            cached = discover()
            refreshed = discover(refresh=True)
            self.assertEqual(
                next(item for item in cached["algorithms"] if item["id"] == algorithm_id)["description"],
                "before refresh",
            )
            self.assertEqual(
                next(item for item in refreshed["algorithms"] if item["id"] == algorithm_id)["description"],
                "after refresh",
            )
            self.assertIn(algorithm_id, {item["id"] for item in first["algorithms"]})
        finally:
            source.unlink(missing_ok=True)
            discover(refresh=True)


if __name__ == "__main__":
    unittest.main()
