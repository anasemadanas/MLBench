import unittest
from unittest.mock import patch

import numpy as np

from core.discovery import discover, load_algorithm
from core.parameter_validation import validate_algorithm_parameters
from core.reinforcement import _run_episodes, run_reinforcement
from environments.examples.gridworld import GridWorld


class Phase22ReinforcementTests(unittest.TestCase):
    def test_registry_adds_five_custom_agents_without_diagnostics(self):
        result = discover(refresh=True)
        self.assertEqual(len(result["algorithms"]), 139)
        self.assertEqual(len(result["diagnostics"]), 0)
        expected = {"expected_sarsa", "double_q_learning", "monte_carlo_control", "n_step_sarsa", "dyna_q"}
        self.assertTrue(expected.issubset({item["id"] for item in result["algorithms"]}))
        for algorithm_id in expected:
            item = next(record for record in result["algorithms"] if record["id"] == algorithm_id)
            self.assertEqual(item["availability"], "available")
            self.assertEqual(item["implementation_metadata"]["implementation"], "custom")

    def test_q_learning_terminal_suppresses_bootstrap_and_truncation_bootstraps(self):
        _, module = load_algorithm("q_learning")
        agent = module.create_agent(4, 4, {"learning_rate": 0.5, "discount_factor": 0.9, "epsilon": 0, "random_seed": 1})
        agent.q_table[1] = [4, 2, 1, 0]
        agent.update(0, 1, 1.0, 1, False)
        self.assertAlmostEqual(agent.q_table[0, 1], 2.3)
        agent.q_table[0, 2] = 0
        agent.update(0, 2, 1.0, 1, True)
        self.assertAlmostEqual(agent.q_table[0, 2], 0.5)

    def test_expected_sarsa_uses_behavior_policy_expectation(self):
        _, module = load_algorithm("expected_sarsa")
        agent = module.create_agent(2, 2, {"learning_rate": 0.5, "discount_factor": 0.9,
                                           "epsilon": 0.2, "random_seed": 4})
        agent.q_table[1] = [2.0, 0.0]
        agent.update(0, 0, 1.0, 1, False)
        self.assertAlmostEqual(agent.q_table[0, 0], 1.31)
        agent.update(0, 1, 1.0, 1, True)
        self.assertAlmostEqual(agent.q_table[0, 1], 0.5)

    def test_double_q_selects_with_one_table_and_evaluates_with_the_other(self):
        _, module = load_algorithm("double_q_learning")
        agent = module.create_agent(2, 2, {"learning_rate": 0.5, "discount_factor": 0.9,
                                           "epsilon": 0, "random_seed": 0})
        agent.q_a[1] = [5.0, 1.0]
        agent.q_b[1] = [2.0, 4.0]
        agent.update(0, 0, 1.0, 1, False)
        self.assertAlmostEqual(agent.q_a[0, 0], 1.4)
        np.testing.assert_array_equal(agent.q_b[0], [0.0, 0.0])

    def test_monte_carlo_first_visit_and_every_visit_targets(self):
        results = {}
        for mode in ("first_visit", "every_visit"):
            _, module = load_algorithm("monte_carlo_control")
            agent = module.create_agent(1, 1, {"learning_rate": 1.0, "discount_factor": 1.0,
                                               "epsilon": 0.0, "visit_mode": mode, "random_seed": 2})
            agent.start_episode()
            agent.update(0, 0, 1.0, 0, False)
            agent.update(0, 0, 1.0, 0, True)
            agent.end_episode(terminated=True)
            results[mode] = agent.q_table[0, 0]
        self.assertEqual(results, {"first_visit": 2.0, "every_visit": 1.0})

    def test_n_step_sarsa_uses_n_rewards_and_on_policy_bootstrap(self):
        _, module = load_algorithm("n_step_sarsa")
        agent = module.create_agent(3, 2, {"learning_rate": 1.0, "discount_factor": 0.5,
                                           "epsilon": 0, "n_step": 2, "random_seed": 5})
        agent.q_table[2, 1] = 6.0
        agent.update(0, 0, 1.0, 1, 0, False)
        agent.update(1, 0, 2.0, 2, 1, False)
        self.assertAlmostEqual(agent.q_table[0, 0], 3.5)

    def test_dyna_q_planning_updates_are_bounded_and_use_observed_model(self):
        _, module = load_algorithm("dyna_q")
        agent = module.create_agent(4, 4, {"learning_rate": 0.5, "discount_factor": 0.9,
                                           "epsilon": 0, "planning_steps": 2, "random_seed": 3})
        agent.update(0, 1, 1.0, 2, True)
        self.assertEqual(agent.model, {(0, 1): (1.0, 2, True)})
        self.assertEqual(agent.planning_update_count, 2)
        self.assertAlmostEqual(agent.q_table[0, 1], 0.875)

    def test_exploration_schedules_and_conditional_parameters(self):
        metadata, module = load_algorithm("q_learning")
        parameters = validate_algorithm_parameters(metadata, {
            "exploration_strategy": "epsilon_greedy", "epsilon": 0.8,
            "epsilon_min": 0.2, "epsilon_decay": 0.5, "tie_breaking": "random",
        })
        agent = module.create_agent(2, 2, parameters)
        agent.start_episode()
        agent.start_episode()
        self.assertAlmostEqual(agent.policy.current_epsilon, 0.4)
        with self.assertRaisesRegex(ValueError, "only valid"):
            validate_algorithm_parameters(metadata, {"temperature": 2.0})
        softmax = validate_algorithm_parameters(metadata, {
            "exploration_strategy": "softmax", "temperature": 0.5,
        })
        softmax_agent = module.create_agent(2, 2, softmax)
        softmax_agent.q_table[0] = [1000.0, 0.0]
        self.assertEqual(softmax_agent.select_action(0), 0)

    def test_gridworld_discrete_contract_and_time_limit_truncation(self):
        env = GridWorld(2, 2)
        observation, info = env.reset(seed=22)
        self.assertEqual((observation, info), (0, {}))
        self.assertEqual(env.n_states, 4)
        self.assertEqual(env.action_space, 4)
        self.assertEqual(env.environment_id, "GridWorld:2x2")
        with self.assertRaisesRegex(ValueError, "integer"):
            env.step(True)
        _, module = load_algorithm("q_learning")
        agent = module.create_agent(4, 4, {"learning_rate": 0.1, "discount_factor": 0.95,
                                           "epsilon": 0, "random_seed": 0})
        agent.q_table[1] = [0.0, 0.0, 0.0, 2.0]
        agent.q_table[0, 3] = 1.0
        output = _run_episodes(env, agent, 1, 1, 3, train=True, requires_next_action=False)
        self.assertEqual(output["terminated_episodes"], 0)
        self.assertEqual(output["truncated_episodes"], 1)
        self.assertEqual(output["total_environment_steps"], 1)
        self.assertAlmostEqual(agent.q_table[0, 3], 1.089)

    def test_api_runs_each_agent_and_accounts_for_planning_and_evaluation(self):
        algorithms = ["q_learning", "sarsa", "expected_sarsa", "double_q_learning",
                      "monte_carlo_control", "n_step_sarsa", "dyna_q"]
        result = run_reinforcement({
            "learning_paradigm": "reinforcement", "algorithms": algorithms,
            "episodes": 3, "evaluation_episodes": 2, "max_steps_per_episode": 4,
            "random_state": 7, "environment": {"type": "GridWorld", "rows": 3, "columns": 3},
        })
        self.assertEqual([model["status"] for model in result["models"]], ["success"] * len(algorithms))
        self.assertEqual(result["estimated_agent_steps"], 140)
        self.assertEqual(result["estimated_planning_updates"], 60)
        self.assertEqual(result["estimated_work_units"], 200)
        self.assertEqual(sum(model["details"]["training"]["total_environment_steps"] for model in result["models"]), 84)
        self.assertEqual(result["models"][-1]["details"]["planning_updates"], 60)
        self.assertFalse(any(model["metrics"]["evaluation_updates_policy"] for model in result["models"]))

    def test_http_api_executes_dyna_and_returns_resource_accounting(self):
        from app import app

        with app.test_client() as client:
            response = client.post("/api/reinforcement", json={
                "learning_paradigm": "reinforcement",
                "algorithms": ["dyna_q"],
                "episodes": 2,
                "evaluation_episodes": 1,
                "max_steps_per_episode": 3,
                "algorithm_params": {"dyna_q": {"planning_steps": 2}},
                "environment": {"type": "GridWorld", "rows": 2, "columns": 2},
            })

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(len(payload["models"]), 1)
        self.assertEqual(payload["models"][0]["status"], "success")
        self.assertEqual(payload["estimated_planning_updates"], 12)
        self.assertEqual(payload["estimated_work_units"], 21)
        self.assertIn("truncated_episodes", payload["models"][0]["details"]["training"])

    def test_excessive_dyna_planning_is_rejected_before_agent_import(self):
        config = {
            "algorithms": ["dyna_q"], "episodes": 1000, "evaluation_episodes": 1,
            "max_steps_per_episode": 1000,
            "algorithm_params": {"dyna_q": {"planning_steps": 20}},
            "environment": {"type": "GridWorld", "rows": 3, "columns": 3},
        }
        with patch("core.reinforcement.load_algorithm") as loader:
            with self.assertRaisesRegex(ValueError, "work units"):
                run_reinforcement(config)
        loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
