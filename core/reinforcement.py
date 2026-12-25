import time

import numpy as np

from environments.examples.gridworld import GridWorld
from core.common.random_state import read_random_state
from core.result_schema import common_result, failed_result, run_result
from core.discovery import load_algorithm
from core.parameter_validation import validate_algorithm_parameters


def run_reinforcement(config):
    environment = config.get("environment", {})
    if not isinstance(environment, dict) or environment.get("type", "GridWorld") != "GridWorld":
        raise ValueError("Only the supported GridWorld environment is available.")
    algorithms = config.get("algorithms") or ["q_learning"]
    episodes = config.get("episodes", 500)
    evaluation_episodes = config.get("evaluation_episodes", 100)
    max_steps = config.get("max_steps_per_episode", 100)
    for name, value in (
        ("Episodes", episodes),
        ("Evaluation episodes", evaluation_episodes),
        ("Maximum steps per episode", max_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be a positive integer.")
    if episodes < 1 or episodes > 100000:
        raise ValueError("Episodes must be between 1 and 100000.")
    if evaluation_episodes < 1 or evaluation_episodes > 100000:
        raise ValueError("Evaluation episodes must be between 1 and 100000.")
    if max_steps < 1 or max_steps > 10000:
        raise ValueError("Maximum steps per episode must be between 1 and 10000.")
    seed = read_random_state(config)
    shared_parameters = {
        "learning_rate": config.get("learning_rate", 0.1),
        "discount_factor": config.get("discount_factor", 0.95),
        "epsilon": config.get("epsilon", 0.1),
    }
    rows = environment.get("rows", config.get("rows", 4))
    columns = environment.get("columns", config.get("columns", 4))
    for name, value in (("GridWorld rows", rows), ("GridWorld columns", columns)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    if not 2 <= rows <= 20 or not 2 <= columns <= 20:
        raise ValueError("GridWorld rows and columns must be between 2 and 20.")

    algorithm_parameters = config.get("algorithm_params", {})
    if not isinstance(algorithm_parameters, dict) or any(
        not isinstance(parameters, dict)
        for parameters in algorithm_parameters.values()
    ):
        raise ValueError("algorithm_params must map algorithm IDs to parameter objects.")

    models = []
    for algorithm_id in algorithms:
        started = time.perf_counter()
        try:
            metadata, module = load_algorithm(algorithm_id)
            if metadata["learning_paradigm"] != "reinforcement":
                raise ValueError("Selected module is not a reinforcement algorithm.")
            if metadata["task_type"] != "value_based":
                raise ValueError(
                    "The GridWorld execution adapter currently supports value-based agents only."
                )
            provided_parameters = {
                **shared_parameters,
                **algorithm_parameters.get(algorithm_id, {}),
            }
            parameters = validate_algorithm_parameters(metadata, provided_parameters)
            env = GridWorld(rows=rows, columns=columns, seed=seed)
            n_states = rows * columns
            n_actions = env.action_space
            if not callable(getattr(module, "create_agent", None)):
                raise ValueError("Reinforcement algorithm must define create_agent(n_states, n_actions, parameters).")
            agent_parameters = dict(parameters)
            agent_parameters.setdefault("random_seed", seed)
            agent = module.create_agent(n_states, n_actions, agent_parameters)
            if not callable(getattr(agent, "select_action", None)) or not callable(
                getattr(agent, "update", None)
            ):
                raise ValueError("Reinforcement agent must implement select_action(state) and update(...).")

            training = _run_episodes(
                env, agent, episodes, max_steps, seed, train=True,
                requires_next_action=metadata.get("requires_next_action", False),
            )
            evaluation = _run_episodes(
                env, agent, evaluation_episodes, max_steps, seed + episodes,
                train=False,
                requires_next_action=metadata.get("requires_next_action", False),
            )
            evaluation_policy = (
                "greedy"
                if callable(getattr(agent, "select_evaluation_action", None))
                else "agent_action"
            )
            metrics = {
                "training": _episode_metrics(training),
                "evaluation": _episode_metrics(evaluation),
                "evaluation_policy": evaluation_policy,
                "evaluation_updates_policy": False,
                "average_reward": float(np.mean(training["episode_rewards"])),
                "reward_standard_deviation": float(np.std(training["episode_rewards"])),
                "average_episode_length": float(np.mean(training["episode_lengths"])),
                "success_rate": float(np.mean(training["successes"])),
                "episode_count": int(episodes),
            }
            details = {
                "training": training,
                "evaluation": evaluation,
                "episode_rewards": training["episode_rewards"],
                "episode_lengths": training["episode_lengths"],
                "moving_average_rewards": training["moving_average_rewards"],
                "successes": training["successes"],
                "q_table": agent.q_table.tolist() if hasattr(agent, "q_table") else None,
                "environment": {"type": "GridWorld", "rows": rows, "columns": columns,
                                "observation_space": n_states, "action_space": n_actions},
            }
            models.append(common_result("reinforcement", metadata["task_type"],
                                        algorithm_id, metadata["name"],
                                        "success", time.perf_counter() - started,
                                        {
                                            "episodes": episodes,
                                            "evaluation_episodes": evaluation_episodes,
                                            "max_steps_per_episode": max_steps,
                                            **parameters,
                                            "random_state": seed,
                                        },
                                        metrics, details))
        except Exception as exc:
            models.append(failed_result(
                "reinforcement", "value_based", algorithm_id,
                time.perf_counter() - started, config, exc,
            ))
    return run_result("reinforcement", "value_based", config, models)


def _run_episodes(env, agent, episode_count, max_steps, seed, train,
                  requires_next_action):
    rewards = []
    episode_lengths = []
    successes = []
    evaluation_action = getattr(agent, "select_evaluation_action", None)
    select_action = (
        evaluation_action
        if not train and callable(evaluation_action)
        else agent.select_action
    )
    for episode in range(episode_count):
        state, _ = env.reset(seed=seed + episode)
        action = agent.select_action(state) if train else select_action(state)
        total_reward = 0.0
        terminated = False
        for step in range(max_steps):
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if train:
                next_action = agent.select_action(next_state)
                if requires_next_action:
                    agent.update(state, action, reward, next_state, next_action, terminated)
                else:
                    agent.update(state, action, reward, next_state, terminated)
                action = next_action
            elif not (terminated or truncated):
                action = select_action(next_state)
            state = next_state
            if terminated or truncated:
                break
        rewards.append(total_reward)
        episode_lengths.append(step + 1)
        successes.append(1.0 if terminated else 0.0)

    moving_window = min(100, episode_count)
    moving = [
        float(np.mean(rewards[max(0, index - moving_window + 1):index + 1]))
        for index in range(episode_count)
    ]
    return {
        "episode_rewards": rewards,
        "episode_lengths": episode_lengths,
        "moving_average_rewards": moving,
        "successes": successes,
    }


def _episode_metrics(episodes):
    rewards = episodes["episode_rewards"]
    lengths = episodes["episode_lengths"]
    successes = episodes["successes"]
    return {
        "average_reward": float(np.mean(rewards)),
        "reward_standard_deviation": float(np.std(rewards)),
        "average_episode_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "episode_count": int(len(rewards)),
    }
