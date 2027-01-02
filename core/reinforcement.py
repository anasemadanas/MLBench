import time
import uuid

import numpy as np

from environments.examples.gridworld import GridWorld
from core.common.random_state import read_random_state
from core.result_schema import common_result, failed_result, run_result
from core.configuration_instances import annotate_configuration, configuration_plan
from core.discovery import discover, load_algorithm
from core.parameter_validation import validate_algorithm_parameters
from core.model_inspection import retain_fitted
from core.background_jobs import progress as job_progress

MAX_TOTAL_RL_STEPS = 5_000_000


def run_reinforcement(config, artifact_owner=None):
    environment = config.get("environment", {})
    if not isinstance(environment, dict) or environment.get("type", "GridWorld") != "GridWorld":
        raise ValueError("Only the supported GridWorld environment is available.")
    algorithms = config.get("algorithms") or ["q_learning"]
    if not isinstance(algorithms, list) or any(not isinstance(name, str) or not name for name in algorithms):
        raise ValueError("Reinforcement algorithms must be a list of non-empty algorithm IDs.")
    plan = configuration_plan(config, algorithms)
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
    discovery = {item["id"]: item for item in discover()["algorithms"]}
    planning_by_instance = {}
    for item in plan:
        metadata = discovery.get(item["algorithm_id"], {})
        effective_parameters = {**metadata.get("default_parameters", {}), **metadata.get("parameters", {}),
                                **item["parameters"]}
        planning_value = effective_parameters.get("planning_steps", 5)
        planning_by_instance[item["instance_id"]] = (
            min(20, max(0, planning_value))
            if item["algorithm_id"] == "dyna_q" and isinstance(planning_value, int)
            and not isinstance(planning_value, bool) else
            (20 if item["algorithm_id"] == "dyna_q" else 0)
        )
    estimated_steps = len(plan) * (episodes + evaluation_episodes) * max_steps
    estimated_planning_updates = sum(
        episodes * max_steps * planning_by_instance[item["instance_id"]] for item in plan
    )
    estimated_work_units = estimated_steps + estimated_planning_updates
    if estimated_work_units > MAX_TOTAL_RL_STEPS:
        raise ValueError(
            f"The selected agents and episode settings require up to {estimated_work_units} environment/planning work units; "
            f"the per-request limit is {MAX_TOTAL_RL_STEPS}. Reduce agents, episodes, steps, or Dyna-Q planning updates."
        )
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

    models = []
    run_id = uuid.uuid4().hex
    for algorithm_index, item in enumerate(plan, 1):
        algorithm_id = item["algorithm_id"]
        job_progress(f"Preparing {algorithm_id}", algorithm_index - 1, len(plan))
        started = time.perf_counter()
        metadata = None
        try:
            metadata, module = load_algorithm(algorithm_id)
            if metadata["learning_paradigm"] != "reinforcement":
                raise ValueError("Selected module is not a reinforcement algorithm.")
            if metadata["task_type"] != "value_based":
                raise ValueError(
                    "The GridWorld execution adapter currently supports value-based agents only."
                )
            provided_parameters = {**shared_parameters, **item["parameters"]}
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
                discount_factor=parameters["discount_factor"],
            )
            evaluation = _run_episodes(
                env, agent, evaluation_episodes, max_steps, seed + episodes,
                train=False,
                requires_next_action=metadata.get("requires_next_action", False),
                discount_factor=parameters["discount_factor"],
            )
            evaluation_policy = (
                "greedy"
                if callable(getattr(agent, "select_evaluation_action", None))
                else "agent_action"
            )
            retain_fitted(run_id, item["instance_id"], agent, owner=artifact_owner,
                          provenance=metadata.get("implementation_metadata"),
                          source="reinforcement agent after training; no extra episodes run")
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
                "planning_updates": int(getattr(agent, "planning_update_count", 0)),
            }
            details = {
                "training": training,
                "evaluation": evaluation,
                "episode_rewards": training["episode_rewards"],
                "episode_lengths": training["episode_lengths"],
                "moving_average_rewards": training["moving_average_rewards"],
                "successes": training["successes"],
                "q_table": agent.q_table.tolist() if hasattr(agent, "q_table") else None,
                "environment": {
                    "type": "GridWorld", "environment_id": env.environment_id,
                    "rows": rows, "columns": columns,
                    "observation_space": n_states, "action_space": n_actions,
                    "observation_space_spec": {"kind": "discrete_flat_state_ids", "count": n_states,
                                                "grid_shape": [rows, columns]},
                    "action_space_spec": {"kind": "discrete", "count": n_actions,
                                          "labels": ["up", "down", "left", "right"]},
                    "transition_api": "reset(seed) -> (observation, info); step(action) -> (observation, reward, terminated, truncated, info)",
                },
                "planning_updates": int(getattr(agent, "planning_update_count", 0)),
            }
            models.append(annotate_configuration(common_result("reinforcement", metadata["task_type"],
                                        algorithm_id, metadata["name"],
                                        "success", time.perf_counter() - started,
                                        {
                                            "episodes": episodes,
                                            "evaluation_episodes": evaluation_episodes,
                                            "max_steps_per_episode": max_steps,
                                            **parameters,
                                            "random_state": seed,
                                        },
                                        metrics, details), item, metadata["name"]))
            job_progress(f"Completed {algorithm_id}", algorithm_index, len(plan))
        except Exception as exc:
            models.append(annotate_configuration(failed_result(
                "reinforcement", "value_based", algorithm_id,
                time.perf_counter() - started, {**config, "algorithm_params": item["parameters"]}, exc,
            ), item, metadata.get("name", algorithm_id) if metadata else algorithm_id))
    return run_result("reinforcement", "value_based", config, models, run_id=run_id,
                      estimated_agent_steps=int(estimated_steps),
                      estimated_planning_updates=int(estimated_planning_updates),
                      estimated_work_units=int(estimated_work_units))


def _run_episodes(env, agent, episode_count, max_steps, seed, train,
                  requires_next_action, discount_factor=0.95):
    rewards = []
    episode_lengths = []
    successes = []
    discounted_returns = []
    terminated_episodes = 0
    truncated_episodes = 0
    total_environment_steps = 0
    evaluation_action = getattr(agent, "select_evaluation_action", None)
    select_action = (
        evaluation_action
        if not train and callable(evaluation_action)
        else agent.select_action
    )
    for episode in range(episode_count):
        job_progress(f"Reinforcement episode {episode + 1}/{episode_count}", episode, episode_count)
        state, _ = env.reset(seed=seed + episode)
        if train and callable(getattr(agent, "start_episode", None)):
            agent.start_episode()
        action = agent.select_action(state) if train else select_action(state)
        total_reward = 0.0
        discounted_return = 0.0
        discount = 1.0
        terminated = False
        truncated = False
        next_action = None
        for step in range(max_steps):
            next_state, reward, terminated, environment_truncated, _ = env.step(action)
            truncated = bool(environment_truncated or (step == max_steps - 1 and not terminated))
            terminated = bool(terminated)
            total_reward += reward
            discounted_return += discount * reward
            discount *= discount_factor
            if train:
                next_action = (
                    agent.select_action(next_state)
                    if not terminated and (not truncated or requires_next_action)
                    else None
                )
                if requires_next_action:
                    agent.update(state, action, reward, next_state, next_action, terminated)
                else:
                    agent.update(state, action, reward, next_state, terminated)
                if not (terminated or truncated):
                    action = next_action
            elif not (terminated or truncated):
                action = select_action(next_state)
            state = next_state
            if terminated or truncated:
                break
        if train and callable(getattr(agent, "end_episode", None)):
            agent.end_episode(terminated=terminated, truncated=truncated,
                              final_state=state, final_action=next_action)
        rewards.append(total_reward)
        discounted_returns.append(discounted_return)
        episode_lengths.append(step + 1)
        successes.append(1.0 if terminated else 0.0)
        terminated_episodes += int(terminated)
        truncated_episodes += int(truncated and not terminated)
        total_environment_steps += step + 1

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
        "discounted_returns": discounted_returns,
        "terminated_episodes": terminated_episodes,
        "truncated_episodes": truncated_episodes,
        "total_environment_steps": total_environment_steps,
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
        "average_discounted_return": float(np.mean(episodes["discounted_returns"])),
        "terminated_episodes": int(episodes["terminated_episodes"]),
        "truncated_episodes": int(episodes["truncated_episodes"]),
        "total_environment_steps": int(episodes["total_environment_steps"]),
    }
