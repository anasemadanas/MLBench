import numpy as np

from algorithms.reinforcement.value_based.q_learning import QLearningAgent

ALGORITHM = {
    "id": "dyna_q", "name": "Dyna-Q",
    "description": "Model-based tabular control that combines one-step Q-learning with bounded sampled planning updates from an empirical transition model.",
    "learning_paradigm": "reinforcement", "task_type": "value_based", "built_in": True,
    "default_parameters": {"learning_rate": 0.1, "discount_factor": 0.95, "epsilon": 0.1, "planning_steps": 5},
    "parameter_schema": {
        "learning_rate": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        "discount_factor": {"type": "number", "minimum": 0, "maximum": 1},
        "epsilon": {"type": "number", "minimum": 0, "maximum": 1},
        "planning_steps": {"type": "integer", "minimum": 0, "maximum": 20},
    },
    "system_parameters": {"random_seed": {"type": "integer", "minimum": 0}},
}


class DynaQAgent(QLearningAgent):
    def __init__(self, n_states, n_actions, parameters):
        super().__init__(n_states, n_actions,
                         learning_rate=parameters.get("learning_rate", 0.1),
                         discount_factor=parameters.get("discount_factor", 0.95),
                         epsilon=parameters.get("epsilon", 0.1),
                         random_seed=parameters.get("random_seed", 42), parameters=parameters)
        self.planning_steps = int(parameters.get("planning_steps", 5))
        self.model = {}
        self.model_pairs = []
        self.planning_update_count = 0

    def update(self, state, action, reward, next_state, terminated=False):
        super().update(state, action, reward, next_state, terminated)
        pair = (int(state), int(action))
        if pair not in self.model:
            self.model_pairs.append(pair)
        self.model[pair] = (float(reward), int(next_state), bool(terminated))
        for _ in range(self.planning_steps):
            simulated_state, simulated_action = self.model_pairs[int(self.rng.integers(len(self.model_pairs)))]
            simulated_reward, simulated_next_state, simulated_terminated = self.model[(simulated_state, simulated_action)]
            super().update(simulated_state, simulated_action, simulated_reward,
                           simulated_next_state, simulated_terminated)
            self.planning_update_count += 1


def create_agent(n_states, n_actions, parameters=None):
    return DynaQAgent(n_states, n_actions, dict(parameters or {}))
