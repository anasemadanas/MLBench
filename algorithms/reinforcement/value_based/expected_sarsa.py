import numpy as np

from environments.reinforcement_policy import DiscreteExplorationPolicy

ALGORITHM = {
    "id": "expected_sarsa", "name": "Expected SARSA",
    "description": "On-policy temporal-difference control using the behavior policy's expected next-state action value.",
    "learning_paradigm": "reinforcement", "task_type": "value_based", "built_in": True,
    "default_parameters": {"learning_rate": 0.1, "discount_factor": 0.95, "epsilon": 0.1},
    "parameter_schema": {
        "learning_rate": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        "discount_factor": {"type": "number", "minimum": 0, "maximum": 1},
        "epsilon": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "system_parameters": {"random_seed": {"type": "integer", "minimum": 0}},
}


class ExpectedSarsaAgent:
    def __init__(self, n_states, n_actions, parameters):
        self.q_table = np.zeros((int(n_states), int(n_actions)), dtype=float)
        self.learning_rate = float(parameters.get("learning_rate", 0.1))
        self.discount_factor = float(parameters.get("discount_factor", 0.95))
        self.rng = np.random.default_rng(int(parameters.get("random_seed", 42)))
        self.policy = DiscreteExplorationPolicy(n_states, n_actions, parameters, self.rng)

    def select_action(self, state):
        return self.policy.select(state, self.q_table[int(state)])

    def select_evaluation_action(self, state):
        return int(np.argmax(self.q_table[int(state)]))

    def start_episode(self):
        self.policy.start_episode()

    def update(self, state, action, reward, next_state, terminated=False):
        target = float(reward)
        if not terminated:
            probabilities = self.policy.probabilities(next_state, self.q_table[int(next_state)])
            target += self.discount_factor * float(probabilities @ self.q_table[int(next_state)])
        old = self.q_table[int(state), int(action)]
        self.q_table[int(state), int(action)] = old + self.learning_rate * (target - old)


def create_agent(n_states, n_actions, parameters=None):
    return ExpectedSarsaAgent(n_states, n_actions, dict(parameters or {}))
