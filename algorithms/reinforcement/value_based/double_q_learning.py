import numpy as np

from environments.reinforcement_policy import DiscreteExplorationPolicy

ALGORITHM = {
    "id": "double_q_learning", "name": "Double Q-Learning",
    "description": "Off-policy temporal-difference control with two independently updated value tables to reduce maximization bias.",
    "learning_paradigm": "reinforcement", "task_type": "value_based", "built_in": True,
    "default_parameters": {"learning_rate": 0.1, "discount_factor": 0.95, "epsilon": 0.1},
    "parameter_schema": {
        "learning_rate": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        "discount_factor": {"type": "number", "minimum": 0, "maximum": 1},
        "epsilon": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "system_parameters": {"random_seed": {"type": "integer", "minimum": 0}},
}


class DoubleQLearningAgent:
    def __init__(self, n_states, n_actions, parameters):
        shape = (int(n_states), int(n_actions))
        self.q_a = np.zeros(shape, dtype=float)
        self.q_b = np.zeros(shape, dtype=float)
        self.learning_rate = float(parameters.get("learning_rate", 0.1))
        self.discount_factor = float(parameters.get("discount_factor", 0.95))
        self.rng = np.random.default_rng(int(parameters.get("random_seed", 42)))
        self.policy = DiscreteExplorationPolicy(n_states, n_actions, parameters, self.rng)

    @property
    def q_table(self):
        return (self.q_a + self.q_b) / 2.0

    def select_action(self, state):
        return self.policy.select(state, self.q_a[int(state)] + self.q_b[int(state)])

    def select_evaluation_action(self, state):
        return int(np.argmax(self.q_a[int(state)] + self.q_b[int(state)]))

    def start_episode(self):
        self.policy.start_episode()

    def update(self, state, action, reward, next_state, terminated=False):
        state, action, next_state = int(state), int(action), int(next_state)
        update_a = bool(self.rng.integers(2))
        selected, other = (self.q_a, self.q_b) if update_a else (self.q_b, self.q_a)
        target = float(reward)
        if not terminated:
            next_action = int(np.argmax(selected[next_state]))
            target += self.discount_factor * other[next_state, next_action]
        selected[state, action] += self.learning_rate * (target - selected[state, action])


def create_agent(n_states, n_actions, parameters=None):
    return DoubleQLearningAgent(n_states, n_actions, dict(parameters or {}))
