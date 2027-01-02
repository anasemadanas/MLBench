import numpy as np
from environments.reinforcement_policy import DiscreteExplorationPolicy

ALGORITHM = {
    "id": "sarsa",
    "name": "SARSA",
    "description": "Tabular on-policy temporal-difference control.",
    "learning_paradigm": "reinforcement",
    "task_type": "value_based",
    "built_in": True,
    "default_parameters": {"learning_rate": 0.1, "discount_factor": 0.95, "epsilon": 0.1},
    "parameter_schema": {
        "learning_rate": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        "discount_factor": {"type": "number", "minimum": 0, "maximum": 1},
        "epsilon": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "system_parameters": {"random_seed": {"type": "integer", "minimum": 0}},
    "requires_next_action": True,
}


class SarsaAgent:
    def __init__(self, n_states, n_actions, learning_rate=0.1, discount_factor=0.95,
                 epsilon=0.1, random_seed=42, parameters=None):
        self.q_table = np.zeros((int(n_states), int(n_actions)), dtype=float)
        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(int(random_seed))
        self.policy = DiscreteExplorationPolicy(n_states, n_actions, {
            **(parameters or {}), "epsilon": epsilon,
        }, self.rng)

    def select_action(self, state):
        return self.policy.select(state, self.q_table[int(state)])

    def select_evaluation_action(self, state):
        return int(np.argmax(self.q_table[int(state)]))

    def start_episode(self):
        self.policy.start_episode()

    def update(self, state, action, reward, next_state, next_action, terminated=False):
        target = reward
        if not terminated:
            target += self.discount_factor * self.q_table[int(next_state), int(next_action)]
        self.q_table[int(state), int(action)] += self.learning_rate * (
            target - self.q_table[int(state), int(action)]
        )


def create_agent(n_states, n_actions, parameters=None):
    parameters = dict(parameters or {})
    return SarsaAgent(
        n_states,
        n_actions,
        learning_rate=parameters.get("learning_rate", 0.1),
        discount_factor=parameters.get("discount_factor", 0.95),
        epsilon=parameters.get("epsilon", 0.1),
        random_seed=parameters.get("random_seed", 42),
        parameters=parameters,
    )
