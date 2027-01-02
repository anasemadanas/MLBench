import numpy as np

from environments.reinforcement_policy import DiscreteExplorationPolicy

ALGORITHM = {
    "id": "monte_carlo_control", "name": "Monte Carlo Control",
    "description": "On-policy episodic control that updates action values from sampled returns using first-visit or every-visit semantics.",
    "learning_paradigm": "reinforcement", "task_type": "value_based", "built_in": True,
    "default_parameters": {"learning_rate": 0.1, "discount_factor": 0.95, "epsilon": 0.1, "visit_mode": "first_visit"},
    "parameter_schema": {
        "learning_rate": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        "discount_factor": {"type": "number", "minimum": 0, "maximum": 1},
        "epsilon": {"type": "number", "minimum": 0, "maximum": 1},
        "visit_mode": {"type": "string", "options": ["first_visit", "every_visit"]},
    },
    "system_parameters": {"random_seed": {"type": "integer", "minimum": 0}},
    "episode_based": True,
}


class MonteCarloControlAgent:
    def __init__(self, n_states, n_actions, parameters):
        self.q_table = np.zeros((int(n_states), int(n_actions)), dtype=float)
        self.return_counts = np.zeros(self.q_table.shape, dtype=np.int64)
        self.learning_rate = float(parameters.get("learning_rate", 0.1))
        self.discount_factor = float(parameters.get("discount_factor", 0.95))
        self.visit_mode = parameters.get("visit_mode", "first_visit")
        self.rng = np.random.default_rng(int(parameters.get("random_seed", 42)))
        self.policy = DiscreteExplorationPolicy(n_states, n_actions, parameters, self.rng)
        self.episode = []

    def select_action(self, state):
        return self.policy.select(state, self.q_table[int(state)])

    def select_evaluation_action(self, state):
        return int(np.argmax(self.q_table[int(state)]))

    def start_episode(self):
        self.policy.start_episode()
        self.episode.clear()

    def update(self, state, action, reward, next_state, terminated=False):
        self.episode.append((int(state), int(action), float(reward)))

    def end_episode(self, terminated=False, truncated=False, final_state=None, final_action=None):
        if not self.episode:
            return
        bootstrap = 0.0
        if truncated and final_state is not None:
            values = self.q_table[int(final_state)]
            probabilities = self.policy.probabilities(final_state, values)
            bootstrap = float(probabilities @ values)
        returns = []
        value = bootstrap
        for _, _, reward in reversed(self.episode):
            value = reward + self.discount_factor * value
            returns.append(value)
        returns.reverse()
        seen = set()
        for (state, action, _), value in zip(self.episode, returns):
            key = (state, action)
            if self.visit_mode == "first_visit" and key in seen:
                continue
            seen.add(key)
            self.return_counts[key] += 1
            self.q_table[key] += self.learning_rate * (value - self.q_table[key])
        self.episode.clear()


def create_agent(n_states, n_actions, parameters=None):
    return MonteCarloControlAgent(n_states, n_actions, dict(parameters or {}))
