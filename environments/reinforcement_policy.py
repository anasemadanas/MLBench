import numpy as np


class DiscreteExplorationPolicy:
    """Bounded action-selection policies for finite tabular agents."""

    def __init__(self, n_states, n_actions, parameters, rng):
        self.n_actions = int(n_actions)
        self.rng = rng
        self.strategy = parameters.get("exploration_strategy", "epsilon_greedy")
        self.epsilon = float(parameters.get("epsilon", 0.1))
        self.epsilon_min = float(parameters.get("epsilon_min", 0.01))
        self.epsilon_decay = float(parameters.get("epsilon_decay", 1.0))
        self.temperature = float(parameters.get("temperature", 1.0))
        self.tie_breaking = parameters.get("tie_breaking", "first")
        self.current_epsilon = self.epsilon
        self.episodes_started = 0
        self.action_counts = np.zeros((int(n_states), self.n_actions), dtype=np.int64)

    def start_episode(self):
        if self.episodes_started:
            self.current_epsilon = max(self.epsilon_min, self.current_epsilon * self.epsilon_decay)
        self.episodes_started += 1

    def _argmax(self, values):
        values = np.asarray(values, dtype=float)
        candidates = np.flatnonzero(values == np.max(values))
        if self.tie_breaking == "random" and len(candidates) > 1:
            return int(self.rng.choice(candidates))
        return int(candidates[0])

    def _softmax(self, values):
        scaled = (np.asarray(values, dtype=float) - np.max(values)) / self.temperature
        probabilities = np.exp(scaled)
        return probabilities / probabilities.sum()

    def select(self, state, action_values):
        state = int(state)
        values = np.asarray(action_values, dtype=float)
        if values.shape != (self.n_actions,) or not np.all(np.isfinite(values)):
            raise ValueError("Action values must be a finite vector matching the discrete action space.")
        if self.strategy == "epsilon_greedy":
            if self.rng.random() < self.current_epsilon:
                action = int(self.rng.integers(self.n_actions))
            else:
                action = self._argmax(values)
        elif self.strategy == "softmax":
            action = int(self.rng.choice(self.n_actions, p=self._softmax(values)))
        else:
            raise ValueError(f"Unsupported discrete exploration strategy: {self.strategy}")
        self.action_counts[state, action] += 1
        return action

    def probabilities(self, state, action_values):
        values = np.asarray(action_values, dtype=float)
        if self.strategy == "softmax":
            return self._softmax(values)
        greedy = np.zeros(self.n_actions, dtype=float)
        best = np.flatnonzero(values == np.max(values))
        greedy[best] = 1.0 / len(best) if self.tie_breaking == "random" else 1.0
        if self.tie_breaking != "random" and len(best) > 1:
            greedy[:] = 0.0
            greedy[int(best[0])] = 1.0
        return (1.0 - self.current_epsilon) * greedy + self.current_epsilon / self.n_actions

    def greedy_action(self, action_values):
        return self._argmax(action_values)
