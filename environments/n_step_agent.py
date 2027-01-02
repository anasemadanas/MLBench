import numpy as np

from environments.reinforcement_policy import DiscreteExplorationPolicy


class NStepControlAgent:
    def __init__(self, n_states, n_actions, parameters, on_policy):
        self.q_table = np.zeros((int(n_states), int(n_actions)), dtype=float)
        self.n_step = int(parameters.get("n_step", 3))
        self.learning_rate = float(parameters.get("learning_rate", 0.1))
        self.discount_factor = float(parameters.get("discount_factor", 0.95))
        self.on_policy = bool(on_policy)
        self.rng = np.random.default_rng(int(parameters.get("random_seed", 42)))
        self.policy = DiscreteExplorationPolicy(n_states, n_actions, parameters, self.rng)
        self.pending = []

    def start_episode(self):
        self.policy.start_episode()
        self.pending.clear()

    def select_action(self, state):
        return self.policy.select(state, self.q_table[int(state)])

    def select_evaluation_action(self, state):
        return int(np.argmax(self.q_table[int(state)]))

    def update(self, state, action, reward, next_state, *args):
        if self.on_policy:
            next_action, terminated = args
        else:
            terminated = args[0]
            next_action = None
        self.pending.append((int(state), int(action), float(reward), int(next_state),
                             None if next_action is None else int(next_action), bool(terminated)))
        if len(self.pending) >= self.n_step:
            self._update_prefix(self.n_step, bootstrap=True)
            self.pending.pop(0)
        if terminated:
            self.end_episode(terminated=True, final_state=next_state, final_action=next_action)

    def _update_prefix(self, count, bootstrap):
        prefix = self.pending[:count]
        state, action = prefix[0][0], prefix[0][1]
        target = 0.0
        terminal_in_prefix = False
        for index, transition in enumerate(prefix):
            target += (self.discount_factor ** index) * transition[2]
            if transition[5]:
                terminal_in_prefix = True
                break
        if bootstrap and not terminal_in_prefix:
            last = prefix[-1]
            next_state, next_action = last[3], last[4]
            value = self.q_table[next_state, next_action] if self.on_policy else np.max(self.q_table[next_state])
            target += (self.discount_factor ** len(prefix)) * value
        old = self.q_table[state, action]
        self.q_table[state, action] = old + self.learning_rate * (target - old)

    def end_episode(self, terminated=False, truncated=False, final_state=None, final_action=None):
        while self.pending:
            count = min(self.n_step, len(self.pending))
            last = self.pending[count - 1]
            if truncated and final_state is not None:
                last = (last[0], last[1], last[2], int(final_state), final_action, last[5])
                self.pending[count - 1] = last
            self._update_prefix(count, bootstrap=not terminated)
            self.pending.pop(0)
