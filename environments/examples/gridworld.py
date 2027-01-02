from environments.base_environment import BaseEnvironment


class GridWorld(BaseEnvironment):
    def __init__(self, rows=4, columns=4, seed=None):
        for name, value in (("rows", rows), ("columns", columns)):
            if isinstance(value, bool) or not isinstance(value, int) or not 2 <= value <= 20:
                raise ValueError(f"GridWorld {name} must be an integer from 2 to 20.")
        self.rows = int(rows)
        self.columns = int(columns)
        self.observation_space = (self.rows, self.columns)
        self.action_space = 4
        self.n_states = self.rows * self.columns
        self.environment_id = f"GridWorld:{self.rows}x{self.columns}"
        self.start = (0, 0)
        self.goal = (self.rows - 1, self.columns - 1)
        self.position = self.start
        self.seed_value = seed

    def reset(self, seed=None):
        if seed is not None:
            self.seed_value = seed
        self.position = self.start
        return self._observation(), {}

    def _observation(self):
        return self.position[0] * self.columns + self.position[1]

    def step(self, action):
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < self.action_space:
            raise ValueError("Action must be an integer from 0 (up) to 3 (right).")
        row, column = self.position
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            row = min(self.rows - 1, row + 1)
        elif action == 2:
            column = max(0, column - 1)
        elif action == 3:
            column = min(self.columns - 1, column + 1)
        else:
            raise ValueError("Action must be 0 (up), 1 (down), 2 (left), or 3 (right).")
        self.position = (row, column)
        terminated = self.position == self.goal
        reward = 1.0 if terminated else -0.01
        return self._observation(), reward, terminated, False, {}
