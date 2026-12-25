class BaseEnvironment:
    observation_space = None
    action_space = None

    def reset(self, seed=None):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError
