class BaseEnvironment:
    """Minimal MLBench finite-environment protocol: reset(seed) and five-value step.

    This deliberately does not imply Gymnasium Space objects, registration, or
    support for arbitrary user-defined environments.
    """
    observation_space = None
    action_space = None

    def reset(self, seed=None):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError
