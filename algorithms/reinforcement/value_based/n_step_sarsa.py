from environments.n_step_agent import NStepControlAgent

ALGORITHM = {
    "id": "n_step_sarsa", "name": "N-step SARSA",
    "description": "On-policy temporal-difference control using up to n sampled rewards and the behavior-policy value at the bootstrap state.",
    "learning_paradigm": "reinforcement", "task_type": "value_based", "built_in": True,
    "default_parameters": {"learning_rate": 0.1, "discount_factor": 0.95, "epsilon": 0.1, "n_step": 3},
    "parameter_schema": {
        "learning_rate": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        "discount_factor": {"type": "number", "minimum": 0, "maximum": 1},
        "epsilon": {"type": "number", "minimum": 0, "maximum": 1},
        "n_step": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    "system_parameters": {"random_seed": {"type": "integer", "minimum": 0}},
    "requires_next_action": True,
}


def create_agent(n_states, n_actions, parameters=None):
    return NStepControlAgent(n_states, n_actions, dict(parameters or {}), on_policy=True)
