"""Native scikit-learn OrthogonalMatchingPursuitCV adapter."""

from sklearn.linear_model import OrthogonalMatchingPursuitCV


ALGORITHM = {
    "id": "orthogonal_matching_pursuit_cv",
    "name": "Orthogonal Matching Pursuit CV",
    "description": "Native OrthogonalMatchingPursuitCV, selecting a sparse coefficient count within each outer training partition.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {"copy": True, "fit_intercept": True, "max_iter": None, "cv": None},
    "parameter_schema": {
        "copy": {"type": "checkbox"}, "fit_intercept": {"type": "checkbox"},
        "max_iter": {"type": "integer", "minimum": 1, "maximum": "features", "nullable": True},
        "cv": {"type": "integer", "minimum": 2, "maximum": 10, "nullable": True},
    },
}


def create_model(**parameters):
    return OrthogonalMatchingPursuitCV(**parameters), True
