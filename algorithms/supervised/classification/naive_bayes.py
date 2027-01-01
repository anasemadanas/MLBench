from sklearn.naive_bayes import GaussianNB

ALGORITHM = {
    "id": "naive_bayes",
    "name": "Gaussian Naive Bayes",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "gaussian",
    "variant_name": "Gaussian",
    "description": "Gaussian Naive Bayes classification; variance smoothing and optional class priors are supported.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"priors": None, "var_smoothing": 1e-9},
    "parameter_schema": {
        "priors": {"type": "json", "label": "Class priors", "help": "Optional JSON array in class order, such as [0.5, 0.5]. Leave blank to estimate priors."},
        "var_smoothing": {"type": "number", "label": "Variance smoothing", "minimum": 0},
    },
    "built_in": True,
}


def create_model(**parameters):
    return GaussianNB(**parameters), False
