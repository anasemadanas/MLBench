"""Native scikit-learn Categorical Naive Bayes (scikit-learn) estimator adapter."""
from sklearn.naive_bayes import CategoricalNB

ALGORITHM = {
    "id": "categorical_nb",
    "name": "Categorical Naive Bayes (scikit-learn)",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "categorical_sklearn",
    "variant_name": "Categorical (scikit-learn)",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "preprocessing_mode": "categorical_nb",
    "built_in": True,
    "default_parameters": {'alpha': 1.0, 'force_alpha': True, 'fit_prior': True, 'class_prior': None, 'min_categories': None},
    "parameter_schema": {
        'alpha': {"type": "number", "label": "Alpha (additive smoothing)", "minimum": 0, "help": "Alpha 1 is Laplace smoothing; values between 0 and 1 provide Lidstone smoothing."},
        'force_alpha': {"type": "checkbox", "label": "Force alpha"},
        'fit_prior': {"type": "checkbox", "label": "Learn class priors"},
        'class_prior': {"type": "json", "label": "Class priors", "help": "Optional JSON array in class order, such as [0.5, 0.5]."},
        'min_categories': {"type": 'integer', 'minimum': 1, 'nullable': True},
    },
}


def create_model(**parameters):
    return CategoricalNB(**parameters), False
