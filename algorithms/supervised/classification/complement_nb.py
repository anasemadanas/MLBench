"""Native scikit-learn Complement Naive Bayes estimator adapter."""
from sklearn.naive_bayes import ComplementNB

ALGORITHM = {
    "id": "complement_nb",
    "name": "Complement Naive Bayes",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "complement",
    "variant_name": "Complement",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "preprocessing_mode": "nonnegative",
    "built_in": True,
    "default_parameters": {'alpha': 1.0, 'norm': False, 'force_alpha': True, 'fit_prior': True, 'class_prior': None},
    "parameter_schema": {
        'alpha': {"type": "number", "label": "Alpha (additive smoothing)", "minimum": 0, "help": "Alpha 1 is Laplace smoothing; values between 0 and 1 provide Lidstone smoothing."},
        'norm': {"type": "checkbox", "label": "Normalize complement weights"},
        'force_alpha': {"type": "checkbox", "label": "Force alpha"},
        'fit_prior': {"type": "checkbox", "label": "Learn class priors"},
        'class_prior': {"type": "json", "label": "Class priors", "help": "Optional JSON array in class order, such as [0.5, 0.5]."},
    },
}


def create_model(**parameters):
    return ComplementNB(**parameters), False
