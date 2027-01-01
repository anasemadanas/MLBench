"""Native scikit-learn Multinomial Naive Bayes estimator adapter."""
from sklearn.naive_bayes import MultinomialNB

ALGORITHM = {
    "id": "multinomial_nb",
    "name": "Multinomial Naive Bayes",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "multinomial",
    "variant_name": "Multinomial",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "preprocessing_mode": "nonnegative",
    "built_in": True,
    "default_parameters": {'alpha': 1.0, 'force_alpha': True, 'fit_prior': True, 'class_prior': None},
    "parameter_schema": {
        'alpha': {"type": 'number', "label": "Alpha (additive smoothing)", "minimum": 0, "help": "Alpha 1 is Laplace smoothing; values between 0 and 1 provide Lidstone smoothing."},
        'force_alpha': {"type": 'checkbox', "label": "Force alpha"},
        'fit_prior': {"type": 'checkbox', "label": "Learn class priors"},
        'class_prior': {"type": 'json', "label": "Class priors", "help": "Optional JSON array in class order, such as [0.5, 0.5]."},
    },
}


def create_model(**parameters):
    return MultinomialNB(**parameters), False
