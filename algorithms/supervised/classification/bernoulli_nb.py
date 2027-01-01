"""Native scikit-learn Bernoulli Naive Bayes estimator adapter."""
from sklearn.naive_bayes import BernoulliNB

ALGORITHM = {
    "id": "bernoulli_nb",
    "name": "Bernoulli Naive Bayes",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "bernoulli",
    "variant_name": "Bernoulli",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'alpha': 1.0, 'binarize': 0.0, 'force_alpha': True, 'fit_prior': True, 'class_prior': None},
    "parameter_schema": {
        'alpha': {"type": 'number', "label": "Alpha (additive smoothing)", "minimum": 0, "help": "Alpha 1 is Laplace smoothing; values between 0 and 1 provide Lidstone smoothing."},
        'binarize': {"type": 'number', "label": "Binarization threshold"},
        'force_alpha': {"type": "checkbox", "label": "Force alpha"},
        'fit_prior': {"type": "checkbox", "label": "Learn class priors"},
        'class_prior': {"type": "json", "label": "Class priors", "help": "Optional JSON array in class order, such as [0.5, 0.5]."},
    },
}


def create_model(**parameters):
    return BernoulliNB(**parameters), False
