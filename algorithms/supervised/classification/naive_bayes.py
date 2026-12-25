from sklearn.naive_bayes import GaussianNB

ALGORITHM = {
    "id": "naive_bayes",
    "name": "Gaussian Naive Bayes",
    "family_id": "naive_bayes",
    "family_name": "Naive Bayes",
    "variant_id": "gaussian",
    "variant_name": "Gaussian",
    "description": "Gaussian Naive Bayes classification.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}


def create_model():
    return GaussianNB(), False
