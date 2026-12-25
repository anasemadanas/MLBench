from sklearn.svm import SVC

ALGORITHM = {
    "id": "svm",
    "name": "SVM (RBF)",
    "description": "Support-vector classification with an RBF kernel.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}


def create_model():
    return SVC(kernel='rbf'), True
