"""Native scikit-learn Multi-layer Perceptron Classifier estimator adapter."""
from sklearn.neural_network import MLPClassifier

ALGORITHM = {
    "id": "mlp_clf",
    "name": "Multi-layer Perceptron Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {
        'hidden_layer_sizes': '100', 'activation': 'relu', 'solver': 'adam',
        'alpha': 0.0001, 'learning_rate_init': 0.001, 'max_iter': 200, 'random_state': 42,
    },
    "parameter_schema": {
        'hidden_layer_sizes': {"type": 'string', 'help': 'Comma-separated positive layer widths, for example 100,50.'},
        'activation': {"type": 'string', 'options': ['identity', 'logistic', 'tanh', 'relu']},
        'solver': {"type": 'string', 'options': ['lbfgs', 'sgd', 'adam']},
        'alpha': {"type": 'number', 'minimum': 0},
        'learning_rate_init': {"type": 'number', 'minimum': 0, 'exclusive_minimum': True},
        'max_iter': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    try:
        layers = tuple(int(width.strip()) for width in str(params.pop('hidden_layer_sizes', '100')).split(','))
    except (TypeError, ValueError):
        raise ValueError('MLP hidden_layer_sizes must be comma-separated positive integers.')
    if not layers or len(layers) > 5 or any(width < 1 or width > 2048 for width in layers):
        raise ValueError('MLP hidden_layer_sizes must contain 1 to 5 layer widths from 1 to 2048.')
    params['hidden_layer_sizes'] = layers
    return MLPClassifier(**params), True
