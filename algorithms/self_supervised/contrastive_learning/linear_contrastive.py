import numpy as np


ALGORITHM = {
    "id": "linear_contrastive",
    "name": "Linear Contrastive Representation",
    "description": "Custom margin-based contrastive objective: aligns Gaussian-augmented views and separates randomly paired samples. The legacy 'temperature' setting is a negative-pair margin, not InfoNCE temperature scaling.",
    "learning_paradigm": "self_supervised",
    "task_type": "contrastive_learning",
    "built_in": True,
    "default_parameters": {"embedding_dim": 8, "epochs": 100, "learning_rate": 0.02, "temperature": 0.5},
    "parameter_schema": {
        "embedding_dim": {"type": "integer", "minimum": 1, "maximum": "features"},
        "epochs": {"type": "integer", "minimum": 1, "maximum": 5000},
        "learning_rate": {
            "type": "number",
            "minimum": 0,
            "exclusive_minimum": True,
            "maximum": 1,
        },
        "temperature": {
            "type": "number", "minimum": 0, "exclusive_minimum": True,
            "label": "Negative-pair margin (legacy parameter: temperature)",
            "help": "Squared-hinge distance margin for negative pairs. This custom objective does not use InfoNCE temperature scaling.",
        },
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "dependencies": ["numpy"],
    "data_modalities": ["numeric_tabular"],
}


class LinearContrastive:
    def __init__(self, embedding_dim=8, epochs=100, learning_rate=0.02,
                 temperature=0.5, random_state=42):
        self.embedding_dim = int(embedding_dim)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.temperature = float(temperature)
        self.random_state = int(random_state)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("Contrastive training requires at least two rows and one numeric feature.")
        if not 1 <= self.embedding_dim <= X.shape[1]:
            raise ValueError("embedding_dim must be between 1 and the input feature count.")
        if not 1 <= self.epochs <= 5000 or self.learning_rate <= 0 or self.learning_rate > 1:
            raise ValueError("epochs must be 1-5000 and learning_rate must be in (0, 1].")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive.")
        rng = np.random.default_rng(self.random_state)
        self.projection_ = rng.normal(0, 1 / np.sqrt(X.shape[1]),
                                      (X.shape[1], self.embedding_dim))
        self.training_loss_ = []
        margin = float(self.temperature)

        for _ in range(self.epochs):
            noise_a = rng.normal(0, 0.05, X.shape)
            noise_b = rng.normal(0, 0.05, X.shape)
            positive_delta = noise_a - noise_b
            positive_projection = positive_delta @ self.projection_
            positive_loss = float(np.mean(positive_projection ** 2))
            gradient = (2.0 / positive_projection.size) * (positive_delta.T @ positive_projection)
            negative_loss = 0.0
            if X.shape[0] > 1:
                # Shuffle each epoch so row order does not define negative pairs.
                negative_order = rng.permutation(X.shape[0])
                negative_batch = X[negative_order]
                negative_delta = negative_batch - np.roll(negative_batch, 1, axis=0)
                negative_projection = negative_delta @ self.projection_
                distances = np.linalg.norm(negative_projection, axis=1) + 1e-8
                active = distances < margin
                if np.any(active):
                    gaps = margin - distances[active]
                    negative_loss = float(np.mean(gaps ** 2))
                    weights = np.zeros_like(distances)
                    weights[active] = -2.0 * gaps / max(1, int(np.sum(active))) / distances[active]
                    gradient += negative_delta.T @ (weights[:, None] * negative_projection)
            self.projection_ -= self.learning_rate * gradient
            self.training_loss_.append(positive_loss + negative_loss)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.projection_


def create_algorithm(parameters=None):
    parameters = dict(parameters or {})
    return LinearContrastive(
        embedding_dim=parameters.get("embedding_dim", 8),
        epochs=parameters.get("epochs", 100),
        learning_rate=parameters.get("learning_rate", 0.02),
        temperature=parameters.get("temperature", 0.5),
        random_state=parameters.get("random_state", 42),
    )
