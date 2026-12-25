import numpy as np


ALGORITHM = {
    "id": "linear_autoencoder",
    "name": "Denoising Autoencoder",
    "description": "Learns a compact nonlinear representation by reconstructing randomly masked input features.",
    "learning_paradigm": "self_supervised",
    "task_type": "reconstruction",
    "built_in": True,
    "default_parameters": {"embedding_dim": 8, "epochs": 100, "learning_rate": 0.01, "mask_rate": 0.15},
    "parameter_schema": {
        "embedding_dim": {"type": "integer", "minimum": 1, "maximum": "features"},
        "epochs": {"type": "integer", "minimum": 1, "maximum": 5000},
        "learning_rate": {
            "type": "number",
            "minimum": 0,
            "exclusive_minimum": True,
            "maximum": 1,
        },
        "mask_rate": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "exclusive_maximum": True,
        },
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "dependencies": ["numpy"],
    "data_modalities": ["numeric_tabular"],
}


class DenoisingAutoencoder:
    def __init__(self, embedding_dim=8, epochs=100, learning_rate=0.01,
                 mask_rate=0.15, random_state=42):
        self.embedding_dim = int(embedding_dim)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.mask_rate = float(mask_rate)
        self.random_state = int(random_state)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
            raise ValueError("Autoencoder input must be a non-empty 2D numeric matrix.")
        if not 1 <= self.embedding_dim <= X.shape[1]:
            raise ValueError("embedding_dim must be between 1 and the input feature count.")
        if not 1 <= self.epochs <= 5000 or self.learning_rate <= 0 or self.learning_rate > 1:
            raise ValueError("epochs must be 1-5000 and learning_rate must be in (0, 1].")
        if not 0 <= self.mask_rate < 1:
            raise ValueError("mask_rate must be in [0, 1).")
        rng = np.random.default_rng(self.random_state)
        feature_count = X.shape[1]
        hidden_count = self.embedding_dim
        self.encoder_weights_ = rng.normal(0, 0.1, (feature_count, hidden_count))
        self.encoder_bias_ = np.zeros(hidden_count)
        self.decoder_weights_ = rng.normal(0, 0.1, (hidden_count, feature_count))
        self.decoder_bias_ = np.zeros(feature_count)
        self.training_loss_ = []
        scale = max(1, X.shape[0] * X.shape[1])

        for _ in range(self.epochs):
            mask = rng.random(X.shape) >= self.mask_rate
            corrupted = X * mask
            hidden = np.tanh(corrupted @ self.encoder_weights_ + self.encoder_bias_)
            reconstruction = hidden @ self.decoder_weights_ + self.decoder_bias_
            error = reconstruction - X
            loss = float(np.mean(error ** 2))
            grad_output = (2.0 / scale) * error
            grad_decoder = hidden.T @ grad_output
            grad_decoder_bias = grad_output.sum(axis=0)
            grad_hidden = (grad_output @ self.decoder_weights_.T) * (1.0 - hidden ** 2)
            grad_encoder = corrupted.T @ grad_hidden
            grad_encoder_bias = grad_hidden.sum(axis=0)
            rate = self.learning_rate
            self.decoder_weights_ -= rate * grad_decoder
            self.decoder_bias_ -= rate * grad_decoder_bias
            self.encoder_weights_ -= rate * grad_encoder
            self.encoder_bias_ -= rate * grad_encoder_bias
            self.training_loss_.append(loss)
        self.reconstruction_loss_ = float(np.mean(
            (self._reconstruct(X) - X) ** 2
        ))
        return self

    def _reconstruct(self, X):
        hidden = np.tanh(np.asarray(X, dtype=float) @ self.encoder_weights_ + self.encoder_bias_)
        return hidden @ self.decoder_weights_ + self.decoder_bias_

    def transform(self, X):
        return np.tanh(np.asarray(X, dtype=float) @ self.encoder_weights_ + self.encoder_bias_)


def create_algorithm(parameters=None):
    parameters = dict(parameters or {})
    return DenoisingAutoencoder(
        embedding_dim=parameters.get("embedding_dim", 8),
        epochs=parameters.get("epochs", 100),
        learning_rate=parameters.get("learning_rate", 0.01),
        mask_rate=parameters.get("mask_rate", 0.15),
        random_state=parameters.get("random_state", 42),
    )
