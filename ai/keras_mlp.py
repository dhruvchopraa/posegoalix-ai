"""A small TensorFlow/Keras neural network with a scikit-learn interface.

Wrapping the network as a scikit-learn estimator lets it go through exactly
the same cross-validation, metrics and saving code as the scikit-learn models,
so the comparison between them is like for like.
"""

import os
import tempfile

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder, StandardScaler


def tensorflow_available():
    try:
        import tensorflow  # noqa: F401
    except Exception:
        return False
    return True


class KerasMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, hidden_units=(64, 32), dropout=0.2, epochs=60, batch_size=64,
                 learning_rate=1e-3, random_state=42, verbose=0):
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.verbose = verbose

    def _build(self, n_features, n_classes):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(self.random_state)
        layers = [tf.keras.Input(shape=(n_features,))]
        for units in self.hidden_units:
            layers.append(tf.keras.layers.Dense(units, activation="relu"))
            layers.append(tf.keras.layers.Dropout(self.dropout))
        layers.append(tf.keras.layers.Dense(n_classes, activation="softmax"))
        model = tf.keras.Sequential(layers)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(self, X, y):
        import tensorflow as tf

        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.scaler_ = StandardScaler().fit(X)
        X_scaled = self.scaler_.transform(X)
        y_encoded = self.encoder_.transform(y)

        self.model_ = self._build(X_scaled.shape[1], len(self.classes_))
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        self.model_.fit(
            X_scaled,
            y_encoded,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.15,
            callbacks=[stop],
            verbose=self.verbose,
        )
        return self

    def predict_proba(self, X):
        return self.model_.predict(self.scaler_.transform(X), verbose=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # Keras models do not pickle reliably, so store the network as .keras bytes.
    def __getstate__(self):
        state = self.__dict__.copy()
        model = state.pop("model_", None)
        if model is not None:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "model.keras")
                model.save(path)
                with open(path, "rb") as f:
                    state["_model_bytes"] = f.read()
        return state

    def __setstate__(self, state):
        model_bytes = state.pop("_model_bytes", None)
        self.__dict__.update(state)
        if model_bytes is not None:
            import tensorflow as tf

            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "model.keras")
                with open(path, "wb") as f:
                    f.write(model_bytes)
                self.model_ = tf.keras.models.load_model(path)
