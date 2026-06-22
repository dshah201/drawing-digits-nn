"""Model architecture, training, and persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_MODEL_PATH = Path("artifacts/digit_classifier.keras")
DEFAULT_METRICS_PATH = Path("artifacts/training_metrics.json")


def build_model() -> Any:
    """Build the convolutional neural network used for MNIST classification."""
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="mnist_digit_classifier",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_model(path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load a saved classifier."""
    import tensorflow as tf

    return tf.keras.models.load_model(path)


def train_model(
    *,
    epochs: int = 5,
    batch_size: int = 128,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> tuple[Any, dict[str, float]]:
    """Train on MNIST, evaluate the model, and save the resulting artifacts."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    (train_images, train_labels), (test_images, test_labels) = (
        tf.keras.datasets.mnist.load_data()
    )
    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0
    train_images = train_images[..., None]
    test_images = test_images[..., None]

    model = build_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        train_images,
        train_labels,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    metrics = {
        "epochs_completed": len(history.history["loss"]),
        "test_accuracy": round(float(test_accuracy), 6),
        "test_loss": round(float(test_loss), 6),
        "validation_accuracy": round(float(max(history.history["val_accuracy"])), 6),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return model, metrics

