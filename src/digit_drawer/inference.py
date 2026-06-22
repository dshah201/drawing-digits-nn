"""Prediction insights and lightweight model explainability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PredictionInsight:
    """Everything the interface needs to explain one prediction."""

    probabilities: np.ndarray
    model_input: np.ndarray
    saliency: np.ndarray
    predicted_digit: int
    runner_up_digit: int
    confidence: float
    margin: float
    normalized_entropy: float
    is_uncertain: bool

    @property
    def status(self) -> str:
        if self.is_uncertain:
            return f"Unsure: {self.predicted_digit} or {self.runner_up_digit}"
        return "Confident prediction"


def explain_prediction(model: object, model_input: np.ndarray) -> PredictionInsight:
    """Predict a digit and calculate which input pixels influenced that result.

    Saliency is the absolute gradient of the winning class probability with
    respect to each input pixel. It is intentionally lightweight enough to run
    interactively, while still exposing useful model behavior.
    """
    import tensorflow as tf

    inputs = tf.convert_to_tensor(model_input, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        predictions = model(inputs, training=False)
        predicted_digit = int(tf.argmax(predictions[0]).numpy())
        winning_score = predictions[0, predicted_digit]

    gradients = tape.gradient(winning_score, inputs)
    saliency = np.abs(np.asarray(gradients)[0, ..., 0])
    maximum = float(saliency.max())
    if maximum > 0:
        saliency /= maximum

    probabilities = np.asarray(predictions[0], dtype=np.float32)
    analysis = analyze_probabilities(probabilities)
    return PredictionInsight(
        probabilities=probabilities,
        model_input=np.asarray(model_input[0, ..., 0], dtype=np.float32),
        saliency=saliency.astype(np.float32),
        **analysis,
    )


def analyze_probabilities(probabilities: np.ndarray) -> dict[str, int | float | bool]:
    """Calculate confidence and ambiguity signals from class probabilities."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (10,):
        raise ValueError("Expected probabilities for exactly 10 digit classes.")
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, atol=1e-4):
        raise ValueError("Probabilities must be non-negative and sum to one.")

    ranking = np.argsort(values)[::-1]
    predicted_digit = int(ranking[0])
    runner_up_digit = int(ranking[1])
    confidence = float(values[predicted_digit])
    margin = confidence - float(values[runner_up_digit])

    nonzero = values[values > 0]
    entropy = -float(np.sum(nonzero * np.log(nonzero)))
    normalized_entropy = entropy / float(np.log(len(values)))
    is_uncertain = confidence < 0.70 or margin < 0.25 or normalized_entropy > 0.55

    return {
        "predicted_digit": predicted_digit,
        "runner_up_digit": runner_up_digit,
        "confidence": confidence,
        "margin": margin,
        "normalized_entropy": normalized_entropy,
        "is_uncertain": is_uncertain,
    }

