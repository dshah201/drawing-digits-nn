import numpy as np
import pytest

from digit_drawer.inference import analyze_probabilities


def test_clear_winner_is_reported_as_confident() -> None:
    probabilities = np.full(10, 0.01)
    probabilities[7] = 0.90
    probabilities[9] = 0.02

    result = analyze_probabilities(probabilities)

    assert result["predicted_digit"] == 7
    assert result["runner_up_digit"] == 9
    assert result["confidence"] == pytest.approx(0.90)
    assert result["is_uncertain"] is False


def test_close_top_predictions_are_reported_as_uncertain() -> None:
    probabilities = np.array([0.01, 0.02, 0.03, 0.40, 0.01, 0.02, 0.01, 0.03, 0.45, 0.02])

    result = analyze_probabilities(probabilities)

    assert result["predicted_digit"] == 8
    assert result["runner_up_digit"] == 3
    assert result["margin"] == pytest.approx(0.05)
    assert result["is_uncertain"] is True


def test_invalid_probability_vector_is_rejected() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        analyze_probabilities(np.full(10, 0.05))
