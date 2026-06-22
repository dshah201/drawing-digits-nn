import numpy as np

from digit_drawer.preprocessing import preprocess_canvas


def test_blank_canvas_returns_blank_mnist_tensor() -> None:
    result = preprocess_canvas(np.zeros((100, 100), dtype=np.uint8))

    assert result.shape == (1, 28, 28, 1)
    assert result.dtype == np.float32
    assert result.sum() == 0


def test_light_background_is_inverted_and_digit_is_centered() -> None:
    canvas = np.full((100, 160, 3), 255, dtype=np.uint8)
    canvas[10:80, 20:32] = 0

    result = preprocess_canvas(canvas)
    digit = result[0, ..., 0]
    rows, columns = np.where(digit > 0.1)

    assert result.min() >= 0
    assert result.max() <= 1
    assert 11 <= rows.mean() <= 16
    assert 11 <= columns.mean() <= 16


def test_rgb_canvas_produces_nonempty_model_input() -> None:
    canvas = np.zeros((200, 200, 3), dtype=np.uint8)
    canvas[30:170, 90:115] = 255
    canvas[145:170, 70:130] = 255

    result = preprocess_canvas(canvas)

    assert result.shape == (1, 28, 28, 1)
    assert result.max() == 1
    assert result.sum() > 0

