"""Convert freehand canvas images into MNIST-shaped model inputs."""

from __future__ import annotations

import numpy as np
from PIL import Image

IMAGE_SIZE = 28
DIGIT_SIZE = 20


def preprocess_canvas(image: np.ndarray) -> np.ndarray:
    """Return a canvas image as a normalized ``(1, 28, 28, 1)`` tensor.

    The function accepts grayscale or RGB pixels. It detects a light
    background and inverts it automatically, crops around the drawn strokes,
    scales the digit to fit a 20×20 box, and centers it by center of mass.
    """
    grayscale = _to_grayscale(image)
    if _edge_brightness(grayscale) > 127:
        grayscale = 255 - grayscale

    mask = grayscale > 20
    output = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    if not mask.any():
        return output.astype(np.float32)[None, ..., None]

    rows, columns = np.where(mask)
    cropped = grayscale[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]

    height, width = cropped.shape
    scale = DIGIT_SIZE / max(height, width)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = Image.fromarray(cropped).resize(
        (resized_width, resized_height),
        Image.Resampling.LANCZOS,
    )

    top = (IMAGE_SIZE - resized_height) // 2
    left = (IMAGE_SIZE - resized_width) // 2
    output[top : top + resized_height, left : left + resized_width] = np.asarray(resized)
    output = _center_by_mass(output)

    return (output.astype(np.float32) / 255.0)[None, ..., None]


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    pixels = np.asarray(image)
    if pixels.ndim == 2:
        return np.clip(pixels, 0, 255).astype(np.uint8)
    if pixels.ndim == 3 and pixels.shape[2] >= 3:
        rgb = pixels[..., :3].astype(np.float32)
        luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        return np.clip(luminance, 0, 255).astype(np.uint8)
    raise ValueError("Expected a grayscale or RGB image array.")


def _edge_brightness(image: np.ndarray) -> float:
    edges = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    return float(np.median(edges))


def _center_by_mass(image: np.ndarray) -> np.ndarray:
    total = float(image.sum())
    if total == 0:
        return image

    rows, columns = np.indices(image.shape)
    center_row = float((rows * image).sum() / total)
    center_column = float((columns * image).sum() / total)
    target = (IMAGE_SIZE - 1) / 2
    row_shift = round(target - center_row)
    column_shift = round(target - center_column)
    return _translate(image, row_shift, column_shift)


def _translate(image: np.ndarray, row_shift: int, column_shift: int) -> np.ndarray:
    translated = np.zeros_like(image)

    source_row_start = max(0, -row_shift)
    source_row_end = min(IMAGE_SIZE, IMAGE_SIZE - row_shift)
    source_column_start = max(0, -column_shift)
    source_column_end = min(IMAGE_SIZE, IMAGE_SIZE - column_shift)

    target_row_start = max(0, row_shift)
    target_row_end = target_row_start + (source_row_end - source_row_start)
    target_column_start = max(0, column_shift)
    target_column_end = target_column_start + (source_column_end - source_column_start)

    translated[target_row_start:target_row_end, target_column_start:target_column_end] = image[
        source_row_start:source_row_end,
        source_column_start:source_column_end,
    ]
    return translated

