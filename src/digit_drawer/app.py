"""Pygame interface for drawing and classifying handwritten digits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from digit_drawer.inference import PredictionInsight, explain_prediction
from digit_drawer.model import DEFAULT_MODEL_PATH, load_model, train_model
from digit_drawer.preprocessing import preprocess_canvas

WINDOW_SIZE = (1080, 680)
CANVAS_RECT = (40, 80, 560, 560)

BACKGROUND = (14, 18, 27)
PANEL = (25, 31, 44)
CANVAS = (0, 0, 0)
TEXT = (235, 239, 247)
MUTED = (145, 155, 176)
ACCENT = (91, 141, 239)
SUCCESS = (74, 222, 128)
STROKE = (255, 255, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw digits and classify them.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--train-if-missing",
        action="store_true",
        help="Train a model automatically if no saved model exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        if not args.train_if_missing:
            raise SystemExit(
                f"No trained model found at {args.model_path}.\n"
                "Run `train-digit-model` first, or launch with --train-if-missing."
            )
        print("No saved model found. Training one now...")
        model, _ = train_model(model_path=args.model_path)
    else:
        model = load_model(args.model_path)

    run_app(model)


def run_app(model: object) -> None:
    import pygame

    pygame.init()
    pygame.display.set_caption("Draw-a-Digit Neural Network")
    screen = pygame.display.set_mode(WINDOW_SIZE)
    clock = pygame.time.Clock()

    title_font = pygame.font.Font(None, 40)
    heading_font = pygame.font.Font(None, 64)
    body_font = pygame.font.Font(None, 25)
    small_font = pygame.font.Font(None, 21)

    canvas = pygame.Surface((CANVAS_RECT[2], CANVAS_RECT[3]))
    canvas.fill(CANVAS)
    insight: PredictionInsight | None = None
    previous_position: tuple[int, int] | None = None
    drawing = False

    predict_button = pygame.Rect(650, 580, 170, 42)
    clear_button = pygame.Rect(835, 580, 170, 42)

    def clear() -> None:
        nonlocal insight
        canvas.fill(CANVAS)
        insight = None

    def predict() -> None:
        nonlocal insight
        pixels = pygame.surfarray.array3d(canvas).transpose(1, 0, 2)
        model_input = preprocess_canvas(pixels)
        if not model_input.any():
            insight = None
            return
        insight = explain_prediction(model, model_input)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_c, pygame.K_BACKSPACE):
                    clear()
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    predict()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if predict_button.collidepoint(event.pos):
                    predict()
                elif clear_button.collidepoint(event.pos):
                    clear()
                elif _inside_canvas(event.pos):
                    drawing = True
                    previous_position = _canvas_position(event.pos)
                    pygame.draw.circle(canvas, STROKE, previous_position, 18)
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                drawing = False
                previous_position = None
            elif event.type == pygame.MOUSEMOTION and drawing and _inside_canvas(event.pos):
                current_position = _canvas_position(event.pos)
                if previous_position is not None:
                    pygame.draw.line(
                        canvas,
                        STROKE,
                        previous_position,
                        current_position,
                        width=36,
                    )
                pygame.draw.circle(canvas, STROKE, current_position, 18)
                previous_position = current_position

        screen.fill(BACKGROUND)
        screen.blit(title_font.render("Draw-a-Digit", True, TEXT), (40, 25))
        screen.blit(body_font.render("Prediction Lab", True, TEXT), (640, 30))
        subtitle = "Confidence, ambiguity, and pixel-level saliency"
        screen.blit(small_font.render(subtitle, True, MUTED), (640, 58))

        pygame.draw.rect(screen, PANEL, (620, 90, 420, 470), border_radius=14)
        screen.blit(canvas, CANVAS_RECT[:2])
        pygame.draw.rect(screen, (58, 68, 88), CANVAS_RECT, width=2, border_radius=4)

        _draw_results(
            screen,
            insight,
            heading_font=heading_font,
            body_font=body_font,
            small_font=small_font,
        )
        _draw_button(screen, predict_button, "Predict", body_font, ACCENT)
        _draw_button(screen, clear_button, "Clear", body_font, (62, 72, 92))

        hint = "Enter: predict   C: clear   Esc: quit"
        screen.blit(small_font.render(hint, True, MUTED), (650, 642))

        pygame.display.flip()
        clock.tick(120)

    pygame.quit()


def _draw_results(
    screen: object,
    insight: PredictionInsight | None,
    *,
    heading_font: object,
    body_font: object,
    small_font: object,
) -> None:
    import pygame

    if insight is None:
        message = body_font.render("Your prediction appears here", True, MUTED)
        screen.blit(message, (705, 310))
        return

    status_color = (244, 190, 77) if insight.is_uncertain else SUCCESS
    screen.blit(heading_font.render(str(insight.predicted_digit), True, status_color), (650, 105))
    confidence_label = body_font.render(f"{insight.confidence:.1%} confidence", True, TEXT)
    screen.blit(confidence_label, (710, 116))
    status_label = small_font.render(insight.status, True, status_color)
    screen.blit(status_label, (710, 143))

    _draw_explanation_images(screen, insight, small_font)

    for digit, probability in enumerate(insight.probabilities):
        y = 345 + digit * 20
        label = small_font.render(str(digit), True, TEXT)
        screen.blit(label, (650, y))
        pygame.draw.rect(screen, (47, 56, 74), (675, y + 3, 285, 11), border_radius=6)
        bar_width = max(2, round(285 * float(probability)))
        color = status_color if digit == insight.predicted_digit else ACCENT
        pygame.draw.rect(screen, color, (675, y + 3, bar_width, 11), border_radius=6)
        percent = small_font.render(f"{probability:.0%}", True, MUTED)
        screen.blit(percent, (970, y - 2))


def _draw_explanation_images(
    screen: object,
    insight: PredictionInsight,
    small_font: object,
) -> None:
    import pygame

    input_pixels = np.repeat(insight.model_input[..., None], 3, axis=2)
    input_surface = _array_to_surface(input_pixels)

    saliency_rgb = np.zeros((*insight.saliency.shape, 3), dtype=np.float32)
    saliency_rgb[..., 0] = insight.saliency
    saliency_rgb[..., 1] = insight.saliency * 0.35
    saliency_rgb[..., 2] = insight.model_input * 0.25
    saliency_surface = _array_to_surface(saliency_rgb)

    screen.blit(small_font.render("Model input", True, MUTED), (670, 184))
    screen.blit(small_font.render("Influential pixels", True, MUTED), (840, 184))
    screen.blit(pygame.transform.scale(input_surface, (112, 112)), (670, 207))
    screen.blit(pygame.transform.scale(saliency_surface, (112, 112)), (840, 207))


def _array_to_surface(image: np.ndarray) -> object:
    import pygame

    pixels = np.clip(image * 255, 0, 255).astype(np.uint8)
    return pygame.surfarray.make_surface(pixels.transpose(1, 0, 2))


def _draw_button(
    screen: object,
    rectangle: object,
    label: str,
    font: object,
    color: tuple[int, int, int],
) -> None:
    import pygame

    pygame.draw.rect(screen, color, rectangle, border_radius=8)
    text = font.render(label, True, TEXT)
    text_rectangle = text.get_rect(center=rectangle.center)
    screen.blit(text, text_rectangle)


def _inside_canvas(position: tuple[int, int]) -> bool:
    x, y = position
    left, top, width, height = CANVAS_RECT
    return left <= x < left + width and top <= y < top + height


def _canvas_position(position: tuple[int, int]) -> tuple[int, int]:
    return position[0] - CANVAS_RECT[0], position[1] - CANVAS_RECT[1]


if __name__ == "__main__":
    main()
