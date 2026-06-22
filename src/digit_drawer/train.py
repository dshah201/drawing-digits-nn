"""Command-line entry point for training the digit classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

from digit_drawer.model import DEFAULT_MODEL_PATH, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MNIST digit classifier.")
    parser.add_argument("--epochs", type=int, default=5, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to save the Keras model.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model_path.exists() and not args.force:
        raise SystemExit(
            f"Model already exists at {args.model_path}. Use --force to retrain it."
        )

    print("Training the digit classifier on MNIST...")
    _, metrics = train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_path=args.model_path,
    )
    print(
        f"Saved model to {args.model_path} "
        f"(test accuracy: {metrics['test_accuracy']:.2%})."
    )


if __name__ == "__main__":
    main()

