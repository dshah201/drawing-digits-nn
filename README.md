# Draw-a-Digit: Explainable Neural Network

An interactive handwritten digit classifier that does more than return an
answer. Draw a number from **0-9** and the app shows:

- the model's prediction and confidence;
- all ten class probabilities;
- whether the result is ambiguous;
- the normalized 28x28 image the network actually received; and
- a saliency map of the pixels that most influenced its decision.

The result is a compact, end-to-end explainable AI project covering model
training, image preprocessing, persistence, inference, uncertainty, and an
interactive desktop interface.

## Why this project is interesting

MNIST classifiers are common. This project focuses on the less obvious part:
understanding what happens between a freehand drawing and a model's answer.

It exposes two frequent machine-learning failure modes:

1. **Input mismatch:** a drawing may look clear to a person but look very
   different after being resized and centered for the model.
2. **False certainty:** the largest probability is not always a trustworthy
   answer, especially when the two leading classes are close.

The interface makes both issues visible instead of hiding them behind a single
predicted digit.

## Features

- Convolutional neural network trained on the 70,000-image MNIST dataset
- Interactive Pygame drawing canvas
- MNIST-aware crop, resize, center, and normalization pipeline
- Gradient-based saliency map for each prediction
- Ambiguity detection using confidence, top-two margin, and entropy
- Complete probability distribution visualized as confidence bars
- Saved model and training metrics for fast repeat launches
- Modular package, command-line entry points, tests, linting, and CI

## Quick start

Python 3.10-3.12 is recommended.

```bash
git clone https://github.com/dshah201/drawing-digits-nn.git
cd drawing-digits-nn

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
# source .venv/bin/activate

pip install -e ".[app]"
train-digit-model
digit-drawer
```

The first training run downloads MNIST and saves the network to
`artifacts/digit_classifier.keras`. Later launches reuse the saved model.

You can also train automatically when launching:

```bash
digit-drawer --train-if-missing
```

## Controls

| Action | Mouse / keyboard |
| --- | --- |
| Draw | Hold the left mouse button |
| Predict and explain | `Enter`, `Space`, or click **Predict** |
| Clear | `C`, `Backspace`, or click **Clear** |
| Quit | `Esc` |

## System design

```mermaid
flowchart LR
    A[Freehand canvas] --> B[Crop strokes]
    B --> C[Resize and center]
    C --> D[28x28 normalized image]
    D --> E[Convolutional neural network]
    E --> F[Class probabilities]
    F --> G[Uncertainty analysis]
    E --> H[Input gradients]
    H --> I[Saliency map]
```

The network uses two convolution and pooling stages followed by a dense
classifier. During explanation, TensorFlow calculates the gradient of the
winning class with respect to each input pixel. Larger absolute gradients
identify pixels where a small change would have a stronger effect on the
prediction.

Saliency maps are useful debugging signals, not proof of human-like reasoning.
That distinction is intentional and worth discussing in an ML portfolio.

## Uncertainty

The app marks a result as uncertain when any of these conditions is true:

- winning confidence is below 70%;
- the top two classes differ by less than 25 percentage points; or
- normalized prediction entropy is above 0.55.

These thresholds are simple and interpretable. They are not a replacement for
formal probability calibration, but they demonstrate how a product can avoid
presenting every model output as equally reliable.

## Training

```bash
train-digit-model --epochs 8 --batch-size 128
```

Training uses early stopping and a fixed random seed. Metrics are saved to
`artifacts/training_metrics.json`. Add `--force` to replace an existing model.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

Project structure:

```text
src/digit_drawer/
|-- app.py             # Drawing interface and visualization
|-- inference.py       # Saliency and uncertainty analysis
|-- model.py           # CNN architecture, training, and persistence
|-- preprocessing.py   # Canvas-to-MNIST transformation
`-- train.py           # Training command-line interface
```

GitHub Actions runs the tests and Ruff checks on every push and pull request.

## Possible next experiments

- Calibrate probabilities with temperature scaling
- Compare saliency against integrated gradients
- Let users label corrections and evaluate personalized fine-tuning
- Export a session report containing difficult or ambiguous drawings
- Deploy a browser version while retaining the same inference pipeline

## License

Released under the [MIT License](LICENSE).
