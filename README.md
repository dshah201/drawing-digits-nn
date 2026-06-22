# Draw-a-Digit Neural Network

An interactive handwritten digit classifier built with TensorFlow and Pygame.
Draw a number from **0–9** and the app converts your sketch into an
MNIST-style image, runs it through a convolutional neural network, and displays
the model's confidence for every digit.

This project is a small, end-to-end machine learning demo: it covers model
training, image preprocessing, persistence, inference, and an interactive UI.

## Highlights

- Convolutional neural network trained on the 70,000-image MNIST dataset
- Real-time drawing canvas with ranked confidence scores
- MNIST-aware preprocessing: crop, scale, center, and normalize
- Saved model and training metrics for fast repeat launches
- Modular `src/` layout, command-line entry points, tests, and linting

## Quick start

Python 3.10–3.12 is recommended.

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

The first training run downloads MNIST and writes the trained network to
`artifacts/digit_classifier.keras`. Later app launches reuse that file.

You can also train automatically when launching the app:

```bash
digit-drawer --train-if-missing
```

## Controls

| Action | Mouse / keyboard |
| --- | --- |
| Draw | Hold the left mouse button |
| Predict | `Enter` or click **Predict** |
| Clear | `C`, `Backspace`, or click **Clear** |
| Quit | `Esc` |

## How it works

```text
Pygame canvas
      │
      ▼
crop → resize → center → normalize
      │
      ▼
28 × 28 grayscale image
      │
      ▼
CNN: Conv → Pool → Conv → Pool → Dense
      │
      ▼
probabilities for digits 0–9
```

The preprocessing step matters because MNIST digits are bright, centered
strokes on a dark 28×28 canvas. Matching that format makes freehand drawings
look more like the examples seen during training.

## Training options

```bash
train-digit-model --epochs 8 --batch-size 128
```

Training metrics are saved to `artifacts/training_metrics.json`. To replace an
existing model, add `--force`.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The main modules are:

- `app.py` — Pygame interface and prediction display
- `model.py` — CNN architecture, loading, and training
- `preprocessing.py` — conversion from canvas pixels to MNIST input
- `train.py` — training command-line interface

## License

Released under the [MIT License](LICENSE).

