# Handwriting Recognizer (Digits + Letters)

Draw a digit (0-9) or a letter (A-Z) and a small CNN guesses it, entirely in the browser.

- Digits model: trained on MNIST (about 99.5% test accuracy)
- Letters model: trained on EMNIST Letters (about 95% test accuracy, upper and lower case grouped together)
- Runs with [ONNX Runtime Web](https://onnxruntime.ai/), so the site needs no server or Python

## How it deploys

Every push to `main` runs the GitHub Actions workflow in `.github/workflows/deploy.yml`, which:

1. trains both models on CPU with `train.py` (about 15-25 minutes),
2. exports them to `digits.onnx` and `letters.onnx`,
3. publishes them together with `index.html` to GitHub Pages.

The live site is at `https://guptuv.github.io/handwriting-recognizer/`.

## Files

| File | What it is |
|---|---|
| `index.html` | The whole web app (drawing pad, preprocessing, inference) |
| `train.py` | Trains both CNNs and exports them to ONNX |
| `.github/workflows/deploy.yml` | Trains and deploys to GitHub Pages on every push |

## Run locally

```bash
pip install torch torchvision onnx onnxruntime
python train.py .            # writes digits.onnx and letters.onnx next to index.html
python -m http.server 8000   # then open http://localhost:8000
```

Opening `index.html` directly as a file will not work, because the models are loaded with `fetch`.
