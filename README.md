# MNIST CNN: From Academic Notebook to ML Engineering Repository

This repository refactors an individual academic MNIST practical into a small, testable machine-learning codebase. The sanitized academic notebook remains the primary source of truth for the preprocessing and experiments; the Python package makes those steps reusable and reproducible.

## Preserved academic results

| Model | Test accuracy | Parameters |
| --- | ---: | ---: |
| Fully Connected Network | **97.61%** | 101,770 |
| Baseline CNN | **98.79%** | 124,670 |

These are historical results recorded in the original notebook, not newly reproduced results from this package. No result is inferred or silently changed.

### Separate challenge experiments

The notebook also contains a distinct challenge CNN and dropout sweep. These are not part of the baseline comparison:

| Experiment | Test accuracy |
| --- | ---: |
| Standalone challenge model, dropout 0.5 | **98.96%** |
| Dropout sweep, rate 0.0 | **98.76%** |
| Dropout sweep, rate 0.3 | **99.09%** |
| Dropout sweep, rate 0.5 | **98.99%** |

The two `0.5` entries reflect separate notebook runs: the standalone challenge run and the dropout sweep. They are preserved as separate provenance records. The package supports this architecture as `--model challenge`, but these metrics must not be described as reproduced until that command is explicitly executed and reviewed.

The experiments use the standard MNIST split: 60,000 training images and 10,000 test images.

## Methodology

The source notebook loads `tf.keras.datasets.mnist`, adds a channel dimension, converts images to `float32`, and scales pixels from `[0, 255]` to `[0, 1]`. Labels are stored as `int64`. Both models use Adam (`learning_rate=1e-3`), sparse categorical cross-entropy, batch size 64, and five epochs.

The preserved CNN is:

`Conv2D(24, 3x3, ReLU) -> MaxPooling2D(2x2) -> Conv2D(36, 3x3, ReLU) -> MaxPooling2D(2x2) -> Flatten -> Dense(128, ReLU) -> Dense(10, softmax)`

The separate challenge CNN is:

`Conv2D(32) -> MaxPooling2D -> Conv2D(64) -> MaxPooling2D -> Conv2D(64) -> Flatten -> Dense(64) -> Dropout -> Dense(10, softmax)`

## Repository layout

```text
src/mnist_cnn/
  config.py        typed experiment configuration
  data.py          MNIST loading and preprocessing
  models.py        fully connected and baseline CNN architectures
  training.py      compilation, fitting, and checkpoint callbacks
  evaluation.py    metrics, confusion matrix, and classification report
  visualization.py training/validation plots
  inference.py     checkpoint loading and single/batch prediction
scripts/            train, evaluate, and infer entry points
tests/              pytest unit tests
  notebooks/          sanitized academic source and notebook documentation
```

## Setup

### Tested environment

The repository was runtime-verified in the following environment:

- Python 3.13.7
- TensorFlow 2.21.0

These are the tested versions, not the only supported versions. The declared compatibility ranges remain in `pyproject.toml` and the dependency files.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

## Commands

Run the test suite and lint checks:

```bash
pytest
ruff check src tests scripts
```

Train the preserved CNN (downloads MNIST and performs real model training):

```bash
python scripts/train.py --model cnn
# after `pip install -e .`, the equivalent installed command is:
mnist-train --model cnn
```

The supported model names are `fc`, `cnn`, and `challenge`. The default configuration preserves the original five-epoch baseline protocol. Training is intentionally opt-in and is not run by CI.

Generate the confusion matrix and classification report from a checkpoint:

```bash
python scripts/evaluate.py --checkpoint artifacts/checkpoints/cnn.keras
```

Run inference on an `.npy` batch shaped `(N, 28, 28)` or `(N, 28, 28, 1)`:

```bash
python scripts/infer.py --checkpoint artifacts/checkpoints/cnn.keras --input path/to/images.npy
```

Training is intentionally not run as part of repository setup or CI. It downloads the dataset, uses TensorFlow memory, and can take minutes on CPU; use the command above only when you approve the compute cost. The refactored default keeps the academic training protocol (`validation_split=0.0`). Pass `--validation-split 0.1` when a separate validation curve is desired; that is an operational diagnostic and is not the published academic run.

## Architecture and engineering notes

- Configuration is centralized in `ExperimentConfig` and can be overridden with CLI flags.
- `preprocess_images()` accepts only raw `(N, 28, 28)` or `(N, 28, 28, 1)` MNIST arrays with pixel values in `[0, 255]`.
- Checkpoints are saved in Keras `.keras` format and can be loaded without rebuilding the architecture manually.
- Evaluation writes a confusion matrix image, a text classification report, and a JSON metrics summary.
- Training visualization writes loss and accuracy plots. When validation data is supplied, validation series are included automatically.
- Tests cover preprocessing, model structure, model dispatch, forward passes, inference contracts, configuration validation, checkpoint callbacks, checkpoint round-tripping, visualization, and metric validation.

## Prediction engine

The backend prediction engine is independent of Streamlit and is ready for the
future application layer. `mnist_cnn.image_processing` accepts PIL images,
NumPy arrays, PNG/JPEG bytes, and image paths. It converts RGB/RGBA input to
grayscale, handles transparent backgrounds, normalizes polarity to a white
digit on black, crops margins, preserves aspect ratio, resizes the digit, and
returns a centered `float32` tensor shaped `(1, 28, 28, 1)` with values in
`[0, 1]`. Passing `include_stages=True` also exposes intermediate arrays for
visual inspection.

`ModelRegistry` lazily loads and caches only the three trained `.keras`
checkpoints. It validates input/output shapes, parameter counts from
`metadata.json`, and the ten-class probability contract; missing or invalid
checkpoints raise a clear error instead of creating random models.

`PredictionService.predict_one(image, model_ids=None)` preprocesses one image
and returns a `PredictionComparison` containing each model's ID, display name,
predicted digit, Softmax confidence, ten probabilities, and inference time in
milliseconds. Confidence is a probability, not a guarantee of correctness.
The preprocessing pipeline is designed for ordinary handwritten images, not as
a claim that user-drawn accuracy equals the MNIST test accuracy.

## Run the Streamlit application

With the existing WSL environment activated, install the app dependencies and
launch the local interface:

```bash
source ~/deep-learning/.venv/bin/activate
python -m pip install -r requirements-app.txt
streamlit run app/streamlit_app.py
```

The application uses separate drawing-canvas and image-upload controls, but
both pass through the same preprocessing and prediction service. It loads the
existing checkpoints on demand and caches them for the Streamlit process. Cloud
deployment is not configured by this repository yet.

## Reproducibility, provenance, and third-party software

The public provenance notebook is [`notebooks/mnist_academic_source.ipynb`](notebooks/mnist_academic_source.ipynb). It is a sanitized copy of an individually completed university practical and contains both student implementation and course-provided starter material. The original notebook is privately preserved and intentionally excluded from the public repository. Historical notebook metrics are retained as historical records and are not claimed as newly reproduced by the refactored package.

The project uses third-party software and data, including TensorFlow/Keras, NumPy, Matplotlib, scikit-learn, and the MNIST benchmark dataset loaded through `tf.keras.datasets.mnist`. Their respective documentation, attribution requirements, and terms should be consulted independently; this repository does not claim ownership of those components.

No `LICENSE` file is included. The confirmed permission to publish this academic material does not grant unrestricted reuse of third-party components or automatically define a license for the repository as a whole. Obtain permission before redistributing or reusing material beyond the intended portfolio publication.

## Limitations

MNIST is a clean, low-resolution benchmark and does not represent handwriting variation in production settings. The repository does not include model versioning, experiment tracking, a production serving layer, or a held-out external dataset. Reported academic metrics are retained as historical results and should not be treated as a newly reproduced benchmark until the training command is run and its generated artifacts are reviewed.

## Intended initial public repository manifest

The initial public release is intended to contain exactly:

```text
.github/workflows/ci.yml
.gitignore
LEARNING_GUIDE.md
README.md
notebooks/README.md
notebooks/mnist_academic_source.ipynb
pyproject.toml
requirements.txt
requirements-dev.txt
scripts/evaluate.py
scripts/infer.py
scripts/train.py
src/mnist_cnn/__init__.py
src/mnist_cnn/cli.py
src/mnist_cnn/config.py
src/mnist_cnn/data.py
src/mnist_cnn/evaluation.py
src/mnist_cnn/inference.py
src/mnist_cnn/models.py
src/mnist_cnn/training.py
src/mnist_cnn/visualization.py
tests/test_checkpoint.py
tests/test_config.py
tests/test_data.py
tests/test_evaluation.py
tests/test_inference.py
tests/test_models.py
tests/test_training.py
tests/test_visualization.py
```

The private original notebook, generated caches, packaging metadata, checkpoints, downloaded data, and temporary files are excluded from this manifest.
