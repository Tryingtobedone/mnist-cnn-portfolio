k# MNIST CNN Portfolio

An interactive handwritten digit recognition project built with Python, TensorFlow, and Streamlit. This project explores three neural network architectures trained on the MNIST dataset and provides an interactive environment to inspect their predictions and internal behavior.

## Features

- **Interactive Drawing Canvas** — Draw handwritten digits directly in the browser.
- **Image Upload** — Upload PNG or JPEG images for recognition.
- **Image Preprocessing** — Image normalization, inversion, centering, and resizing.
- **Model Comparison** — Compare predictions from three trained neural network architectures.
- **Prediction Probabilities** — Inspect confidence scores and probability distributions.
- **Neural Network Visualization** — Explore actual activations and learned-weight contributions.
- **Animated Contribution Pathways** — Observe selected positive contribution pathways supporting the predicted class.
- **Prediction History** — Review previous predictions during the current session.
- **Model Information** — Inspect architecture details and benchmark metrics.

## Neural Network Visualization

The application includes an interactive visualization of neural network behavior using actual model activations and learned weights.

The visualization presents:

- Input features.
- Selected hidden neurons.
- Output neurons representing digits 0–9.
- Positive contribution pathways supporting the predicted class.
- Animated cyan pathways illustrating selected signal contributions.

The visualization is an educational representation of selected activation and weight contributions, not a complete causal explanation of the model's decisions.

## Model Architectures

| Model | Architecture | Parameters |
|---|---|---:|
| Fully Connected Network | Flatten → Dense(128, ReLU) → Dense(10, Softmax) | 101,770 |
| Baseline CNN | Conv2D(24) → MaxPool → Conv2D(36) → MaxPool → Flatten → Dense(128) → Dense(10) | 124,670 |
| Challenge CNN | Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(64) → Flatten → Dense(64) → Dropout → Dense(10) | 93,322 |

## Model Performance

Results from the recorded Phase 2 experiment:

| Model | Training Accuracy | Test Accuracy | Test Loss |
|---|---:|---:|---:|
| Fully Connected Network | 98.47% | 97.44% | 0.08105 |
| Baseline CNN | 99.41% | 98.80% | 0.03860 |
| Challenge CNN | 98.77% | 99.10% | 0.03257 |

The Challenge CNN achieved the highest test accuracy in this experiment.

These values represent recorded experiment results. They should not be interpreted as independently reproduced benchmarks unless the corresponding training process has been executed and verified.

## Experiment Methodology

The project uses the MNIST dataset, consisting of 60,000 training images and 10,000 test images.

The preprocessing pipeline:

- Adds a channel dimension to grayscale images.
- Converts pixel values to `float32`.
- Normalizes pixel values from `[0, 255]` to `[0, 1]`.
- Preserves integer class labels for sparse categorical classification.

Three neural network architectures were explored:

1. Fully Connected Network.
2. Baseline Convolutional Neural Network.
3. Challenge Convolutional Neural Network.

The experiments compare model performance using training accuracy, test accuracy, and test loss.

## Project Structure

```text
mnist-cnn-portfolio/
├── app/
│   ├── components/
│   │   ├── drawing_canvas.py
│   │   ├── history_view.py
│   │   ├── neural_visualization.py
│   │   ├── prediction_view.py
│   │   └── preprocessing_view.py
│   ├── services/
│   │   └── app_service.py
│   └── streamlit_app.py
├── artifacts/
│   └── checkpoints/
│       ├── fc.keras
│       ├── cnn.keras
│       ├── challenge.keras
│       └── metadata.json
├── notebooks/
│   ├── mnist_academic_source.ipynb
│   └── neural_network_visualization_lab.ipynb
├── src/
│   └── mnist_cnn/
├── tests/
├── pyproject.toml
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Tryingtobedone/mnist-cnn-portfolio.git
cd mnist-cnn-portfolio
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

Linux / macOS / WSL:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install -e .
```

Install the Streamlit application dependencies if they are not included in the project installation:

```bash
python -m pip install streamlit streamlit-drawable-canvas
```

## Model Checkpoints

The application requires trained model checkpoints in:

```text
artifacts/checkpoints/
```

Expected files:

- `fc.keras`
- `cnn.keras`
- `challenge.keras`
- `metadata.json`

These local model artifacts are required for inference and are not necessarily included in the Git repository.

Make sure the checkpoint files are available in the expected directory before launching the application.

## Running the Application

Start the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

Open the local URL displayed in the terminal.

Basic usage:

1. Draw a digit or upload an image.
2. Click **Recognize Digit**.
3. Compare the predictions from all three models.
4. Inspect preprocessing stages and prediction probabilities.
5. Explore the neural network visualization and contribution pathways.

## Running Tests

Run the complete test suite:

```bash
pytest -v
```

Check code quality:

```bash
ruff check app src
```

Check formatting:

```bash
ruff format --check app src
```

## Academic Source and Provenance

The notebook [`notebooks/mnist_academic_source.ipynb`](notebooks/mnist_academic_source.ipynb) preserves the academic source material behind the original MNIST practical.

It contains student implementation and course-provided starter material. The original private notebook is not included in this public repository.

The portfolio application and supporting Python modules extend
