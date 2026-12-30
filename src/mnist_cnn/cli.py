"""Command-line entry points for training, evaluation, and inference."""

import argparse

import numpy as np
import tensorflow as tf

from .config import ExperimentConfig
from .data import load_mnist
from .evaluation import evaluate_predictions, save_evaluation
from .inference import predict
from .models import build_model
from .training import compile_model, fit_model, load_checkpoint
from .visualization import plot_history


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train an MNIST model.")
    parser.add_argument("--model", choices=["fc", "cnn", "challenge"], default="cnn")
    parser.add_argument("--validation-split", type=float, default=0.0)
    args = parser.parse_args()
    config = ExperimentConfig(validation_split=args.validation_split)
    tf.keras.utils.set_random_seed(config.seed)
    (train_images, train_labels), _ = load_mnist()
    model = compile_model(build_model(args.model), config)
    validation_data = None
    if config.validation_split:
        split_index = int(len(train_images) * (1 - config.validation_split))
        validation_data = (train_images[split_index:], train_labels[split_index:])
        train_images, train_labels = train_images[:split_index], train_labels[:split_index]
    history = fit_model(model, train_images, train_labels, config, args.model, validation_data)
    plot_history(history, config.artifacts_dir / "plots")
    print(f"Checkpoint saved to {config.checkpoint_path(args.model)}")


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an MNIST checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="artifacts/evaluation")
    args = parser.parse_args()
    (_, _), (images, labels) = load_mnist()
    probabilities = load_checkpoint(args.checkpoint).predict(images, verbose=0)
    metrics = evaluate_predictions(labels, probabilities)
    save_evaluation(metrics, args.output_dir)
    print(f"Accuracy: {metrics['accuracy']:.4%}")


def infer_main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on an MNIST NumPy batch.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    labels, probabilities = predict(args.checkpoint, np.load(args.input))
    for label, probability in zip(labels, probabilities):
        print(f"class={label} confidence={probability[label]:.4f}")
