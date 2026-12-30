"""Evaluation metrics and report artifacts."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_predictions(y_true, probabilities: np.ndarray, num_classes: int = 10) -> dict:
    """Validate probability predictions and calculate classification metrics."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    if y_true.ndim != 1:
        raise ValueError(f"y_true must be a 1D array, got shape {y_true.shape}")
    if probabilities.ndim != 2:
        raise ValueError(
            f"probabilities must be a 2D array shaped (N, {num_classes}), "
            f"got {probabilities.shape}"
        )
    if probabilities.shape[0] != y_true.shape[0]:
        raise ValueError("y_true and probabilities must contain the same number of samples")
    if y_true.shape[0] == 0:
        raise ValueError("y_true and probabilities must contain at least one sample")
    if probabilities.shape[1] != num_classes:
        raise ValueError(f"probabilities must have exactly {num_classes} class columns")
    if not np.issubdtype(y_true.dtype, np.integer):
        raise TypeError("y_true must contain integer class labels")
    if np.any((y_true < 0) | (y_true >= num_classes)):
        raise ValueError(f"y_true labels must be in [0, {num_classes - 1}]")
    if not np.issubdtype(probabilities.dtype, np.number):
        raise TypeError("probabilities must contain numeric values")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must contain only finite values")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be in the inclusive range [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("each probability row must sum to 1")
    y_pred = np.argmax(probabilities, axis=1)
    labels = list(range(num_classes))
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "classification_report_text": classification_report(
            y_true, y_pred, labels=labels, zero_division=0
        ),
    }


def save_evaluation(metrics: dict, output_dir: str | Path) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (directory / "classification_report.txt").write_text(
        metrics["classification_report_text"], encoding="utf-8")
    matrix = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(xlabel="Predicted label", ylabel="True label", title="MNIST confusion matrix")
    axis.set_xticks(range(len(matrix)))
    axis.set_yticks(range(len(matrix)))
    for row in range(len(matrix)):
        for column in range(len(matrix)):
            axis.text(column, row, matrix[row, column], ha="center", va="center")
    figure.tight_layout()
    figure.savefig(directory / "confusion_matrix.png", dpi=150)
    plt.close(figure)
