import numpy as np

from mnist_cnn.evaluation import evaluate_predictions


def test_evaluation_returns_confusion_matrix_and_report():
    probabilities = np.zeros((3, 10), dtype=np.float32)
    probabilities[0, 0] = 1.0
    probabilities[1, 1] = 1.0
    probabilities[2, 0] = 1.0
    metrics = evaluate_predictions(np.array([0, 1, 1]), probabilities)
    assert metrics["accuracy"] == 2 / 3
    assert len(metrics["confusion_matrix"]) == 10
    assert "0" in metrics["classification_report"]


def test_evaluation_rejects_invalid_prediction_contracts():
    labels = np.array([0, 1])
    with np.testing.assert_raises_regex(ValueError, "2D"):
        evaluate_predictions(labels, np.zeros(2))
    with np.testing.assert_raises_regex(ValueError, "same number"):
        evaluate_predictions(labels, np.zeros((1, 10)))
    probabilities = np.zeros((2, 10))
    probabilities[:, 0] = 0.5
    with np.testing.assert_raises_regex(ValueError, "sum to 1"):
        evaluate_predictions(labels, probabilities)
