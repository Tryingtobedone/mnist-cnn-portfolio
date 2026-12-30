from types import SimpleNamespace

from mnist_cnn.visualization import plot_history


def test_plot_history_writes_training_and_validation_figures(tmp_path):
    history = SimpleNamespace(
        history={
            "accuracy": [0.5, 0.8],
            "val_accuracy": [0.4, 0.7],
            "loss": [1.0, 0.5],
            "val_loss": [1.1, 0.6],
        }
    )
    plot_history(history, tmp_path)
    assert (tmp_path / "accuracy.png").exists()
    assert (tmp_path / "loss.png").exists()
