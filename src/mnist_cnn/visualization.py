"""Training and validation visualization."""

from pathlib import Path

import matplotlib.pyplot as plt


def plot_history(history, output_dir: str | Path) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    values = history.history
    for metric, label in (("accuracy", "Accuracy"), ("loss", "Loss")):
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(values[metric], label="train")
        validation_key = f"val_{metric}"
        if validation_key in values:
            axis.plot(values[validation_key], label="validation")
        axis.set(xlabel="Epoch", ylabel=label, title=f"Training and validation {label.lower()}")
        axis.legend()
        axis.grid(alpha=0.3)
        figure.tight_layout()
        figure.savefig(directory / f"{metric}.png", dpi=150)
        plt.close(figure)
