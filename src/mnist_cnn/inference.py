"""Inference helpers for trained checkpoints."""

import numpy as np

from .data import preprocess_images
from .training import load_checkpoint


def predict(checkpoint: str, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model = load_checkpoint(checkpoint)
    probabilities = model.predict(preprocess_images(images), verbose=0)
    return np.argmax(probabilities, axis=1), probabilities
