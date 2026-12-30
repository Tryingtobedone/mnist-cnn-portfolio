"""MNIST loading and preprocessing."""

import numpy as np
import tensorflow as tf


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Validate and preprocess raw MNIST pixels exactly as in the notebook.

    Accepted inputs are ``(N, 28, 28)`` or ``(N, 28, 28, 1)`` arrays containing
    raw pixel values in ``[0, 255]``. The output is always ``float32`` shaped
    ``(N, 28, 28, 1)`` with values in ``[0, 1]``.
    """
    array = np.asarray(images)
    if array.ndim not in (3, 4):
        raise ValueError(
            f"expected a 3D (N, 28, 28) or 4D (N, 28, 28, 1) array, got {array.shape}"
        )
    if array.ndim == 3:
        array = np.expand_dims(array, axis=-1)
    if array.shape[1:] != (28, 28, 1):
        raise ValueError(f"expected images shaped (N, 28, 28[, 1]), got {array.shape}")
    if array.shape[0] == 0:
        raise ValueError("images must contain at least one sample")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"images must contain numeric pixel values, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError("images must contain only finite pixel values")
    if np.min(array) < 0 or np.max(array) > 255:
        raise ValueError("raw MNIST pixel values must be in the inclusive range [0, 255]")
    return (array / 255.0).astype(np.float32)


def load_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Download/load the canonical 60,000/10,000 MNIST split."""
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
    return (
        preprocess_images(train_images),
        train_labels.astype(np.int64),
    ), (
        preprocess_images(test_images),
        test_labels.astype(np.int64),
    )
