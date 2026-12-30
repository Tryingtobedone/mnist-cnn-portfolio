import numpy as np
import pytest

from mnist_cnn.data import preprocess_images


def test_preprocess_matches_notebook_contract():
    images = np.zeros((1, 28, 28), dtype=np.uint8)
    images[0, 0, 0] = 255
    result = preprocess_images(images)
    assert result.shape == (1, 28, 28, 1)
    assert result.dtype == np.float32
    assert result[0, 0, 0, 0] == 1.0


def test_preprocess_rejects_non_mnist_shape():
    with pytest.raises(ValueError):
        preprocess_images(np.zeros((1, 2, 2), dtype=np.uint8))


def test_preprocess_rejects_invalid_channel_layout():
    with pytest.raises(ValueError, match="expected images shaped"):
        preprocess_images(np.zeros((1, 28, 28, 3), dtype=np.uint8))


def test_preprocess_rejects_out_of_range_values():
    images = np.zeros((1, 28, 28), dtype=np.uint8)
    images[0, 0, 0] = 255
    images = images.astype(np.float32)
    images[0, 0, 1] = 256
    with pytest.raises(ValueError, match=r"range \[0, 255\]"):
        preprocess_images(images)
