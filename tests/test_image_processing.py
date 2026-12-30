from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from mnist_cnn.image_processing import (
    ImageProcessingError,
    PreprocessingResult,
    preprocess_image,
    preprocess_to_tensor,
)


def white_digit(height=80, width=60, top=25, left=20, size=30):
    image = np.zeros((height, width), dtype=np.uint8)
    image[top : top + size, left : left + size // 3] = 255
    image[top + size - size // 3 : top + size, left : left + size] = 255
    return image


def test_white_digit_on_black_background_has_tensor_contract_and_stages():
    result = preprocess_image(white_digit(), include_stages=True)
    assert isinstance(result, PreprocessingResult)
    assert result.tensor.shape == (1, 28, 28, 1)
    assert result.tensor.dtype == np.float32
    assert 0.0 <= float(result.tensor.min()) <= float(result.tensor.max()) <= 1.0
    assert set(result.stages) == {
        "original",
        "grayscale",
        "polarity_normalized",
        "bounding_box",
        "cropped_digit",
        "resized_and_centered",
        "final_28x28",
    }
    assert result.bounding_box[0] > 0
    assert result.bounding_box[1] > 0


def test_black_digit_on_white_background_is_inverted():
    image = np.full((60, 60), 255, dtype=np.uint8)
    image[15:45, 26:34] = 0
    tensor = preprocess_to_tensor(image)
    assert float(tensor.max()) > 0.5
    assert float(tensor[0, 0, 0, 0]) == 0.0


def test_rgb_rgba_and_transparent_inputs_are_supported():
    grayscale = white_digit(50, 50, 15, 20, 20)
    rgb = np.stack([grayscale, grayscale, grayscale], axis=-1)
    rgba = np.concatenate([rgb, np.full((*grayscale.shape, 1), 255, dtype=np.uint8)], axis=-1)
    transparent = rgba.copy()
    transparent[..., 3] = np.where(grayscale > 0, 255, 0).astype(np.uint8)
    for image in (Image.fromarray(rgb), Image.fromarray(rgba), Image.fromarray(transparent)):
        assert preprocess_to_tensor(image).shape == (1, 28, 28, 1)


def test_png_bytes_and_large_margins_are_supported():
    image = Image.fromarray(white_digit(140, 120, 55, 50, 30), mode="L")
    stream = BytesIO()
    image.save(stream, format="PNG")
    result = preprocess_image(stream.getvalue(), include_stages=True)
    assert result.tensor.shape == (1, 28, 28, 1)
    assert result.bounding_box[2] - result.bounding_box[0] < 60
    assert result.bounding_box[3] - result.bounding_box[1] < 60


def test_digit_is_centered_by_center_of_mass():
    tensor = preprocess_to_tensor(white_digit(100, 100, 10, 5, 70))
    image = tensor[0, ..., 0]
    rows, columns = np.where(image > 0.1)
    assert 10 <= float(np.mean(rows)) <= 17
    assert 10 <= float(np.mean(columns)) <= 17


@pytest.mark.parametrize("image", [np.zeros((50, 50), dtype=np.uint8), b"not an image"])
def test_blank_and_corrupt_images_raise_clear_errors(image):
    with pytest.raises(ImageProcessingError):
        preprocess_to_tensor(image)


def test_invalid_numpy_dimensions_raise_clear_error():
    with pytest.raises(ImageProcessingError, match="NumPy images"):
        preprocess_to_tensor(np.zeros((1, 2, 3, 4, 5), dtype=np.uint8))
