"""Convert handwritten digit images into the MNIST tensor contract.

The pipeline normalizes the image to a white digit on a black background,
removes surrounding margins, preserves aspect ratio, and centers the resized
digit on a 28x28 canvas.  It intentionally uses grayscale intensity rather
than a hard threshold so antialiased strokes remain available to the models.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError


class ImageProcessingError(ValueError):
    """User-facing error raised when an image cannot be prepared for MNIST."""


@dataclass(frozen=True)
class PreprocessingResult:
    """Preprocessed model input and optional visual inspection stages."""

    tensor: np.ndarray
    stages: dict[str, np.ndarray]
    bounding_box: tuple[int, int, int, int]


def _as_unit_interval(array: np.ndarray) -> np.ndarray:
    if not np.issubdtype(array.dtype, np.number):
        raise ImageProcessingError("image pixels must be numeric")
    if not np.isfinite(array).all():
        raise ImageProcessingError("image pixels must be finite")
    minimum = float(np.min(array)) if array.size else 0.0
    maximum = float(np.max(array)) if array.size else 0.0
    if minimum < 0:
        raise ImageProcessingError("image pixels cannot be negative")
    if maximum <= 1.0:
        return array.astype(np.float32)
    if maximum <= 255.0:
        return (array / 255.0).astype(np.float32)
    raise ImageProcessingError("image pixels must be in the range [0, 255]")


def _array_to_grayscale(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        return _as_unit_interval(array)
    if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
        raise ImageProcessingError(
            "NumPy images must have shape (height, width), (height, width, 1), "
            "(height, width, 3), or (height, width, 4)"
        )
    array = _as_unit_interval(array)
    if array.shape[-1] == 1:
        return array[..., 0]
    if array.shape[-1] == 4:
        rgb, alpha = array[..., :3], array[..., 3:4]
        array = rgb * alpha
    return (
        0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
    ).astype(np.float32)


def _to_grayscale(image: Any) -> np.ndarray:
    if isinstance(image, (bytes, bytearray, memoryview)):
        try:
            with Image.open(BytesIO(bytes(image))) as pil_image:
                pil_image.load()
                return _to_grayscale(pil_image.copy())
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageProcessingError("image bytes are not a valid PNG or JPEG image") from exc
    if isinstance(image, (str, Path)):
        try:
            with Image.open(image) as pil_image:
                pil_image.load()
                return _to_grayscale(pil_image.copy())
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageProcessingError("image file could not be opened") from exc
    if isinstance(image, Image.Image):
        if image.mode == "RGBA":
            rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
            return _array_to_grayscale(rgba)
        if image.mode in ("RGB", "L", "I", "F"):
            converted = image.convert("RGB" if image.mode != "L" else "L")
            return _array_to_grayscale(np.asarray(converted))
        return _array_to_grayscale(np.asarray(image.convert("RGBA")))
    return _array_to_grayscale(np.asarray(image))


def _normalize_polarity(grayscale: np.ndarray) -> np.ndarray:
    height, width = grayscale.shape
    border = np.concatenate(
        [grayscale[0, :], grayscale[-1, :], grayscale[:, 0], grayscale[:, -1]]
    )
    # The border is a reliable background estimate for canvas and uploaded
    # images with margins. White-background documents are inverted.
    if float(np.median(border)) > 0.5:
        return (1.0 - grayscale).astype(np.float32)
    if height == 0 or width == 0:
        raise ImageProcessingError("image must have non-zero width and height")
    return grayscale.astype(np.float32)


def _digit_bounds(normalized: np.ndarray) -> tuple[int, int, int, int]:
    maximum = float(np.max(normalized))
    if maximum < 0.05:
        raise ImageProcessingError("image is blank or contains no visible digit")
    threshold = max(0.05, maximum * 0.10)
    mask = normalized > threshold
    if int(mask.sum()) < 2:
        raise ImageProcessingError("image is blank or contains no visible digit")
    rows, columns = np.where(mask)
    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(columns.min()), int(columns.max()) + 1
    height, width = normalized.shape
    margin = max(1, int(round(max(bottom - top, right - left) * 0.05)))
    return (
        max(0, left - margin),
        max(0, top - margin),
        min(width, right + margin),
        min(height, bottom + margin),
    )


def _boxed_image(image: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
    boxed = Image.fromarray(np.clip(image * 255, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(boxed)
    left, top, right, bottom = bounds
    draw.rectangle((left, top, max(left, right - 1), max(top, bottom - 1)), outline=255, width=1)
    return np.asarray(boxed, dtype=np.float32) / 255.0


def _shift_to_center(canvas: np.ndarray) -> np.ndarray:
    rows, columns = np.where(canvas > 0.02)
    if len(rows) == 0:
        return canvas.astype(np.float32)
    weights = canvas[rows, columns]
    center_y = float(np.average(rows, weights=weights))
    center_x = float(np.average(columns, weights=weights))
    shift_y = int(round(13.5 - center_y))
    shift_x = int(round(13.5 - center_x))
    shifted = np.zeros_like(canvas, dtype=np.float32)
    source_top = max(0, -shift_y)
    source_bottom = min(28, 28 - shift_y)
    source_left = max(0, -shift_x)
    source_right = min(28, 28 - shift_x)
    target_top = max(0, shift_y)
    target_bottom = target_top + (source_bottom - source_top)
    target_left = max(0, shift_x)
    target_right = target_left + (source_right - source_left)
    if source_bottom > source_top and source_right > source_left:
        shifted[target_top:target_bottom, target_left:target_right] = canvas[
            source_top:source_bottom, source_left:source_right
        ]
    return shifted


def _prepare(grayscale: np.ndarray, include_stages: bool) -> PreprocessingResult:
    if grayscale.ndim != 2 or min(grayscale.shape) == 0:
        raise ImageProcessingError("image must have non-zero width and height")
    normalized = _normalize_polarity(grayscale)
    bounds = _digit_bounds(normalized)
    left, top, right, bottom = bounds
    cropped = normalized[top:bottom, left:right]
    side = max(cropped.shape)
    square = np.zeros((side, side), dtype=np.float32)
    offset_y = (side - cropped.shape[0]) // 2
    offset_x = (side - cropped.shape[1]) // 2
    square[offset_y : offset_y + cropped.shape[0], offset_x : offset_x + cropped.shape[1]] = cropped

    resized_height = max(1, int(round(20 * cropped.shape[0] / max(cropped.shape))))
    resized_width = max(1, int(round(20 * cropped.shape[1] / max(cropped.shape))))
    resized = Image.fromarray(np.clip(square * 255, 0, 255).astype(np.uint8), mode="L")
    resized = resized.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    resized_array = np.asarray(resized, dtype=np.float32) / 255.0
    canvas = np.zeros((28, 28), dtype=np.float32)
    top_28 = (28 - resized_height) // 2
    left_28 = (28 - resized_width) // 2
    canvas[top_28 : top_28 + resized_height, left_28 : left_28 + resized_width] = resized_array
    centered = _shift_to_center(canvas)
    tensor = centered[None, ..., None].astype(np.float32)

    stages: dict[str, np.ndarray] = {}
    if include_stages:
        stages = {
            "original": grayscale.copy(),
            "grayscale": grayscale.copy(),
            "polarity_normalized": normalized.copy(),
            "bounding_box": _boxed_image(normalized, bounds),
            "cropped_digit": cropped.copy(),
            "resized_and_centered": canvas.copy(),
            "final_28x28": centered.copy(),
        }
    return PreprocessingResult(tensor=tensor, stages=stages, bounding_box=bounds)


def preprocess_image(image: Any, include_stages: bool = False) -> np.ndarray | PreprocessingResult:
    """Preprocess a PIL image, NumPy image, or PNG/JPEG bytes for inference."""

    result = _prepare(_to_grayscale(image), include_stages)
    return result if include_stages else result.tensor


def preprocess_to_tensor(image: Any) -> np.ndarray:
    """Return only the normalized tensor with shape ``(1, 28, 28, 1)``."""

    result = preprocess_image(image, include_stages=False)
    assert isinstance(result, np.ndarray)
    return result
