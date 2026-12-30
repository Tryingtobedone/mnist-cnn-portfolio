"""Model-independent prediction orchestration for MNIST Lab."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from .image_processing import preprocess_to_tensor
from .model_registry import ModelRegistry


class PredictionError(RuntimeError):
    """Raised when preprocessing or a model prediction cannot be completed."""


@dataclass(frozen=True)
class ModelPrediction:
    model_id: str
    display_name: str
    predicted_digit: int
    confidence: float
    probabilities: np.ndarray
    inference_ms: float

    def as_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "predicted_digit": self.predicted_digit,
            "confidence": self.confidence,
            "probabilities": self.probabilities.tolist(),
            "inference_ms": self.inference_ms,
        }


@dataclass(frozen=True)
class PredictionComparison:
    predictions: tuple[ModelPrediction, ...]

    def as_dict(self) -> dict:
        return {prediction.model_id: prediction.as_dict() for prediction in self.predictions}


class PredictionService:
    """Preprocess one input and compare predictions across selected models."""

    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self.registry = registry or ModelRegistry()

    @staticmethod
    def _validate_probabilities(probabilities: Any, model_id: str) -> np.ndarray:
        array = np.asarray(probabilities, dtype=np.float32)
        if array.shape != (1, 10):
            raise PredictionError(
                f"model '{model_id}' returned shape {array.shape}, expected (1, 10)"
            )
        if not np.isfinite(array).all():
            raise PredictionError(f"model '{model_id}' returned non-finite probabilities")
        if np.any((array < 0) | (array > 1)):
            raise PredictionError(f"model '{model_id}' returned probabilities outside [0, 1]")
        if not np.allclose(array.sum(axis=1), 1.0, atol=1e-5):
            raise PredictionError(f"model '{model_id}' returned probabilities that do not sum to 1")
        return array

    def predict_one(
        self,
        image: Any,
        model_ids: list[str] | tuple[str, ...] | None = None,
    ) -> PredictionComparison:
        """Return side-by-side predictions for one image.

        ``confidence`` is the predicted class's Softmax probability, not a
        guarantee that the predicted digit is correct.
        """

        try:
            tensor = _as_model_tensor(image)
        except Exception as exc:
            if isinstance(exc, PredictionError):
                raise
            raise PredictionError(f"image preprocessing failed: {exc}") from exc
        predictions = []
        for model_id, model in self.registry.get_models(model_ids).items():
            started = perf_counter()
            try:
                probabilities = self._validate_probabilities(
                    model.predict(tensor, verbose=0), model_id
                )
            except Exception as exc:
                if isinstance(exc, PredictionError):
                    raise
                raise PredictionError(f"prediction failed for model '{model_id}'") from exc
            elapsed_ms = (perf_counter() - started) * 1000.0
            predicted_digit = int(np.argmax(probabilities[0]))
            predictions.append(
                ModelPrediction(
                    model_id=model_id,
                    display_name=self.registry.display_name(model_id),
                    predicted_digit=predicted_digit,
                    confidence=float(probabilities[0, predicted_digit]),
                    probabilities=probabilities[0].copy(),
                    inference_ms=elapsed_ms,
                )
            )
        return PredictionComparison(predictions=tuple(predictions))


def _as_model_tensor(image: Any) -> np.ndarray:
    if isinstance(image, np.ndarray) and image.shape == (1, 28, 28, 1):
        if (
            image.dtype.kind == "f"
            and np.isfinite(image).all()
            and np.all((image >= 0) & (image <= 1))
        ):
            return image.astype(np.float32, copy=False)
    return preprocess_to_tensor(image)


def predict_one(
    image: Any,
    model_ids: list[str] | tuple[str, ...] | None = None,
    registry: ModelRegistry | None = None,
) -> PredictionComparison:
    """Convenience wrapper around :class:`PredictionService`."""

    return PredictionService(registry).predict_one(image, model_ids=model_ids)
