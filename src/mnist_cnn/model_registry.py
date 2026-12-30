"""Lazy, validated access to the trained MNIST checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .training import load_checkpoint


class ModelRegistryError(RuntimeError):
    """Raised when a registered checkpoint is unavailable or incompatible."""


MODEL_DISPLAY_NAMES = {
    "fc": "Fully Connected Network",
    "cnn": "Baseline CNN",
    "challenge": "Challenge CNN",
}


class ModelRegistry:
    """Load each approved checkpoint once and validate its inference contract."""

    def __init__(
        self,
        checkpoint_dir: str | Path = "artifacts/checkpoints",
        metadata_path: str | Path | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.metadata_path = (
            Path(metadata_path) if metadata_path else self.checkpoint_dir / "metadata.json"
        )
        self._models = {}
        self._metadata = self._read_metadata()

    def _read_metadata(self) -> dict:
        if not self.metadata_path.is_file():
            raise ModelRegistryError(f"model metadata was not found: {self.metadata_path}")
        try:
            return json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelRegistryError(
                f"model metadata could not be read: {self.metadata_path}"
            ) from exc

    def _record(self, model_id: str) -> dict:
        if model_id not in MODEL_DISPLAY_NAMES:
            valid = ", ".join(MODEL_DISPLAY_NAMES)
            raise ModelRegistryError(f"unknown model '{model_id}'; choose one of: {valid}")
        for record in self._metadata.get("models", []):
            if record.get("model_id") == model_id:
                return record
        raise ModelRegistryError(f"model metadata is missing a record for '{model_id}'")

    @staticmethod
    def _validate_model(model, record: dict, model_id: str) -> None:
        expected_input = (1, 28, 28, 1)
        if tuple(model.input_shape) != (None, *expected_input[1:]):
            raise ModelRegistryError(
                f"checkpoint '{model_id}' has input shape {model.input_shape}, "
                "expected (None, 28, 28, 1)"
            )
        if tuple(model.output_shape) != (None, 10):
            raise ModelRegistryError(
                f"checkpoint '{model_id}' has output shape {model.output_shape}, "
                "expected (None, 10)"
            )
        expected_parameters = record.get("parameter_count")
        if model.count_params() != expected_parameters:
            raise ModelRegistryError(
                f"checkpoint '{model_id}' has {model.count_params()} parameters, "
                f"expected {expected_parameters}"
            )
        try:
            probabilities = model.predict(np.zeros(expected_input, dtype=np.float32), verbose=0)
        except Exception as exc:  # TensorFlow errors vary by backend/version.
            raise ModelRegistryError(
                f"checkpoint '{model_id}' failed a validation prediction"
            ) from exc
        if probabilities.shape != (1, 10) or not np.isfinite(probabilities).all():
            raise ModelRegistryError(
                f"checkpoint '{model_id}' returned an invalid probability tensor"
            )
        if np.any((probabilities < 0) | (probabilities > 1)) or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-5
        ):
            raise ModelRegistryError(
                f"checkpoint '{model_id}' violates the ten-class probability contract"
            )

    def get_model(self, model_id: str):
        """Return a validated cached model; never build a replacement model."""

        if model_id in self._models:
            return self._models[model_id]
        record = self._record(model_id)
        checkpoint = self.checkpoint_dir / record.get("checkpoint_filename", "")
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise ModelRegistryError(
                f"trained checkpoint for '{model_id}' was not found: {checkpoint}"
            )
        try:
            model = load_checkpoint(checkpoint)
        except Exception as exc:  # Present a stable user-facing error across Keras versions.
            raise ModelRegistryError(
                f"trained checkpoint for '{model_id}' could not be loaded"
            ) from exc
        self._validate_model(model, record, model_id)
        self._models[model_id] = model
        return model

    def get_models(self, model_ids: list[str] | tuple[str, ...] | None = None) -> dict:
        """Return all registered models or the requested subset in input order."""

        selected = tuple(MODEL_DISPLAY_NAMES) if model_ids is None else tuple(model_ids)
        return {model_id: self.get_model(model_id) for model_id in selected}

    def display_name(self, model_id: str) -> str:
        self._record(model_id)
        return MODEL_DISPLAY_NAMES[model_id]
