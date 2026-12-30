from pathlib import Path

import numpy as np
import pytest

from mnist_cnn.model_registry import ModelRegistry
from mnist_cnn.prediction_service import PredictionError, PredictionService

CHECKPOINT_DIR = Path(__file__).parents[1] / "artifacts" / "checkpoints"


def real_service_or_skip():
    if not (CHECKPOINT_DIR / "metadata.json").exists():
        pytest.skip("trained checkpoints are not present")
    return PredictionService(ModelRegistry(CHECKPOINT_DIR))


def sample_tensor():
    image = np.zeros((1, 28, 28, 1), dtype=np.float32)
    image[0, 8:20, 12:16, 0] = 1.0
    return image


def test_predict_one_returns_all_models_and_serializable_results():
    service = real_service_or_skip()
    comparison = service.predict_one(sample_tensor())
    assert [item.model_id for item in comparison.predictions] == ["fc", "cnn", "challenge"]
    for item in comparison.predictions:
        assert 0 <= item.predicted_digit <= 9
        assert item.probabilities.shape == (10,)
        assert np.isclose(item.confidence, item.probabilities[item.predicted_digit])
        assert np.isclose(item.probabilities.sum(), 1.0, atol=1e-5)
        assert item.inference_ms >= 0
    assert set(comparison.as_dict()) == {"fc", "cnn", "challenge"}


def test_predict_one_supports_selected_model():
    service = real_service_or_skip()
    comparison = service.predict_one(sample_tensor(), model_ids=["cnn"])
    assert len(comparison.predictions) == 1
    assert comparison.predictions[0].model_id == "cnn"


class InvalidModel:
    def predict(self, images, verbose=0):
        return np.zeros((1, 10), dtype=np.float32)


class InvalidRegistry:
    def get_models(self, model_ids=None):
        return {"bad": InvalidModel()}

    def display_name(self, model_id):
        return "Invalid model"


def test_invalid_model_output_identifies_the_model():
    service = PredictionService(InvalidRegistry())
    with pytest.raises(PredictionError, match="model 'bad'.*sum"):
        service.predict_one(sample_tensor())
