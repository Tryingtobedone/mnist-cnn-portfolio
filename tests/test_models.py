import numpy as np
import pytest

from mnist_cnn.models import build_challenge_model, build_cnn_model, build_fc_model, build_model


def test_fc_shape_and_parameter_count():
    model = build_fc_model()
    assert model.output_shape == (None, 10)
    assert model.count_params() == 101770


def test_cnn_shape_and_parameter_count():
    model = build_cnn_model()
    assert model.output_shape == (None, 10)
    assert model.count_params() == 124670


@pytest.mark.parametrize("name", ["fc", "cnn", "challenge"])
def test_model_dispatch_and_forward_shape(name):
    model = build_model(name)
    output = model(np.zeros((2, 28, 28, 1), dtype=np.float32))
    assert output.shape == (2, 10)
    np.testing.assert_allclose(np.sum(output.numpy(), axis=1), [1.0, 1.0], atol=1e-6)


def test_invalid_model_name_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("unknown")


def test_challenge_model_has_notebook_architecture():
    model = build_challenge_model(dropout_rate=0.3)
    assert model.name == "challenge_cnn"
    assert sum(layer.__class__.__name__ == "Conv2D" for layer in model.layers) == 3
    assert any(layer.__class__.__name__ == "Dropout" for layer in model.layers)
