import pytest

from mnist_cnn.config import ExperimentConfig


def test_config_defaults_preserve_academic_protocol():
    config = ExperimentConfig()
    assert config.batch_size == 64
    assert config.epochs == 5
    assert config.learning_rate == 1e-3
    assert config.validation_split == 0.0


def test_config_rejects_bad_validation_split():
    with pytest.raises(ValueError):
        ExperimentConfig(validation_split=1.0)
