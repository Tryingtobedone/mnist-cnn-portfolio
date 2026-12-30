from mnist_cnn.config import ExperimentConfig
from mnist_cnn.training import checkpoint_callback


def test_checkpoint_callback_configuration(tmp_path):
    config = ExperimentConfig(artifacts_dir=tmp_path)
    callback = checkpoint_callback(config, "cnn", has_validation_data=True)
    assert callback.monitor == "val_accuracy"
    assert callback.save_best_only is True
    assert str(callback.filepath).endswith("cnn.keras")
