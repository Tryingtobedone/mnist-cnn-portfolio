import numpy as np

from mnist_cnn.models import build_cnn_model
from mnist_cnn.training import load_checkpoint


def test_checkpoint_round_trip(tmp_path):
    model = build_cnn_model()
    checkpoint = tmp_path / "model.keras"
    model.save(checkpoint)
    restored = load_checkpoint(checkpoint)
    sample = np.zeros((1, 28, 28, 1), dtype=np.float32)
    np.testing.assert_allclose(model(sample), restored(sample), rtol=1e-5, atol=1e-6)
