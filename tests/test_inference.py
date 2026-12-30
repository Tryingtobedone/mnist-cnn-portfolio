import numpy as np

from mnist_cnn import inference


class DummyModel:
    def predict(self, images, verbose=0):
        assert images.shape == (2, 28, 28, 1)
        probabilities = np.zeros((2, 10), dtype=np.float32)
        probabilities[0, 3] = 1.0
        probabilities[1, 7] = 1.0
        return probabilities


def test_predict_returns_labels_and_probabilities(monkeypatch):
    monkeypatch.setattr(inference, "load_checkpoint", lambda _: DummyModel())
    labels, probabilities = inference.predict("unused.keras", np.zeros((2, 28, 28), dtype=np.uint8))
    np.testing.assert_array_equal(labels, [3, 7])
    assert probabilities.shape == (2, 10)
