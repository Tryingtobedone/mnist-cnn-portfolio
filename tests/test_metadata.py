import json
from pathlib import Path

import numpy as np
import pytest

from mnist_cnn.training import load_checkpoint

REPO_ROOT = Path(__file__).parents[1]
MANIFEST_PATH = REPO_ROOT / "artifacts" / "checkpoints" / "metadata.json"
EXPECTED_PARAMETERS = {"fc": 101770, "cnn": 124670, "challenge": 93322}


def _manifest():
    if not MANIFEST_PATH.exists():
        pytest.skip("trained checkpoint manifest is not present")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_metadata_manifest_is_valid_and_unique():
    manifest = _manifest()
    records = manifest["models"]
    assert len(records) == 3
    assert len({record["model_id"] for record in records}) == len(records)
    assert len({record["checkpoint_filename"] for record in records}) == len(records)
    assert {record["model_id"] for record in records} == set(EXPECTED_PARAMETERS)


@pytest.mark.parametrize("model_id", ["fc", "cnn", "challenge"])
def test_checkpoint_matches_metadata_and_probability_contract(model_id):
    manifest = _manifest()
    record = next(item for item in manifest["models"] if item["model_id"] == model_id)
    checkpoint = MANIFEST_PATH.parent / record["checkpoint_filename"]
    model = load_checkpoint(checkpoint)
    assert model.count_params() == record["parameter_count"] == EXPECTED_PARAMETERS[model_id]

    probabilities = model.predict(np.zeros((1, 28, 28, 1), dtype=np.float32), verbose=0)
    assert probabilities.shape == (1, 10)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert 0 <= int(np.argmax(probabilities, axis=1)[0]) <= 9


def test_missing_checkpoint_raises_instead_of_constructing_random_model(tmp_path):
    with pytest.raises((FileNotFoundError, OSError, ValueError), match="File not found"):
        load_checkpoint(tmp_path / "missing.keras")
