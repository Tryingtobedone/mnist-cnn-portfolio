
from pathlib import Path
import json

import pytest

from mnist_cnn.model_registry import ModelRegistry, ModelRegistryError

CHECKPOINT_DIR = Path(__file__).parents[1] / "artifacts" / "checkpoints"


def registry_or_skip():
    if not (CHECKPOINT_DIR / "metadata.json").exists():
        pytest.skip("trained checkpoints are not present")
    return ModelRegistry(CHECKPOINT_DIR)


def test_registry_loads_all_real_checkpoints_once():
    registry = registry_or_skip()
    models = registry.get_models()
    assert set(models) == {"fc", "cnn", "challenge"}
    assert registry.get_model("fc") is models["fc"]
    assert registry.display_name("cnn") == "Baseline CNN"


def test_registry_loads_selected_model():
    registry = registry_or_skip()
    models = registry.get_models(["challenge"])
    assert list(models) == ["challenge"]
    assert models["challenge"].count_params() == 93322


def test_registry_missing_checkpoint_is_clear(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({
            "models": [
                {
                    "model_id": "fc",
                    "checkpoint_filename": "fc.keras",
                    "parameter_count": 101770,
                }
            ]
        }),
        encoding="utf-8",
    )

    registry = ModelRegistry(tmp_path, metadata_path)

    with pytest.raises(ModelRegistryError, match="checkpoint.*fc.*not found"):
        registry.get_model("fc")


def test_registry_rejects_unknown_model():
    registry = registry_or_skip()
    with pytest.raises(ModelRegistryError, match="unknown model"):
        registry.get_model("unknown")
