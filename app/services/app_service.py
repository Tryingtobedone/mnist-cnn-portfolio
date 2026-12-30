"""Cached application services that bridge Streamlit and the backend package."""

from pathlib import Path

import streamlit as st

from mnist_cnn.model_registry import ModelRegistry
from mnist_cnn.prediction_service import PredictionService

PROJECT_ROOT = Path(__file__).parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"


@st.cache_resource(show_spinner="Loading trained MNIST models...")
def get_prediction_service() -> PredictionService:
    """Create one cached service per Streamlit process."""

    return PredictionService(ModelRegistry(CHECKPOINT_DIR))


def load_metadata() -> dict:
    """Read the generated model manifest for the information panel."""

    import json

    path = CHECKPOINT_DIR / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))
