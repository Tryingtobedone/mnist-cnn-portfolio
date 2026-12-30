"""Preprocessing-stage visualization."""

import streamlit as st

from mnist_cnn.image_processing import PreprocessingResult

STAGE_LABELS = {
    "original": "Original image",
    "grayscale": "Grayscale",
    "polarity_normalized": "Polarity normalized",
    "bounding_box": "Detected bounding box",
    "cropped_digit": "Cropped digit",
    "resized_and_centered": "Resized and centered",
    "final_28x28": "Final 28×28 model input",
}

STAGE_EXPLANATIONS = {
    "original": "The submitted image represented as grayscale intensity.",
    "grayscale": "Color channels have been reduced to one intensity channel.",
    "polarity_normalized": "The digit is white and the background is black.",
    "bounding_box": "The detected digit region, including a small safety margin.",
    "cropped_digit": "Margins outside the detected digit have been removed.",
    "resized_and_centered": "The digit is scaled without changing its aspect ratio.",
    "final_28x28": "The exact normalized tensor passed to all three models.",
}


def render_preprocessing(result: PreprocessingResult) -> None:
    """Render actual preprocessing arrays returned by the backend."""

    with st.expander("How the image is processed", expanded=False):
        for key, image in result.stages.items():
            label = STAGE_LABELS.get(key, key.replace("_", " ").title())
            st.markdown(f"**{label}** — {STAGE_EXPLANATIONS.get(key, '')}")
            st.image(image, clamp=True, channels="GRAY", use_container_width=True)
