"""MNIST Lab — Interactive Handwritten Digit Recognition."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.drawing_canvas import render_drawing_canvas  # noqa: E402
from app.components.history_view import add_history_entry, initialize_history, render_history  # noqa: E402
from app.components.neural_visualization import render_neural_visualization  # noqa: E402
from app.components.prediction_view import render_prediction_comparison  # noqa: E402
from app.components.preprocessing_view import render_preprocessing  # noqa: E402
from app.services.app_service import get_prediction_service, load_metadata  # noqa: E402
from mnist_cnn.image_processing import ImageProcessingError, preprocess_image  # noqa: E402
from mnist_cnn.prediction_service import PredictionError  # noqa: E402

st.set_page_config(
    page_title="MNIST Lab", page_icon="✦", layout="wide", initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e5eef8; }
    [data-testid="stSidebar"] { background: #111b2d; }
    [data-testid="stMetric"] { background: #111b2d; border: 1px solid #243a5a;
        border-radius: 12px; padding: 12px; }
    .block-container { max-width: 1180px; padding-top: 2.5rem; }
    h1, h2, h3 { color: #e5eef8; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_model_info() -> None:
    try:
        records = load_metadata()["models"]
    except (OSError, KeyError, ValueError) as exc:
        st.error(f"Model information is unavailable: {exc}")
        return
    with st.expander("Model information", expanded=False):
        for record in records:
            reproduced = record.get("reproduced_metrics", {})
            st.markdown(f"**{record['display_name']}** (`{record['model_id']}`)")
            st.caption(record["architecture_description"])
            col1, col2, col3 = st.columns(3)
            col1.metric("Parameters", f"{record['parameter_count']:,}")
            col2.metric("MNIST test accuracy", f"{reproduced.get('test_accuracy', 0):.2%}")
            col3.metric("Checkpoint", record["checkpoint_verification_status"])


def _input_section() -> tuple[str, object | None, object | None]:
    mode = st.radio("Input method", ["Draw a digit", "Upload an image"], horizontal=True)
    if mode == "Draw a digit":
        st.caption("Write one digit using white strokes on the black canvas.")
        canvas_image = render_drawing_canvas()
        return "Drawing canvas", canvas_image, canvas_image
    uploaded = st.file_uploader("Upload a PNG or JPEG image", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        st.info("Choose a PNG or JPEG file to continue.")
        return "Image upload", None, None
    raw = uploaded.getvalue()
    st.image(raw, caption=uploaded.name, use_container_width=True)
    return "Image upload", raw, raw


def _run_recognition(source: str, image: object, preview: object | None) -> None:
    try:
        preprocessing = preprocess_image(image, include_stages=True)
        comparison = get_prediction_service().predict_one(preprocessing.tensor)
    except (ImageProcessingError, PredictionError, RuntimeError, OSError) as exc:
        st.error(f"Recognition could not be completed: {exc}")
        return
    st.session_state["latest_preprocessing"] = preprocessing
    st.session_state["latest_comparison"] = comparison
    add_history_entry(
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "source": source,
            "preview": preview,
            "predictions": comparison.as_dict(),
        }
    )


def main() -> None:
    initialize_history()
    st.title("MNIST Lab")
    st.subheader("Explore how neural networks recognize handwritten digits.")
    st.write(
        "Draw or upload one digit, then compare three neural network architectures "
        "trained on the MNIST benchmark."
    )

    source, image, preview = _input_section()
    if st.button("Recognize Digit", type="primary", use_container_width=True):
        if image is None:
            st.error("Provide a drawing or upload an image before recognizing a digit.")
        else:
            _run_recognition(source, image, preview)

    if "latest_comparison" in st.session_state:
        st.divider()
        st.header("Prediction comparison")
        render_prediction_comparison(st.session_state["latest_comparison"])

        render_preprocessing(st.session_state["latest_preprocessing"])

        st.divider()
        render_neural_visualization(
            tensor=st.session_state["latest_preprocessing"].tensor,
            prediction_service=get_prediction_service(),
        )

    _render_model_info()
    render_history()
    st.caption(
        "Results are session-only. MNIST test accuracy is not a guarantee "
        "for arbitrary user drawings."
    )


if __name__ == "__main__":
    main()
