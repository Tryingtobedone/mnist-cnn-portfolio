"""Drawing-canvas input component."""

from typing import Any

import streamlit as st
from streamlit_drawable_canvas import st_canvas


def render_drawing_canvas() -> Any:
    """Render a black canvas with white handwriting and return RGBA pixels."""

    width = st.slider("Stroke width", min_value=4, max_value=28, value=14, step=2)
    canvas_version = st.session_state.get("canvas_version", 0)
    canvas = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=width,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        display_toolbar=True,
        key=f"mnist-canvas-{canvas_version}",
    )
    if st.button("Clear drawing", key="clear-canvas"):
        st.session_state["canvas_version"] = canvas_version + 1
        st.rerun()
    return None if canvas.image_data is None else canvas.image_data
