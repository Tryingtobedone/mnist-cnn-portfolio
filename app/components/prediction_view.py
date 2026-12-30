"""Prediction comparison and probability chart components."""

import pandas as pd
import streamlit as st

from mnist_cnn.prediction_service import PredictionComparison


def render_prediction_comparison(comparison: PredictionComparison) -> None:
    """Render model cards, agreement state, and ten-class distributions."""

    predictions = comparison.predictions
    digits = {item.predicted_digit for item in predictions}
    if len(digits) == 1:
        st.success(f"All {len(predictions)} models agree: digit {next(iter(digits))}.")
    else:
        formatted = ", ".join(
            f"{item.display_name}: {item.predicted_digit}" for item in predictions
        )
        st.warning(f"The models disagree. {formatted}")

    columns = st.columns(len(predictions))
    for column, result in zip(columns, predictions):
        with column:
            st.markdown(f"#### {result.display_name}")
            st.metric("Predicted digit", result.predicted_digit)
            st.metric("Confidence", f"{result.confidence:.2%}")
            st.caption(f"Inference: {result.inference_ms:.2f} ms")

    st.subheader("Probability distributions")
    chart_columns = st.columns(len(predictions))
    for column, result in zip(chart_columns, predictions):
        with column:
            probabilities = pd.DataFrame(
                {"Digit": list(range(10)), "Probability": result.probabilities}
            ).set_index("Digit")
            st.markdown(f"**{result.display_name}**")
            st.bar_chart(probabilities, y="Probability", height=250)
    st.caption("Confidence is the predicted class probability, not a guarantee of correctness.")
