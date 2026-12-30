"""Session-only prediction history component."""

import streamlit as st


def initialize_history() -> None:
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []


def add_history_entry(entry: dict) -> None:
    initialize_history()
    st.session_state["prediction_history"].insert(0, entry)


def render_history() -> None:
    """Render recent results and allow the current session to be cleared."""

    initialize_history()
    with st.expander("Prediction history", expanded=False):
        if not st.session_state["prediction_history"]:
            st.caption("No predictions yet. Your results will appear here for this session only.")
            return
        if st.button("Clear history", key="clear-history"):
            st.session_state["prediction_history"] = []
            st.rerun()
        for index, entry in enumerate(st.session_state["prediction_history"]):
            st.markdown(f"**{entry['timestamp']}** · {entry['source']}")
            if entry.get("preview") is not None:
                st.image(entry["preview"], width=96)
            result_text = " · ".join(
                f"{item['model_id']}: {item['predicted_digit']} ({item['confidence']:.1%})"
                for item in entry["predictions"].values()
            )
            st.caption(result_text)
            if index < len(st.session_state["prediction_history"]) - 1:
                st.divider()
