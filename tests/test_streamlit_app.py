import pytest

pytest.importorskip("streamlit")
pytest.importorskip("streamlit_drawable_canvas")

from streamlit.testing.v1 import AppTest

APP_PATH = "app/streamlit_app.py"


def test_streamlit_app_renders_drawing_and_upload_controls():
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    assert len(app.title) == 1
    assert any(button.label == "Recognize Digit" for button in app.button)

    app.radio[0].set_value("Upload an image").run()
    assert len(app.get("file_uploader")) == 1
    assert any(button.label == "Recognize Digit" for button in app.button)
