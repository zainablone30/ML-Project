"""GUI tests using Streamlit's headless AppTest runner."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT

APP = str(ROOT / "gui" / "app.py")


def _run():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def _predict_button(at):
    return [b for b in at.button if "Predict Visual Acuity Group" in b.label][0]


def test_gui_starts_without_exception():
    at = _run()
    assert not at.exception
    assert any("Retinal Visual Acuity Prediction System" in m.value for m in at.markdown)


def test_gui_has_all_input_fields():
    at = _run()
    assert len(at.number_input) == 9      # days + 8 biomarkers
    assert len(at.selectbox) >= 5         # 5 categorical inputs (+ sidebar example picker)


def test_gui_valid_input_returns_prediction():
    at = _run()
    _predict_button(at).click()
    at.run()
    assert not at.exception
    assert not at.error
    assert any("Predicted Visual Acuity Group" in m.value for m in at.markdown)


def test_gui_rejects_invalid_input():
    at = _run()
    # force an out-of-range value that Streamlit's own min_value would not block
    at.number_input(key="in_DaysSinceBaseline").set_value(10**9)
    _predict_button(at).click()
    at.run()
    assert len(at.error) == 1
    assert "DaysSinceBaseline" in at.error[0].value
