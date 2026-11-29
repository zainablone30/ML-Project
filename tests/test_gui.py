"""GUI tests using Streamlit's headless AppTest runner."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import BIOMARKERS, ROOT

APP = str(ROOT / "gui" / "app.py")
RESULT_MARK = "Model probabilities"


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def _click(at, label):
    [b for b in at.button if b.label == label][0].click()
    at.run()


def _predict(at):
    _click(at, "Predict Visual Acuity Group")


def _html(at):
    return " ".join(h.proto.body for h in at.get("html"))


def _messages(at, kind):
    return " ".join(m.value for m in getattr(at, kind))


def test_gui_starts_without_exception(app):
    assert not app.exception
    assert "Retinal Visual Acuity Prediction System" in _html(app)
    assert "No prediction yet" in _html(app)


def test_gui_has_all_input_fields(app):
    assert len(app.number_input) == 9      # days + 8 biomarkers
    for feature in ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity", "grouped_age"]:
        assert app.session_state[f"in_{feature}"]


def test_gui_valid_input_returns_prediction(app):
    _predict(app)
    assert not app.exception
    assert not app.error
    assert RESULT_MARK in _html(app)


def test_gui_rejects_invalid_input(app):
    # a value that Streamlit's own widget limits would not block
    app.number_input(key="in_DaysSinceBaseline").set_value(10**9)
    _predict(app)
    assert len(app.error) == 1
    assert "DaysSinceBaseline" in app.error[0].value


def test_gui_rejects_all_zero_biomarkers(app):
    for feature in BIOMARKERS:
        app.number_input(key=f"in_{feature}").set_value(0.0)
    _predict(app)
    assert "zero" in _messages(app, "error")
    assert RESULT_MARK not in _html(app)


def test_gui_hides_result_when_inputs_change(app):
    _predict(app)
    app.number_input(key="in_SHRM").set_value(2_000_000.0)
    app.run()
    assert RESULT_MARK not in _html(app)
    assert "Inputs changed" in _messages(app, "info")
    _predict(app)
    assert RESULT_MARK in _html(app)


def test_gui_recorded_group_only_for_unchanged_example(app):
    _click(app, "Load example")
    _predict(app)
    shown = _messages(app, "success") + _messages(app, "error")
    assert "Recorded group" in shown
    app.number_input(key="in_SHRM").set_value(2_000_000.0)
    app.run()
    _predict(app)
    shown = _messages(app, "success") + _messages(app, "error")
    assert "Recorded group" not in shown


def test_gui_reset_restores_defaults(app):
    default = app.session_state["in_SHRM"]
    _click(app, "Load example")
    _predict(app)
    _click(app, "Reset form")
    assert app.session_state["in_SHRM"] == default
    assert "No prediction yet" in _html(app)
