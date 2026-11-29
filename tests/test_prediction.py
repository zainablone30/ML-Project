import subprocess
import sys

import pandas as pd
import pytest

from src.config import BIOMARKERS, ROOT
from src.predict import (input_warnings, load_metadata, predict_dataframe, predict_record,
                         validate_input)


def test_valid_record_predicts_with_probabilities(good_record):
    r = predict_record(good_record)
    assert r["predicted_class"] in load_metadata()["classes"]
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-5
    assert 0 < r["confidence"] <= 1


def test_prediction_is_deterministic(good_record):
    assert predict_record(good_record) == predict_record(good_record)


def test_missing_field_rejected(good_record):
    bad = dict(good_record)
    bad.pop("IRF")
    with pytest.raises(ValueError, match="IRF"):
        validate_input(bad)


def test_empty_string_rejected(good_record):
    bad = dict(good_record, Gender="")
    with pytest.raises(ValueError, match="Gender"):
        validate_input(bad)


def test_invalid_category_rejected(good_record):
    with pytest.raises(ValueError, match="Eye"):
        validate_input(dict(good_record, Eye="Middle"))


def test_negative_biomarker_rejected(good_record):
    with pytest.raises(ValueError, match="SRF"):
        validate_input(dict(good_record, SRF=-5))


def test_non_numeric_rejected(good_record):
    with pytest.raises(ValueError, match="RPE"):
        validate_input(dict(good_record, RPE="abc"))


def test_implausible_huge_value_rejected(good_record):
    with pytest.raises(ValueError, match="Neurosensory"):
        validate_input(dict(good_record, Neurosensory=1e12))


def test_multiple_errors_reported_together(good_record):
    bad = dict(good_record, Eye="X", SRF=-1)
    bad.pop("RPE")
    with pytest.raises(ValueError) as e:
        validate_input(bad)
    assert str(e.value).count("\n") >= 2


def test_all_zero_biomarkers_rejected(good_record):
    zeros = {b: 0 for b in BIOMARKERS}
    with pytest.raises(ValueError, match="zero"):
        validate_input(dict(good_record, **zeros))


def test_unusual_value_gives_warning_not_error(good_record):
    schema = load_metadata()["input_schema"]
    assert input_warnings(good_record, schema) == []
    unusual = dict(good_record, SHRM=schema["SHRM"]["q995"] * 1.2)
    validate_input(unusual)
    assert any("SHRM" in note for note in input_warnings(unusual, schema))


def test_batch_prediction_flags_invalid_rows(good_record):
    rows = pd.DataFrame([good_record, dict(good_record, SRF=-1), good_record])
    out = predict_dataframe(rows)
    assert out["predicted_grouped_VA"].notna().tolist() == [True, False, True]
    assert "SRF" in out["error"].iloc[1]
    assert out["predicted_grouped_VA"].iloc[0] == predict_record(good_record)["predicted_class"]


def test_cli_predict_sample_runs():
    out = subprocess.run([sys.executable, "predict.py", "--sample", "0"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "Predicted grouped_VA" in out.stdout


def test_cli_predict_invalid_input_returns_error():
    out = subprocess.run([sys.executable, "predict.py", "--json", '{"Eye": "Left"}'], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 2
    assert "INVALID INPUT" in out.stderr
