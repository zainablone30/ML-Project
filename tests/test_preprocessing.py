import numpy as np
import pandas as pd
import pytest

from src.config import (BIOMARKERS, CLASS_ORDER, ID_COL, RAW_FEATURES, TARGET, ORIGINAL_CSV)
from src.data_loader import validate_schema
from src.feature_engineering import BiomarkerFeatureEngineer
from src.preprocessing import (build_preprocessor, clean_dataset, encode_target, grouped_split)


def test_dataset_loads_and_has_target(raw):
    assert ORIGINAL_CSV.exists()
    assert raw.shape == (169716, 16)
    assert TARGET in raw.columns
    validate_schema(raw)


def test_validate_schema_rejects_missing_column(raw):
    with pytest.raises(ValueError):
        validate_schema(raw.drop(columns=["RPE"]))


def test_clean_dataset_removes_missing_target_and_duplicates(raw, clean):
    assert clean[TARGET].notna().all()
    assert not clean[BIOMARKERS].isna().all(axis=1).any()
    assert not clean.duplicated().any()
    assert set(clean[TARGET].unique()) == set(CLASS_ORDER)
    assert (clean[BIOMARKERS] >= 0).all().all()


def test_encode_target_order():
    y = encode_target(pd.Series(CLASS_ORDER))
    assert list(y) == [0, 1, 2, 3]


def test_grouped_split_has_no_eye_leakage(clean):
    tr, te = grouped_split(clean)
    assert set(tr[ID_COL]).isdisjoint(set(te[ID_COL]))
    assert len(tr) + len(te) == len(clean)
    # stratification keeps class proportions nearly identical
    p_tr = tr[TARGET].value_counts(normalize=True)
    p_te = te[TARGET].value_counts(normalize=True)
    assert (p_tr - p_te).abs().max() < 0.03


def test_preprocessor_handles_missing_values_and_no_nans(clean):
    tr, te = grouped_split(clean)
    sample = te[RAW_FEATURES].head(200).copy()
    sample.iloc[0, sample.columns.get_loc("IRF")] = np.nan
    sample.iloc[1, sample.columns.get_loc("Gender")] = np.nan
    sample.iloc[2, sample.columns.get_loc("grouped_age")] = np.nan
    prep = build_preprocessor().fit(tr[RAW_FEATURES].head(5000))
    X = np.asarray(prep.transform(sample), dtype=float)
    assert not np.isnan(X).any()


def test_scaler_is_fitted_on_training_data_only(clean):
    tr, te = grouped_split(clean)
    tr, te = tr.head(5000), te.head(5000)
    prep = build_preprocessor().fit(tr[RAW_FEATURES])
    scaler = prep.named_steps["columns"].named_transformers_["num"].named_steps["scaler"]
    eng_tr = BiomarkerFeatureEngineer().transform(tr[RAW_FEATURES])
    eng_te = BiomarkerFeatureEngineer().transform(te[RAW_FEATURES])
    assert np.isclose(scaler.mean_[1], eng_tr["log_Neurosensory"].mean())
    assert not np.isclose(scaler.mean_[1], eng_te["log_Neurosensory"].mean(), atol=1e-12)


def test_unseen_category_is_ignored(clean):
    tr, _ = grouped_split(clean)
    prep = build_preprocessor().fit(tr[RAW_FEATURES].head(3000))
    row = tr[RAW_FEATURES].head(1).copy()
    row["grouped_ethnicity"] = "Martian"
    assert np.asarray(prep.transform(row), dtype=float).shape[0] == 1


def test_feature_engineering_values():
    row = pd.DataFrame([{"DaysSinceBaseline": 0, "Eye": "Left", "FirstTreatedEye": "Left",
                         "Gender": "Male", "grouped_ethnicity": "Asian", "grouped_age": "ge80",
                         "Neurosensory": 99.0, "RPE": 0.0, "IRF": 10.0, "SRF": 20.0, "SHRM": 0.0,
                         "Drusenoid_PED": 1.0, "Serous_PED": 2.0, "Fibrovascular_PED": 3.0}])
    out = BiomarkerFeatureEngineer().transform(row)
    assert np.isclose(out["log_total_fluid"][0], np.log1p(30))
    assert np.isclose(out["log_total_PED"][0], np.log1p(6))
    assert np.isclose(out["fluid_ratio"][0], 30 / 100)


def test_train_and_test_csv_are_disjoint_by_eye():
    from src.config import TRAIN_CSV, TEST_CSV
    tr, te = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    assert set(tr[ID_COL]).isdisjoint(set(te[ID_COL]))
    assert TARGET in tr.columns and TARGET in te.columns
