import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import (BEST_MODEL_PATH, CLASS_ORDER, METADATA_PATH, PREPROCESSOR_PATH,
                        RAW_FEATURES, RESULTS_DIR, TARGET, TEST_CSV)
from src.cross_validation import corrected_p_value
from src.estimators import OrdinalClassifier
from src.evaluate import compute_metrics
from src.preprocessing import build_pipeline, encode_target, grouped_split
from src.predict import CATBOOST_FEATURES, prepare_longitudinal_features


def test_checkpoint_files_exist():
    for p in (BEST_MODEL_PATH, METADATA_PATH, PREPROCESSOR_PATH):
        assert p.exists() and p.stat().st_size > 0


def test_checkpoint_loads_independently_and_predicts():
    model = joblib.load(BEST_MODEL_PATH)
    test = prepare_longitudinal_features(pd.read_csv(TEST_CSV).head(500))
    proba = model.predict_proba(test[CATBOOST_FEATURES].fillna(0))
    assert proba.shape == (500, len(CLASS_ORDER))
    assert np.allclose(proba.sum(1), 1.0, atol=1e-5)
    assert np.array_equal(model.predict(test[CATBOOST_FEATURES].fillna(0)).ravel(), proba.argmax(1))


def test_saved_preprocessor_transforms_raw_features():
    prep = joblib.load(PREPROCESSOR_PATH)
    test = pd.read_csv(TEST_CSV).head(200)[RAW_FEATURES]
    transformed = np.asarray(prep.transform(test), dtype=float)
    assert transformed.shape[0] == len(test)
    assert np.isfinite(transformed).all()


def test_metadata_is_consistent_with_checkpoint_on_test_set():
    meta = json.load(open(METADATA_PATH))
    assert meta["classes"] == CLASS_ORDER
    assert meta["raw_input_features"] == RAW_FEATURES
    model = joblib.load(BEST_MODEL_PATH)
    test = prepare_longitudinal_features(pd.read_csv(TEST_CSV))
    y = encode_target(test[TARGET])
    proba = model.predict_proba(test[CATBOOST_FEATURES].fillna(0))
    m = compute_metrics(y, proba.argmax(1), proba)
    assert abs(m["f1_macro"] - meta["test_metrics"]["f1_macro"]) < 1e-6
    assert abs(m["accuracy"] - meta["test_metrics"]["accuracy"]) < 1e-6


def test_model_beats_majority_baseline_on_macro_f1():
    meta = json.load(open(METADATA_PATH))
    # majority-class predictor has macro-F1 ~ 0.16 on this 4-class data
    assert meta["test_metrics"]["f1_macro"] > 0.30


def test_pipeline_trains_end_to_end_on_small_sample(clean):
    tr, te = grouped_split(clean)
    tr, te = tr.sample(1500, random_state=0), te.sample(500, random_state=0)
    pipe = build_pipeline(LogisticRegression(max_iter=200, class_weight="balanced"))
    pipe.fit(tr[RAW_FEATURES], encode_target(tr[TARGET]))
    pred = pipe.predict(te[RAW_FEATURES])
    assert set(pred) <= {0, 1, 2, 3}
    m = compute_metrics(encode_target(te[TARGET]), pred, pipe.predict_proba(te[RAW_FEATURES]))
    assert 0 <= m["f1_macro"] <= 1


def test_ordinal_classifier_gives_valid_probabilities():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(400, 3))
    y = np.digitize(X[:, 0] + rng.normal(scale=0.5, size=400), [-0.8, 0.0, 0.8])
    model = OrdinalClassifier(LogisticRegression()).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (400, 4)
    assert (proba >= 0).all() and np.allclose(proba.sum(1), 1)
    assert np.array_equal(model.predict(X), proba.argmax(1))
    assert (model.predict(X) == y).mean() > 0.4


def test_corrected_t_test_is_more_cautious_for_noisy_differences():
    clear = np.array([0.050, 0.051, 0.049, 0.050, 0.052] * 3)
    noisy = np.array([0.02, -0.02, 0.01, -0.01, 0.005] * 3)
    assert corrected_p_value(clear, 5) < 0.001 < 0.5 < corrected_p_value(noisy, 5)


def test_selected_model_has_best_cross_validated_score():
    summary = pd.read_csv(RESULTS_DIR / "cv_summary.csv", index_col="model")
    selected = json.load(open(METADATA_PATH))["model_name"]
    assert "Majority Baseline" in summary.index
    assert summary.loc[selected, "f1_macro"] >= summary["f1_macro"].max() - 0.002

