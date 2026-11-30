"""End-to-end training pipeline (python -m src.train)."""
from __future__ import annotations
import argparse
import json
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.base import clone

from . import eda
from .cross_validation import run_cross_validation
from .config import (AGE_ORDER, BEST_MODEL_PATH, BIOMARKERS, CATEGORICAL, AGE_COL, CLASS_ORDER,
                     METADATA_PATH, MODELS_DIR, PREPROCESSOR_PATH, RAW_FEATURES, RESULTS_DIR,
                     TARGET, TEST_CSV, TIME_COL, TRAIN_CSV, VIS_DIR, ID_COL)
from .data_loader import load_raw, validate_schema
from .evaluate import (compute_metrics, plot_confusion_matrix, plot_feature_importance,
                       plot_model_comparison, plot_roc, report_text)
from .model_comparison import (CATBOOST_CAT_INDICES, CATBOOST_NAME, compare_models, model_zoo,
                               select_best, _stratified_rows)
from .predict import CATBOOST_FEATURES, prepare_longitudinal_features
from .preprocessing import clean_dataset, encode_target, grouped_split


def build_input_schema(train: pd.DataFrame) -> dict:
    """Input schema derived from the *training* data (used by predict.py and the GUI)."""
    schema = {}
    for f in RAW_FEATURES:
        if f in CATEGORICAL:
            allowed = sorted(train[f].dropna().unique().tolist())
            schema[f] = {"type": "categorical", "allowed": allowed,
                         "default": train[f].mode().iloc[0]}
        elif f == AGE_COL:
            schema[f] = {"type": "categorical", "allowed": AGE_ORDER,
                         "default": train[f].mode().iloc[0]}
        else:
            s = train[f].dropna()
            hi = float(s.max())
            lo = float(s.min())
            schema[f] = {"type": "numeric", "min": lo, "max": hi,
                         "median": float(s.median()), "q05": float(s.quantile(.05)),
                         "q95": float(s.quantile(.95)),
                         "percentiles": [float(v) for v in s.quantile(np.linspace(0, 1, 101))],
                         "q005": float(s.quantile(.005)), "q995": float(s.quantile(.995)),
                         "valid_min": 0.0 if f in BIOMARKERS else lo * 2 if lo < 0 else lo,
                         "valid_max": hi * 2.0, "integer": f == TIME_COL}
    return schema


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train and compare VA-group classifiers")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run (not for submission)")
    ap.add_argument("--tune-rows", type=int, default=15000,
                    help="rows used for hyper-parameter search (stratified subsample)")
    ap.add_argument("--no-eda", action="store_true")
    ap.add_argument("--cv-repeats", type=int, default=3, help="repeats of 5-fold grouped CV")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel cross-validation workers")
    ap.add_argument("--out-suffix", default="", help="(testing) write models/results elsewhere")
    args = ap.parse_args(argv)
    t_start = time.time()
    for d in (MODELS_DIR, VIS_DIR, RESULTS_DIR, TRAIN_CSV.parent):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/9] Loading original dataset")
    raw = load_raw()
    validate_schema(raw)
    print(f"      shape={raw.shape}; target '{TARGET}' classes={sorted(raw[TARGET].dropna().unique())}")

    print("[2/9] Cleaning")
    clean, clog = clean_dataset(raw)
    print("      ", clog)

    if not args.no_eda:
        print("[3/9] EDA figures")
        eda.run_eda(raw, clean, clog)

    print("[4/9] Grouped stratified train/test split (by eye ID)")
    train, test = grouped_split(clean, n_splits=5, fold=0)
    assert set(train[ID_COL]).isdisjoint(set(test[ID_COL])), "eye overlap between train and test!"
    if not args.quick:
        train.to_csv(TRAIN_CSV, index=False)
        test.to_csv(TEST_CSV, index=False)
    print(f"      train={len(train):,} rows / {train[ID_COL].nunique():,} eyes | "
          f"test={len(test):,} rows / {test[ID_COL].nunique():,} eyes")

    print("[5/9] Model comparison (tuning with grouped CV; scores on a validation split)")
    subtrain, val = grouped_split(train, n_splits=5, fold=0, seed=7)
    assert set(subtrain[ID_COL]).isdisjoint(set(val[ID_COL]))
    comp, fitted, best_params = compare_models(subtrain, val, tune_rows=args.tune_rows,
                                               quick=args.quick)
    with open(RESULTS_DIR / "best_hyperparameters.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)
    plot_model_comparison(comp, "validation set")

    print("[6/9] Repeated grouped cross-validation on the training part (used for model selection)")
    cv_summary = run_cross_validation(train, best_params, repeats=1 if args.quick else args.cv_repeats,
                                      folds=3 if args.quick else 5, quick=args.quick, jobs=args.jobs)
    best_name = select_best(cv_summary)
    comp = comp.join(cv_summary[["f1_macro", "f1_macro_std"]].rename(
        columns={"f1_macro": "repeated_cv_f1_macro", "f1_macro_std": "repeated_cv_f1_macro_std"}))
    comp.to_csv(RESULTS_DIR / "model_comparison.csv")
    print(f"\n      >>> Selected model: {best_name} (repeated-CV macro-F1 = "
          f"{cv_summary.loc[best_name, 'f1_macro']:.4f})")

    is_catboost = best_name == CATBOOST_NAME

    print("[7/9] Refit selected model on the full training set, evaluate once on the test set")

    if is_catboost:
        # CatBoost: use longitudinal features, fit standalone model on ALL training data
        train_long = prepare_longitudinal_features(train)
        test_long = prepare_longitudinal_features(test)
        ytr_full = encode_target(train_long[TARGET])
        yte = encode_target(test_long[TARGET])

        final = CatBoostClassifier(
            **best_params[CATBOOST_NAME], loss_function="MultiClass",
            cat_features=CATBOOST_CAT_INDICES, verbose=0,
            random_seed=42, allow_writing_files=False,
        )
        t0 = time.time()
        final.fit(train_long[CATBOOST_FEATURES].fillna(0), ytr_full)
        fit_time = time.time() - t0

        t0 = time.time()
        proba = final.predict_proba(test_long[CATBOOST_FEATURES].fillna(0))
        pred = proba.argmax(1)
        pred_time = time.time() - t0

        n_train_used = len(train_long)
        classifier_class = "CatBoostClassifier"
        engineered_names = CATBOOST_FEATURES
    else:
        # sklearn pipeline model: use RAW_FEATURES through the preprocessing pipeline
        cap = model_zoo(args.quick)[best_name][2]
        ytr_full = encode_target(train[TARGET])
        fit_idx = _stratified_rows(ytr_full, cap)
        final = clone(fitted[best_name])
        t0 = time.time()
        final.fit(train[RAW_FEATURES].iloc[fit_idx], ytr_full[fit_idx])
        fit_time = time.time() - t0

        yte = encode_target(test[TARGET])
        t0 = time.time()
        proba = final.predict_proba(test[RAW_FEATURES])
        pred = proba.argmax(1)
        pred_time = time.time() - t0

        n_train_used = len(fit_idx)
        classifier_class = type(final.named_steps["clf"]).__name__
        engineered_names = [str(x) for x in final.named_steps["prep"].get_feature_names_out()]

    test_metrics = compute_metrics(yte, pred, proba)
    print("      TEST:", {k: round(v, 4) for k, v in test_metrics.items()})
    (RESULTS_DIR / "test_classification_report.txt").write_text(report_text(yte, pred))
    pd.DataFrame({"ID": test[ID_COL], "true": test[TARGET],
                  "predicted": [CLASS_ORDER[i] for i in pred]}).to_csv(
        RESULTS_DIR / "train_run_test_predictions.csv", index=False)
    plot_confusion_matrix(yte, pred, f"{best_name} (test set)")
    plot_roc(yte, proba, f"{best_name} (test set)")

    if not is_catboost:
        imp = plot_feature_importance(final, test, yte, best_name)
        imp.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    print("[8/9] Saving checkpoint")
    joblib.dump(final, BEST_MODEL_PATH, compress=3)
    if not is_catboost:
        joblib.dump(final.named_steps["prep"], PREPROCESSOR_PATH, compress=3)

    # Verify the saved checkpoint
    reloaded = joblib.load(BEST_MODEL_PATH)
    if is_catboost:
        test_X = prepare_longitudinal_features(test)[CATBOOST_FEATURES].fillna(0)
        assert np.array_equal(reloaded.predict(test_X).astype(int),
                              final.predict(test_X).astype(int)), \
            "reloaded checkpoint disagrees with trained model"
    else:
        assert np.array_equal(reloaded.predict(test[RAW_FEATURES]),
                              final.predict(test[RAW_FEATURES])), \
            "reloaded checkpoint disagrees with trained model"
    print("      reloaded checkpoint reproduces predictions: OK")

    schema = build_input_schema(train)
    metadata = {
        "title": "Retinal Biomarker-Based Visual Acuity Group Classification",
        "model_name": best_name,
        "best_hyperparameters": best_params[best_name],
        "classifier_class": classifier_class,
        "target": TARGET, "classes": CLASS_ORDER,
        "class_note": "grouped_VA = visual acuity in ETDRS letters; ordered worst->best",
        "raw_input_features": RAW_FEATURES,
        "input_schema": schema,
        "engineered_feature_names": engineered_names,
        "selection_rule": "highest mean macro-F1 over repeated grouped cross-validation "
                          "(ties within 0.002 -> balanced accuracy)",
        "cv_metrics": {k: float(v) for k, v in cv_summary.loc[best_name].dropna().items()},
        "validation_metrics": {k: float(v) for k, v in
                               comp.loc[best_name].drop("model", errors="ignore").items()
                               if isinstance(v, (int, float, np.floating, np.integer))},
        "test_metrics": test_metrics,
        "final_fit_time_s": fit_time, "test_predict_time_s": pred_time,
        "n_training_rows_used": int(n_train_used), "n_train_rows_available": int(len(train)),
        "n_test_rows": int(len(test)),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "quick_run": bool(args.quick),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    with open(RESULTS_DIR / "test_metrics.json", "w") as f:
        json.dump({"model": best_name, **test_metrics}, f, indent=2)
    print(f"[9/9] Done in {(time.time()-t_start)/60:.1f} min")
    return metadata


if __name__ == "__main__":
    main()
