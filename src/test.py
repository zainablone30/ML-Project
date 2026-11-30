"""Evaluate the saved best model on dataset/test.csv (python test.py)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from .config import CLASS_ORDER, RAW_FEATURES, RESULTS_DIR, TARGET, TEST_CSV, ID_COL
from .data_loader import load_split
from .evaluate import compute_metrics, plot_confusion_matrix, report_text
from .predict import load_model, load_metadata, prepare_longitudinal_features, CATBOOST_FEATURES
from .preprocessing import encode_target


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    meta = load_metadata()
    model = load_model()
    test = prepare_longitudinal_features(load_split(TEST_CSV))
    y = encode_target(test[TARGET])
    proba = model.predict_proba(test[CATBOOST_FEATURES].fillna(0))
    pred = proba.argmax(1)
    m = compute_metrics(y, pred, proba)
    print(f"Model: {meta['model_name']}   |   test rows: {len(test):,}")
    for k, v in m.items():
        print(f"  {k:22s}: {v:.4f}")
    print("\nClassification report:\n" + report_text(y, pred))
    plot_confusion_matrix(y, pred, f"{meta['model_name']} (test.csv)", "confusion_matrix_test.png")
    out = pd.DataFrame(proba, columns=[f"proba_{c}" for c in CLASS_ORDER])
    out.insert(0, "predicted", [CLASS_ORDER[i] for i in pred])
    out.insert(0, "true", test[TARGET].values)
    out.insert(0, ID_COL, test[ID_COL].values)
    out.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    (RESULTS_DIR / "test_classification_report_testpy.txt").write_text(report_text(y, pred))
    with open(RESULTS_DIR / "test_results_testpy.json", "w") as f:
        json.dump({"model": meta["model_name"], **m}, f, indent=2)
    print("Saved: results/test_predictions.csv, results/test_results_testpy.json, "
          "visualizations/confusion_matrix_test.png")
    return m


if __name__ == "__main__":
    main()
