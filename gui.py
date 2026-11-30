"""Flask GUI — serves the design HTML wired to the real CatBoost model."""
import json
import io
import csv
import math
import os
import random

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory, Response

from src.config import (BEST_MODEL_PATH, METADATA_PATH, CLASS_ORDER, BIOMARKERS,
                        RAW_FEATURES, TARGET, TEST_CSV)
from src.predict import (load_model, load_metadata, prepare_longitudinal_features,
                         CATBOOST_FEATURES, _check_record, input_warnings)

app = Flask(__name__, static_folder="design", static_url_path="")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

meta = load_metadata()
model = load_model()
schema = meta["input_schema"]

test_df = pd.read_csv(TEST_CSV, low_memory=False)
TEST_ROWS = len(test_df)

CLASS_NAMES = {
    "0-35": "Severely reduced",
    "36-52": "Moderately reduced",
    "53-69": "Mildly reduced",
    "ge70": "Good vision",
}
SNELLEN = {
    "0-35": "About 6/60 or worse Snellen",
    "36-52": "About 6/60 to 6/30 Snellen",
    "53-69": "About 6/24 to 6/15 Snellen",
    "ge70": "About 6/12 or better Snellen",
}
LETTER_RANGES = {
    "0-35": "0–35 letters",
    "36-52": "36–52 letters",
    "53-69": "53–69 letters",
    "ge70": "≥70 letters",
}


@app.route("/")
def index():
    return send_from_directory("design", "index.html")


@app.route("/visualizations/<path:filename>")
def serve_visualizations(filename):
    return send_from_directory(os.path.join(PROJECT_ROOT, "visualizations"), filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    record = {}
    for feat in RAW_FEATURES:
        val = data.get(feat)
        if val is None or val == "":
            return jsonify({"ok": False, "errors": [f"'{feat}' is required."]}), 400
        record[feat] = val

    row, errors = _check_record(record, schema)
    if errors:
        return jsonify({"ok": False, "errors": errors})

    X = pd.DataFrame([row], columns=RAW_FEATURES)
    X = prepare_longitudinal_features(X)
    proba = model.predict_proba(X[CATBOOST_FEATURES].fillna(0))[0]
    idx = int(np.argmax(proba))
    predicted = CLASS_ORDER[idx]
    confidence = float(proba[idx])

    warnings = input_warnings(record, schema)

    sorted_proba = sorted(enumerate(proba), key=lambda x: -x[1])
    second_idx = sorted_proba[1][0]
    second_conf = float(sorted_proba[1][1])

    return jsonify({
        "ok": True,
        "predicted_class": predicted,
        "predicted_name": CLASS_NAMES[predicted],
        "predicted_snellen": SNELLEN[predicted],
        "predicted_letters": LETTER_RANGES[predicted],
        "confidence": confidence,
        "class_index": idx,
        "probabilities": {c: round(float(proba[i]) * 100, 1)
                          for i, c in enumerate(CLASS_ORDER)},
        "prob_names": {c: CLASS_NAMES[c] for c in CLASS_ORDER},
        "close_call": second_conf > 0.25,
        "second_name": CLASS_NAMES[CLASS_ORDER[second_idx]],
        "warnings": warnings,
    })


@app.route("/api/test-row/<int:row_num>")
def api_test_row(row_num):
    if row_num < 1 or row_num > TEST_ROWS:
        return jsonify({"ok": False, "error": f"Row must be between 1 and {TEST_ROWS}"}), 400
    row = test_df.iloc[row_num - 1]
    record = {}
    for f in RAW_FEATURES:
        v = row[f]
        if pd.isna(v):
            record[f] = None
        elif hasattr(v, "item"):
            record[f] = v.item()
        else:
            record[f] = v
    true_label = str(row[TARGET]) if TARGET in test_df.columns else None
    return jsonify({
        "ok": True,
        "record": record,
        "true_label": true_label,
        "true_name": CLASS_NAMES.get(true_label, true_label) if true_label else None,
        "row_num": row_num,
        "total_rows": TEST_ROWS,
    })


@app.route("/api/random-row")
def api_random_row():
    row_num = random.randint(1, TEST_ROWS)
    return api_test_row(row_num)


@app.route("/api/batch", methods=["POST"])
def api_batch():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file uploaded"}), 400
    f = request.files["file"]
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({"ok": False, "error": f"Could not parse CSV: {e}"}), 400

    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        return jsonify({"ok": False, "error": f"Missing columns: {missing}"}), 400

    results = []
    valid_rows = []
    valid_indices = []
    for i, rec in enumerate(df[RAW_FEATURES].to_dict("records")):
        row, errors = _check_record(rec, schema)
        if errors:
            results.append({
                "row": i + 1, "days": rec.get("DaysSinceBaseline", ""),
                "predicted": None, "confidence": None,
                "status": "Invalid: " + "; ".join(errors)
            })
        else:
            valid_rows.append(row)
            valid_indices.append(i)
            results.append({
                "row": i + 1, "days": rec.get("DaysSinceBaseline", ""),
                "predicted": None, "confidence": None, "status": "Predicted"
            })

    if valid_rows:
        batch = prepare_longitudinal_features(
            pd.DataFrame(valid_rows, columns=RAW_FEATURES))
        probas = model.predict_proba(batch[CATBOOST_FEATURES].fillna(0))
        preds = probas.argmax(axis=1)
        for j, vi in enumerate(valid_indices):
            results[vi]["predicted"] = CLASS_NAMES[CLASS_ORDER[int(preds[j])]]
            results[vi]["confidence"] = float(probas[j][preds[j]])

    n_valid = len(valid_rows)
    n_invalid = len(df) - n_valid
    return jsonify({
        "ok": True,
        "total": len(df),
        "predicted": n_valid,
        "invalid": n_invalid,
        "rows": results,
    })


@app.route("/api/template")
def api_template():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(RAW_FEATURES)
    writer.writerow([305, "Left", "Right", "Female", "White", "ge80",
                     6200000, 540000, 100, 400, 2800, 23000, 0, 52000])
    resp = Response(output.getvalue(), mimetype="text/csv")
    resp.headers["Content-Disposition"] = "attachment; filename=prediction_template.csv"
    return resp


@app.route("/api/metadata")
def api_metadata():
    return jsonify({
        "model_name": meta["model_name"],
        "classes": CLASS_ORDER,
        "test_metrics": meta.get("test_metrics", {}),
        "n_test_rows": meta.get("n_test_rows", 0),
        "n_train_rows": meta.get("n_train_rows_available", 0),
        "schema": schema,
        "total_test_rows": TEST_ROWS,
    })


if __name__ == "__main__":
    print("Starting Retinal VA Prediction GUI...")
    print(f"Loaded model: {meta['model_name']}")
    print(f"Test dataset: {TEST_ROWS:,} rows")
    print("Open http://localhost:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False)
