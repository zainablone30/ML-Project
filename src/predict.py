"""Loading the saved checkpoint, validating user input and predicting."""
from __future__ import annotations
import json
import math
import joblib
import numpy as np
import pandas as pd

from .config import (BEST_MODEL_PATH, BIOMARKERS, CLASS_ORDER, METADATA_PATH, RAW_FEATURES)

_CACHE: dict = {}


def load_metadata(path=METADATA_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def load_model(path=BEST_MODEL_PATH):
    """Load the complete fitted pipeline (preprocessing + classifier)."""
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = joblib.load(path)
    return _CACHE[key]


def validate_input(record: dict, schema: dict | None = None) -> pd.DataFrame:
    """Validate one patient record against the saved input schema.

    Raises ValueError listing *all* problems found.  Returns a 1-row DataFrame.
    """
    schema = schema or load_metadata()["input_schema"]
    row, errors = _check_record(record, schema)
    if errors:
        raise ValueError("\n".join(errors))
    return pd.DataFrame([row], columns=RAW_FEATURES)


def _check_record(record: dict, schema: dict) -> tuple[dict, list]:
    errors, row = [], {}
    for feat in RAW_FEATURES:
        spec = schema[feat]
        val = record.get(feat)
        if (val is None or (isinstance(val, str) and val.strip() == "")
                or (isinstance(val, float) and math.isnan(val))):
            errors.append(f"'{feat}' is required.")
            continue
        if spec["type"] == "categorical":
            if val not in spec["allowed"]:
                errors.append(f"'{feat}' must be one of {spec['allowed']} (got {val!r}).")
            else:
                row[feat] = val
        else:
            try:
                x = float(val)
            except (TypeError, ValueError):
                errors.append(f"'{feat}' must be a number (got {val!r}).")
                continue
            if not math.isfinite(x):
                errors.append(f"'{feat}' must be a finite number.")
            elif x < spec["valid_min"] or x > spec["valid_max"]:
                errors.append(f"'{feat}' must be between {spec['valid_min']:g} and "
                              f"{spec['valid_max']:g} (got {x:g}).")
            else:
                row[feat] = x
    unknown = set(record) - set(RAW_FEATURES)
    if unknown:
        errors.append(f"Unknown fields: {sorted(unknown)}")
    if all(row.get(b) == 0 for b in BIOMARKERS):
        errors.append("All eight biomarker volumes are zero, which is not a usable OCT segmentation.")
    return row, errors


def input_warnings(record: dict, schema: dict) -> list:
    """Non-blocking notes for values that are rare in the training data."""
    notes = []
    for feat in RAW_FEATURES:
        spec = schema[feat]
        if spec["type"] != "numeric" or "q005" not in spec:
            continue
        x = float(record[feat])
        if x < spec["q005"] or x > spec["q995"]:
            shown = f"{x:,.0f}" if spec.get("integer") else f"{x:,.1f}"
            notes.append(f"'{feat}' = {shown} is outside the range covering 99% of training visits "
                         f"({spec['q005']:,.0f} to {spec['q995']:,.0f}).")
    return notes


CATBOOST_FEATURES = [
    "Neurosensory", "RPE", "IRF", "SRF", "SHRM", "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
    "DaysSinceBaseline", "VisitNumber", "DaysChangeFill", "TotalFluid", "TotalPED", "FluidRatio",
    "FluidRatioChange", "TotalFluidChange", "TotalPEDChange", "Eye", "FirstTreatedEye", "Gender",
    "grouped_ethnicity", "grouped_age", "PreviousVA",
]


def predict_record(record: dict, model=None, metadata: dict | None = None) -> dict:
    """Predict the grouped_VA class for a single patient record."""
    metadata = metadata or load_metadata()
    model = model or load_model()
    X = prepare_longitudinal_features(validate_input(record, metadata["input_schema"]))
    X = X[CATBOOST_FEATURES].fillna(0)
    proba = model.predict_proba(X)[0]
    idx = int(np.argmax(proba))
    return {
        "predicted_class": CLASS_ORDER[idx],
        "confidence": float(proba[idx]),
        "probabilities": {c: float(p) for c, p in zip(CLASS_ORDER, proba)},
    }


def predict_dataframe(df: pd.DataFrame, model=None, metadata: dict | None = None) -> pd.DataFrame:
    """Batch prediction.  Every row is validated; invalid rows get an 'error' message
    and no prediction."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"The file is missing required columns: {missing}")
    metadata = metadata or load_metadata()
    model = model or load_model()
    schema = metadata["input_schema"]
    rows, valid, messages = [], [], []
    for record in df[RAW_FEATURES].to_dict("records"):
        row, errors = _check_record(record, schema)
        valid.append(not errors)
        messages.append(" ".join(errors))
        if not errors:
            rows.append(row)
    valid = np.array(valid, dtype=bool)
    labels = np.full(len(df), None, dtype=object)
    proba = np.full((len(df), len(CLASS_ORDER)), np.nan)
    if rows:
        batch = prepare_longitudinal_features(pd.DataFrame(rows, columns=RAW_FEATURES))
        proba[valid] = model.predict_proba(batch[CATBOOST_FEATURES].fillna(0))
        labels[valid] = [CLASS_ORDER[i] for i in proba[valid].argmax(1)]
    out = pd.DataFrame(proba, columns=[f"proba_{c}" for c in CLASS_ORDER], index=df.index)
    out.insert(0, "predicted_grouped_VA", labels)
    out["error"] = messages
    return out


def prepare_longitudinal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the longitudinal fields used by the CatBoost checkpoint.

    For real-time single-record predictions, missing history is represented by
    neutral defaults.  Dataset/batch predictions use real eye history.
    """
    X = df.copy()
    for col in BIOMARKERS:
        if col not in X:
            X[col] = 0.0

    X["TotalFluid"] = X["IRF"].fillna(0) + X["SRF"].fillna(0)
    X["TotalPED"] = (X["Drusenoid_PED"].fillna(0) + X["Serous_PED"].fillna(0)
                     + X["Fibrovascular_PED"].fillna(0))
    X["FluidRatio"] = X["TotalFluid"] / (X["Neurosensory"].fillna(0) + 1)

    if "ID" in X:
        X = X.sort_values(["ID", "DaysSinceBaseline"])
        g = X.groupby("ID", sort=False)
        X["PreviousVA"] = g["grouped_VA"].shift(1) if "grouped_VA" in X else g["PreviousVA"] if "PreviousVA" in X else np.nan
        X["VisitNumber"] = g.cumcount() + 1
        X["DaysChangeFill"] = g["DaysSinceBaseline"].diff().fillna(0)
        X["FluidRatioChange"] = g["FluidRatio"].diff().fillna(0)
        X["TotalFluidChange"] = g["TotalFluid"].diff().fillna(0)
        X["TotalPEDChange"] = g["TotalPED"].diff().fillna(0)
    else:
        X["PreviousVA"] = X.get("PreviousVA", "Unknown")
        X["VisitNumber"] = X.get("VisitNumber", 1)
        X["DaysChangeFill"] = X.get("DaysChangeFill", 0)
        X["FluidRatioChange"] = X.get("FluidRatioChange", 0)
        X["TotalFluidChange"] = X.get("TotalFluidChange", 0)
        X["TotalPEDChange"] = X.get("TotalPEDChange", 0)

    cat_cols = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity", "grouped_age", "PreviousVA"]
    for col in cat_cols:
        if col not in X:
            X[col] = "Unknown"
        X[col] = X[col].fillna("Unknown").astype(str)

    return X
