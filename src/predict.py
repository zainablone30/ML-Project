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
    errors, row = [], {}
    for feat in RAW_FEATURES:
        spec = schema[feat]
        val = record.get(feat)
        if val is None or (isinstance(val, str) and val.strip() == ""):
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
    if errors:
        raise ValueError("\n".join(errors))
    return pd.DataFrame([row], columns=RAW_FEATURES)


def predict_record(record: dict, model=None, metadata: dict | None = None) -> dict:
    """Predict the grouped_VA class for a single patient record."""
    metadata = metadata or load_metadata()
    model = model or load_model()
    X = validate_input(record, metadata["input_schema"])
    proba = model.predict_proba(X)[0]
    idx = int(np.argmax(proba))
    return {
        "predicted_class": CLASS_ORDER[idx],
        "confidence": float(proba[idx]),
        "probabilities": {c: float(p) for c, p in zip(CLASS_ORDER, proba)},
    }


def predict_dataframe(df: pd.DataFrame, model=None) -> pd.DataFrame:
    model = model or load_model()
    X = df[RAW_FEATURES]
    proba = model.predict_proba(X)
    out = pd.DataFrame(proba, columns=[f"proba_{c}" for c in CLASS_ORDER], index=df.index)
    out.insert(0, "predicted_grouped_VA", [CLASS_ORDER[i] for i in proba.argmax(1)])
    return out
