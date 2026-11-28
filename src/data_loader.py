"""Dataset loading and schema validation."""
from __future__ import annotations
import pandas as pd
from .config import ORIGINAL_CSV, TARGET, ID_COL, RAW_FEATURES, CLASS_ORDER


def load_raw(path=ORIGINAL_CSV) -> pd.DataFrame:
    """Load the original CSV exactly as provided."""
    return pd.read_csv(path, low_memory=False)


def validate_schema(df: pd.DataFrame) -> None:
    """Raise if the dataset does not have the expected columns / target classes."""
    needed = [ID_COL, TARGET] + RAW_FEATURES
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    classes = set(df[TARGET].dropna().unique())
    unexpected = classes - set(CLASS_ORDER)
    if unexpected:
        raise ValueError(f"Unexpected target classes: {sorted(unexpected)}")


def load_split(path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    validate_schema(df)
    return df
