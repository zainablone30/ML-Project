"""Cleaning, grouped splitting and the scikit-learn preprocessing pipeline."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import (AGE_COL, AGE_ORDER, BIOMARKERS, CATEGORICAL, CLASS_ORDER,
                     ID_COL, RANDOM_STATE, TARGET)
from .feature_engineering import BiomarkerFeatureEngineer, ENGINEERED_NUMERIC


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Row-level cleaning that uses no statistics learned from the data.

    1. drop rows without a target label (cannot be used for supervised learning)
    2. drop rows where *all* eight OCT biomarkers are missing (no retinal
       information at all - imputing every feature would fabricate the record)
    3. drop exact duplicate rows
    Remaining sporadic missing values are imputed inside the pipeline
    (fit on training data only).
    """
    log = {"rows_initial": int(len(df))}
    df = df.copy()
    df = df[df[TARGET].notna()]
    log["rows_after_dropping_missing_target"] = int(len(df))
    df = df[~df[BIOMARKERS].isna().all(axis=1)]
    log["rows_after_dropping_all_biomarkers_missing"] = int(len(df))
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    log["duplicates_removed"] = n_dup
    log["rows_final"] = int(len(df))
    log["eyes_final"] = int(df[ID_COL].nunique())
    log["negative_biomarker_values"] = int((df[BIOMARKERS] < 0).sum().sum())
    return df.reset_index(drop=True), log


def encode_target(y: pd.Series) -> np.ndarray:
    mapping = {c: i for i, c in enumerate(CLASS_ORDER)}
    return y.map(mapping).astype(int).to_numpy()


def grouped_split(df: pd.DataFrame, n_splits: int = 5, fold: int = 0,
                  seed: int = RANDOM_STATE):
    """Stratified split in which every eye (ID) lands entirely on one side.

    Visits of the same eye are strongly correlated; a row-wise random split
    would leak near-identical records into the test set.
    """
    y = encode_target(df[TARGET])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(sgkf.split(df, y, groups=df[ID_COL]))
    tr, te = splits[fold]
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def build_preprocessor() -> Pipeline:
    """Feature engineering + imputation + encoding + scaling (unfitted)."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    age = Pipeline([
        ("ordinal", OrdinalEncoder(categories=[AGE_ORDER], handle_unknown="use_encoded_value",
                                   unknown_value=np.nan)),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
    ])
    ct = ColumnTransformer([
        ("num", num, ENGINEERED_NUMERIC),
        ("cat", cat, CATEGORICAL),
        ("age", age, [AGE_COL]),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("engineer", BiomarkerFeatureEngineer()), ("columns", ct)])


def build_pipeline(estimator) -> Pipeline:
    """Complete pipeline = preprocessing + classifier (single deployable object)."""
    return Pipeline([("prep", build_preprocessor()), ("clf", estimator)])
