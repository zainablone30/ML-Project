"""Domain feature engineering implemented as a scikit-learn transformer.

Raw OCT voxel counts are extremely right-skewed (see EDA), therefore they are
log1p transformed.  Three clinically motivated aggregates are added:
  * total_fluid      = IRF + SRF
  * total_PED        = Drusenoid + Serous + Fibrovascular PED
  * fluid_ratio      = total_fluid / (Neurosensory + 1)
When an eye ID column is present, longitudinal features (visit number,
biomarker changes between visits) are computed from input columns only.
The transformer is stateless, so it cannot leak information from test data.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .config import BIOMARKERS, CATEGORICAL, AGE_COL, TIME_COL, ID_COL

LONGITUDINAL_FEATURES = [
    "visit_number", "days_change", "total_fluid_change",
    "total_ped_change", "fluid_ratio_change",
]

ENGINEERED_NUMERIC = (
    [TIME_COL] + [f"log_{b}" for b in BIOMARKERS]
    + ["log_total_fluid", "log_total_PED", "fluid_ratio"]
    + LONGITUDINAL_FEATURES
)


class BiomarkerFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self._check(X)
        return self

    @staticmethod
    def _check(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BiomarkerFeatureEngineer expects a pandas DataFrame")
        need = [TIME_COL, AGE_COL] + CATEGORICAL + BIOMARKERS
        miss = [c for c in need if c not in X.columns]
        if miss:
            raise ValueError(f"Missing input columns: {miss}")

    def transform(self, X):
        self._check(X)
        out = pd.DataFrame(index=X.index)
        out[TIME_COL] = pd.to_numeric(X[TIME_COL], errors="coerce").astype(float)
        vals = {b: pd.to_numeric(X[b], errors="coerce").astype(float).clip(lower=0)
                for b in BIOMARKERS}
        for b in BIOMARKERS:
            out[f"log_{b}"] = np.log1p(vals[b])
        fluid = vals["IRF"] + vals["SRF"]
        ped = vals["Drusenoid_PED"] + vals["Serous_PED"] + vals["Fibrovascular_PED"]
        out["log_total_fluid"] = np.log1p(fluid)
        out["log_total_PED"] = np.log1p(ped)
        out["fluid_ratio"] = fluid / (vals["Neurosensory"] + 1.0)

        has_id = ID_COL in X.columns and len(X) > 1
        if has_id:
            tmp = pd.DataFrame({
                ID_COL: X[ID_COL],
                TIME_COL: out[TIME_COL],
                "fluid": fluid,
                "ped": ped,
                "fr": out["fluid_ratio"],
            }, index=X.index).sort_values([ID_COL, TIME_COL])
            g = tmp.groupby(ID_COL, sort=False)
            out["visit_number"] = (g.cumcount() + 1).astype(float)
            out["days_change"] = g[TIME_COL].diff().fillna(0.0)
            out["total_fluid_change"] = g["fluid"].diff().fillna(0.0)
            out["total_ped_change"] = g["ped"].diff().fillna(0.0)
            out["fluid_ratio_change"] = g["fr"].diff().fillna(0.0)
        else:
            out["visit_number"] = 1.0
            out["days_change"] = 0.0
            out["total_fluid_change"] = 0.0
            out["total_ped_change"] = 0.0
            out["fluid_ratio_change"] = 0.0

        for c in CATEGORICAL + [AGE_COL]:
            col = X[c].astype(object)
            out[c] = col.where(col.notna(), np.nan)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_NUMERIC + CATEGORICAL + [AGE_COL], dtype=object)
