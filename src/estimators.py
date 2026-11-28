"""Classifier wrappers that apply balanced sample weights (class imbalance)."""
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


class BalancedGradientBoosting(GradientBoostingClassifier):
    def fit(self, X, y, sample_weight=None):
        sw = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sw)


class BalancedXGB(XGBClassifier):
    def fit(self, X, y, **kwargs):
        kwargs["sample_weight"] = compute_sample_weight("balanced", y)
        return super().fit(X, y, **kwargs)
