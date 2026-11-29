"""Classifier wrappers: balanced sample weights (class imbalance) and ordinal classification."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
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


class OrdinalClassifier(ClassifierMixin, BaseEstimator):
    """Ordinal classification by binary decomposition (Frank & Hall, 2001).

    For K ordered classes, K-1 binary models estimate P(y > k).  Class probabilities are the
    differences between neighbouring thresholds.  All binary models share the same balanced
    multiclass sample weights, so their probabilities refer to one re-weighted distribution.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        weights = compute_sample_weight("balanced", y)
        self.estimators_ = [
            clone(self.estimator).fit(X, (y > c).astype(int), sample_weight=weights)
            for c in self.classes_[:-1]
        ]
        return self

    def predict_proba(self, X):
        above = np.column_stack([m.predict_proba(X)[:, 1] for m in self.estimators_])
        above = np.minimum.accumulate(above, axis=1)  # P(y > k) must not increase with k
        n = len(above)
        bounds = np.column_stack([np.ones(n), above, np.zeros(n)])
        return bounds[:, :-1] - bounds[:, 1:]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
