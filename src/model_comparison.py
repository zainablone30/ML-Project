"""Model zoo, hyper-parameter search spaces and comparison routine."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import ID_COL, PIPELINE_FEATURES, RANDOM_STATE, RAW_FEATURES, TARGET
from .estimators import BalancedGradientBoosting, BalancedXGB, OrdinalClassifier
from .evaluate import compute_metrics
from .preprocessing import build_pipeline, encode_target

RS = RANDOM_STATE
BASELINE = "Majority Baseline"


def model_zoo(quick: bool = False) -> dict:
    """name -> (estimator, param_distributions, max_final_fit_rows, n_iter)."""
    zoo = {
        BASELINE: (DummyClassifier(), {"clf__strategy": ["most_frequent"]}, None, 1),
        "Logistic Regression": (
            LogisticRegression(max_iter=300, class_weight="balanced", random_state=RS),
            {"clf__C": loguniform(1e-3, 1e2)}, None, 6),
        "KNN": (
            KNeighborsClassifier(),
            {"clf__n_neighbors": [5, 11, 21, 41], "clf__weights": ["uniform", "distance"]},
            30000, 6),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RS),
            {"clf__max_depth": [4, 6, 8, 12, 16], "clf__min_samples_leaf": [5, 20, 50, 100]},
            None, 8),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced_subsample", n_jobs=1, random_state=RS),
            {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [12, 16, 20, None],
             "clf__min_samples_leaf": [1, 3, 5],
             "clf__max_features": ["sqrt", "log2", 0.3]}, None, 12),
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", random_state=RS),
            {"clf__C": loguniform(1e-1, 1e1), "clf__gamma": loguniform(1e-3, 1e-1)},
            12000, 5),
        "Gradient Boosting": (
            BalancedGradientBoosting(random_state=RS),
            {"clf__n_estimators": [100, 150], "clf__learning_rate": [0.05, 0.1, 0.2],
             "clf__max_depth": [2, 3, 4], "clf__subsample": [0.7, 1.0]}, None, 4),
        "XGBoost": (
            BalancedXGB(tree_method="hist", n_jobs=1, random_state=RS, eval_metric="mlogloss"),
            {"clf__n_estimators": [150, 300], "clf__learning_rate": [0.05, 0.1, 0.2],
             "clf__max_depth": [3, 5, 7], "clf__subsample": [0.7, 0.9],
             "clf__colsample_bytree": [0.7, 1.0]}, None, 6),
        "Ordinal Random Forest": (
            OrdinalClassifier(RandomForestClassifier(n_jobs=1, random_state=RS)),
            {"clf__estimator__n_estimators": [100, 200],
             "clf__estimator__max_depth": [8, 12, 16, None],
             "clf__estimator__min_samples_leaf": [1, 5, 10]}, None, 6),
        "Histogram Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=RS),
            {"clf__max_iter": [250, 350, 500],
             "clf__learning_rate": [0.03, 0.08, 0.12],
             "clf__max_leaf_nodes": [15, 31, 63],
             "clf__l2_regularization": [0.1, 1.0, 5.0]},
            None, 8),
    }
    if quick:
        zoo = {k: (e, p, 3000 if cap is None else min(cap, 3000), 2)
               for k, (e, p, cap, _) in zoo.items()}
    return zoo


def _stratified_rows(y, n, seed=RS):
    if n is None or n >= len(y):
        return np.arange(len(y))
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        k = int(round(n * len(ci) / len(y)))
        idx.extend(rng.choice(ci, size=min(k, len(ci)), replace=False))
    return np.array(sorted(idx))


def compare_models(train: pd.DataFrame, val: pd.DataFrame, tune_rows: int = 15000,
                   quick: bool = False, log=print) -> tuple[pd.DataFrame, dict, dict]:
    """Tune every model with grouped CV on (a stratified subsample of) the training part,
    fit on the training part, evaluate on the validation part.

    Returns (comparison dataframe, fitted pipelines/models, best params).
    The test set is NOT touched.
    """
    Xtr, ytr, gtr = train[PIPELINE_FEATURES], encode_target(train[TARGET]), train[ID_COL].to_numpy()
    Xva, yva = val[PIPELINE_FEATURES], encode_target(val[TARGET])
    sub = _stratified_rows(ytr, tune_rows if not quick else 3000)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RS)
    rows, fitted, best_params = [], {}, {}

    for name, (est, space, cap, n_iter) in model_zoo(quick).items():
        log(f"\n=== {name} ===")
        pipe = build_pipeline(est)
        t0 = time.time()
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring="f1_macro", cv=cv,
                                    random_state=RS, n_jobs=1, refit=False, error_score="raise")
        search.fit(Xtr.iloc[sub], ytr[sub], groups=gtr[sub])
        t_tune = time.time() - t0
        bp = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
        best_params[name] = bp
        log(f"best params: {bp}  | CV macro-F1 = {search.best_score_:.4f} ({t_tune:.0f}s)")

        final = clone(pipe).set_params(**search.best_params_)
        if name.startswith("SVM"):
            final.set_params(clf__probability=True)
        fit_idx = _stratified_rows(ytr, cap)
        t0 = time.time()
        final.fit(Xtr.iloc[fit_idx], ytr[fit_idx])
        t_fit = time.time() - t0
        t0 = time.time()
        proba = final.predict_proba(Xva)
        pred = final.predict(Xva)
        t_pred = time.time() - t0
        met = compute_metrics(yva, pred, proba)
        met.update({"model": name, "cv_f1_macro": float(search.best_score_),
                    "cv_f1_macro_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                    "tuning_time_s": t_tune, "final_fit_time_s": t_fit,
                    "predict_time_s": t_pred, "n_train_rows_final_fit": int(len(fit_idx)),
                    "n_tuning_rows": int(len(sub))})
        rows.append(met)
        fitted[name] = final
        log(f"VAL: acc={met['accuracy']:.4f} bal_acc={met['balanced_accuracy']:.4f} "
            f"macroF1={met['f1_macro']:.4f} AUC={met['roc_auc_ovr_macro']:.4f} fit={t_fit:.0f}s")

    df = pd.DataFrame(rows).set_index("model")
    return df, fitted, best_params


def select_best(df: pd.DataFrame) -> str:
    """Selection rule: highest validation macro-F1; ties (within 0.002) -> balanced accuracy."""
    top = df["f1_macro"].max()
    cand = df[df["f1_macro"] >= top - 0.002]
    return cand["balanced_accuracy"].idxmax()
