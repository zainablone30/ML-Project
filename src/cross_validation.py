"""Repeated eye-grouped cross-validation, per-model confusion matrices and significance tests."""
from __future__ import annotations
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASS_ORDER, ID_COL, RANDOM_STATE, RAW_FEATURES, RESULTS_DIR, TARGET, VIS_DIR
from .evaluate import DPI, LABELS, compute_metrics
from .model_comparison import (CATBOOST_CAT_INDICES, CATBOOST_NAME, _stratified_rows,
                               catboost_search_space, model_zoo, select_best)
from .predict import CATBOOST_FEATURES, prepare_longitudinal_features
from .preprocessing import build_pipeline, encode_target

CV_METRICS = ["f1_macro", "balanced_accuracy", "accuracy", "precision_macro",
              "quadratic_kappa", "ordinal_mae"]
MATRIX_DIR = VIS_DIR / "confusion_matrices"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _fit_one(pipe, X, y, train_idx, test_idx, cap):
    rows = train_idx[_stratified_rows(y[train_idx], cap)]
    model = clone(pipe).fit(X.iloc[rows], y[rows])
    pred = np.asarray(model.predict(X.iloc[test_idx])).astype(int)
    return compute_metrics(y[test_idx], pred), pred


def _fit_catboost(params, cat_indices, X, y, train_idx, test_idx):
    """Fit CatBoost on one CV fold (no row cap — CatBoost handles large data well)."""
    cb = CatBoostClassifier(
        **params, loss_function="MultiClass", cat_features=cat_indices,
        verbose=0, random_seed=RANDOM_STATE, allow_writing_files=False,
    )
    cb.fit(X.iloc[train_idx], y[train_idx])
    proba = cb.predict_proba(X.iloc[test_idx])
    pred = proba.argmax(axis=1)
    return compute_metrics(y[test_idx], pred), pred


def corrected_p_value(diff: np.ndarray, folds: int) -> float:
    """Corrected resampled t-test (Nadeau & Bengio, 2003) on paired fold differences."""
    n = len(diff)
    var = diff.var(ddof=1)
    if var == 0:
        return 1.0
    se = np.sqrt((1.0 / n + 1.0 / (folds - 1)) * var)
    return float(2 * student_t.sf(abs(diff.mean()) / se, df=n - 1))


def run_cross_validation(train: pd.DataFrame, best_params: dict, repeats: int = 3, folds: int = 5,
                         quick: bool = False, jobs: int = -1, log=print) -> pd.DataFrame:
    """Evaluate every tuned model on the same grouped folds of the training data."""
    X, y = train[RAW_FEATURES], encode_target(train[TARGET])
    groups = train[ID_COL].to_numpy()

    # Precompute longitudinal features for CatBoost
    train_long = prepare_longitudinal_features(train)
    X_cb = train_long[CATBOOST_FEATURES].fillna(0)
    y_cb = encode_target(train_long[TARGET])
    groups_cb = train_long[ID_COL].to_numpy()

    splits = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE + r)
        splits += [(r, k, tr, te) for k, (tr, te) in enumerate(cv.split(X, y, groups))]

    # CatBoost splits (same random seeds, but on the sorted longitudinal data)
    splits_cb = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE + r)
        splits_cb += [(r, k, tr, te) for k, (tr, te) in enumerate(cv.split(X_cb, y_cb, groups_cb))]

    records, matrices = [], {}

    # ── sklearn pipeline models ──
    for name, (est, _, cap, _) in model_zoo(quick).items():
        pipe = build_pipeline(est).set_params(**best_params[name])
        results = Parallel(n_jobs=jobs)(
            delayed(_fit_one)(pipe, X, y, tr, te, cap) for _, _, tr, te in splits)
        oof = np.full(len(y), -1)
        for (r, k, _, te), (met, pred) in zip(splits, results):
            records.append({"model": name, "repeat": r + 1, "fold": k + 1,
                            **{m: met[m] for m in CV_METRICS}})
            if r == 0:
                oof[te] = pred
        matrices[name] = confusion_matrix(y, oof, labels=LABELS)
        f1 = [met["f1_macro"] for met, _ in results]
        log(f"      {name:24s} macro-F1 = {np.mean(f1):.4f} +/- {np.std(f1, ddof=1):.4f}")

    # ── CatBoost ──
    if CATBOOST_NAME in best_params:
        cb_params = best_params[CATBOOST_NAME]
        results_cb = Parallel(n_jobs=jobs)(
            delayed(_fit_catboost)(cb_params, CATBOOST_CAT_INDICES, X_cb, y_cb, tr, te)
            for _, _, tr, te in splits_cb)
        oof_cb = np.full(len(y_cb), -1)
        for (r, k, _, te), (met, pred) in zip(splits_cb, results_cb):
            records.append({"model": CATBOOST_NAME, "repeat": r + 1, "fold": k + 1,
                            **{m: met[m] for m in CV_METRICS}})
            if r == 0:
                oof_cb[te] = pred
        matrices[CATBOOST_NAME] = confusion_matrix(y_cb, oof_cb, labels=LABELS)
        f1 = [met["f1_macro"] for met, _ in results_cb]
        log(f"      {CATBOOST_NAME:24s} macro-F1 = {np.mean(f1):.4f} +/- {np.std(f1, ddof=1):.4f}")

    scores = pd.DataFrame(records)
    grouped = scores.groupby("model", sort=False)[CV_METRICS]
    summary = grouped.mean().join(grouped.std().add_suffix("_std"))

    best = select_best(summary)
    wide = scores.pivot(index=["repeat", "fold"], columns="model", values="f1_macro")
    summary["f1_diff_to_selected"] = [float((wide[m] - wide[best]).mean()) for m in summary.index]
    summary["p_value_vs_selected"] = [
        np.nan if m == best else corrected_p_value((wide[m] - wide[best]).to_numpy(), folds)
        for m in summary.index]

    scores.to_csv(RESULTS_DIR / "cv_fold_scores.csv", index=False)
    summary.to_csv(RESULTS_DIR / "cv_summary.csv")
    pd.DataFrame(
        [{"model": n, "true": CLASS_ORDER[i], "predicted": CLASS_ORDER[j], "count": int(m[i, j])}
         for n, m in matrices.items() for i in LABELS for j in LABELS]
    ).to_csv(RESULTS_DIR / "cv_confusion_matrices.csv", index=False)
    plot_all_confusion_matrices(matrices)
    plot_cv_scores(scores, repeats, folds)
    return summary


def _heatmap(ax, cm, title):
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = np.array([[f"{norm[i, j]:.2f}\n({cm[i, j]:,})" for j in LABELS] for i in LABELS])
    sns.heatmap(norm, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=ax, annot_kws={"size": 9})
    ax.set(title=title, xlabel="Predicted VA group", ylabel="True VA group")


def plot_all_confusion_matrices(matrices: dict):
    MATRIX_DIR.mkdir(parents=True, exist_ok=True)
    cols = 3
    rows = int(np.ceil(len(matrices) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    for ax in axes.ravel()[len(matrices):]:
        ax.axis("off")
    for ax, (name, cm) in zip(axes.ravel(), matrices.items()):
        _heatmap(ax, cm, name)
        single, a = plt.subplots(figsize=(5.5, 5))
        _heatmap(a, cm, f"{name}\ncross-validated (out-of-fold) predictions")
        single.tight_layout()
        single.savefig(MATRIX_DIR / f"{slug(name)}.png", dpi=DPI, bbox_inches="tight")
        plt.close(single)
    fig.suptitle("Confusion Matrices of All Models (out-of-fold predictions, row-normalised)",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(VIS_DIR / "confusion_matrices_all_models.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_cv_scores(scores: pd.DataFrame, repeats: int, folds: int):
    order = scores.groupby("model")["f1_macro"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(data=scores, y="model", x="f1_macro", order=order, color="#a9cce3",
                showfliers=False, ax=ax)
    sns.stripplot(data=scores, y="model", x="f1_macro", order=order, color="#154360", size=3.5,
                  ax=ax)
    ax.set(title=f"Repeated Grouped Cross-Validation ({repeats} x {folds}-fold)",
           xlabel="Macro F1-score per fold", ylabel="Model")
    fig.tight_layout()
    fig.savefig(VIS_DIR / "cv_f1_distribution.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
