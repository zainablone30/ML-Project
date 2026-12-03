"""Metrics and evaluation plots."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize

from .config import CLASS_ORDER, PIPELINE_FEATURES, RAW_FEATURES, VIS_DIR

LABELS = list(range(len(CLASS_ORDER)))
DPI = 300


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "quadratic_kappa": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
        # mean distance (in classes) between true and predicted VA group; lower is better
        "ordinal_mae": float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)))),
    }
    if y_proba is not None:
        m["roc_auc_ovr_macro"] = roc_auc_score(y_true, y_proba, multi_class="ovr",
                                               average="macro", labels=LABELS)
    return {k: float(v) for k, v in m.items()}


def report_text(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, labels=LABELS, target_names=CLASS_ORDER,
                                 digits=4, zero_division=0)


def plot_confusion_matrix(y_true, y_pred, title, fname="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_ORDER,
                yticklabels=CLASS_ORDER, ax=ax[0], cbar_kws={"label": "Count"})
    ax[0].set(title=f"{title}\nConfusion Matrix (counts)", xlabel="Predicted VA group",
              ylabel="True VA group")
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASS_ORDER,
                yticklabels=CLASS_ORDER, ax=ax[1], vmin=0, vmax=1,
                cbar_kws={"label": "Row-normalised (recall)"})
    ax[1].set(title=f"{title}\nConfusion Matrix (normalised)", xlabel="Predicted VA group",
              ylabel="True VA group")
    fig.tight_layout()
    fig.savefig(VIS_DIR / fname, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_roc(y_true, y_proba, title, fname="roc_curves.png"):
    yb = label_binarize(y_true, classes=LABELS)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    colors = sns.color_palette("Blues_d", len(LABELS))
    for i, name in enumerate(CLASS_ORDER):
        fpr, tpr, _ = roc_curve(yb[:, i], y_proba[:, i])
        ax.plot(fpr, tpr, color=colors[i], lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    macro = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=LABELS)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set(title=f"{title}\nOne-vs-Rest ROC (macro AUC = {macro:.3f})",
           xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(title="VA group", loc="lower right")
    fig.tight_layout()
    fig.savefig(VIS_DIR / fname, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(df: pd.DataFrame, suffix_title="validation set"):
    """df index = model name; columns include accuracy, precision_macro, recall_macro, f1_macro."""
    panels = [("accuracy", "Accuracy"), ("precision_macro", "Macro Precision"),
              ("recall_macro", "Macro Recall"), ("f1_macro", "Macro F1-score")]
    order = df.sort_values("f1_macro", ascending=False).index
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, lab) in zip(axes.ravel(), panels):
        vals = df.loc[order, col]
        sns.barplot(x=vals.values, y=list(order), palette="Blues_r", hue=list(order),
                    legend=False, ax=ax)
        for i, v in enumerate(vals.values):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
        ax.set(title=f"{lab} ({suffix_title})", xlabel=lab, ylabel="Model",
               xlim=(0, min(1.0, vals.max() * 1.15 + 0.02)))
        # individual files too
        f2, a2 = plt.subplots(figsize=(7.5, 4.5))
        sns.barplot(x=vals.values, y=list(order), palette="Blues_r", hue=list(order),
                    legend=False, ax=a2)
        for i, v in enumerate(vals.values):
            a2.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
        a2.set(title=f"{lab} Comparison ({suffix_title})", xlabel=lab, ylabel="Model",
               xlim=(0, min(1.0, vals.max() * 1.15 + 0.02)))
        f2.tight_layout()
        f2.savefig(VIS_DIR / f"{col}_comparison.png", dpi=DPI, bbox_inches="tight")
        plt.close(f2)
    fig.suptitle("Classification Performance Comparison of Candidate Models", fontsize=15)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "classification_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(pipe, X, y, title, fname="feature_importance.png",
                            n_rows=5000, seed=42):
    """Permutation importance on the *raw* input columns (post-hoc interpretation only)."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=min(n_rows, len(X)), replace=False)
    feats = PIPELINE_FEATURES if all(c in X.columns for c in PIPELINE_FEATURES) else RAW_FEATURES
    Xs, ys = X.iloc[idx][feats], np.asarray(y)[idx]
    r = permutation_importance(pipe, Xs, ys, scoring="f1_macro", n_repeats=5,
                               random_state=seed, n_jobs=1)
    imp = pd.DataFrame({"feature": feats, "importance": r.importances_mean,
                        "std": r.importances_std}).sort_values("importance", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(imp["feature"][::-1], imp["importance"][::-1], xerr=imp["std"][::-1], color="#2e86c1")
    ax.set(title=f"{title}\nPermutation Feature Importance (drop in macro-F1)",
           xlabel="Mean decrease in macro-F1", ylabel="Input feature")
    fig.tight_layout()
    fig.savefig(VIS_DIR / fname, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return imp
