"""Exploratory data analysis: statistics + high-resolution figures."""
from __future__ import annotations
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import (AGE_COL, AGE_ORDER, BIOMARKERS, CATEGORICAL, CLASS_ORDER, ID_COL,
                     RESULTS_DIR, TARGET, TIME_COL, VIS_DIR)

DPI = 300
PALETTE = sns.color_palette("Blues_d", len(CLASS_ORDER))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12,
                     "legend.fontsize": 10, "figure.dpi": 100})
sns.set_style("whitegrid")


def _save(fig, name):
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(VIS_DIR / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def iqr_outliers(s: pd.Series) -> dict:
    s = s.dropna()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = int(((s < lo) | (s > hi)).sum())
    return {"q1": float(q1), "q3": float(q3), "lower": float(lo), "upper": float(hi),
            "n_outliers": n, "pct_outliers": round(100 * n / max(len(s), 1), 2)}


def run_eda(raw: pd.DataFrame, clean: pd.DataFrame, clean_log: dict) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"raw_shape": list(raw.shape), "clean_shape": list(clean.shape),
                     "cleaning": clean_log}
    summary["dtypes"] = {c: str(t) for c, t in raw.dtypes.items()}
    summary["missing_raw"] = {c: int(v) for c, v in raw.isna().sum().items()}
    summary["duplicates_raw"] = int(raw.duplicated().sum())
    summary["n_eyes_raw"] = int(raw[ID_COL].nunique())
    summary["visits_per_eye"] = raw.groupby(ID_COL).size().describe().round(2).to_dict()
    summary["describe_clean"] = clean[[TIME_COL] + BIOMARKERS].describe().T.round(2).to_dict("index")
    summary["outliers_iqr"] = {c: iqr_outliers(clean[c]) for c in BIOMARKERS}
    counts = clean[TARGET].value_counts().reindex(CLASS_ORDER)
    summary["target_counts"] = {k: int(v) for k, v in counts.items()}
    summary["target_pct"] = {k: round(100 * v / counts.sum(), 2) for k, v in counts.items()}
    summary["imbalance_ratio_max_min"] = round(float(counts.max() / counts.min()), 2)
    summary["categorical_counts"] = {c: clean[c].value_counts(dropna=False).to_dict()
                                     for c in CATEGORICAL + [AGE_COL]}

    # 1 target distribution
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.barplot(x=counts.index, y=counts.values, palette=PALETTE, hue=counts.index,
                legend=False, ax=ax[0])
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v:,}\n({100*v/counts.sum():.1f}%)", ha="center", va="bottom", fontsize=10)
    ax[0].set(title="Target Distribution (grouped_VA)", xlabel="Visual Acuity group (ETDRS letters)",
              ylabel="Number of visits", ylim=(0, counts.max() * 1.18))
    ax[1].pie(counts.values, labels=counts.index, colors=PALETTE, autopct="%1.1f%%", startangle=90)
    ax[1].set_title("Class Proportions (Imbalance Analysis)")
    _save(fig, "target_distribution.png")

    # 2 missing values (raw)
    miss = (raw.isna().mean() * 100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#c0392b" if v > 0 else "#2e86c1" for v in miss.values]
    ax.barh(miss.index, miss.values, color=colors)
    for i, v in enumerate(miss.values):
        ax.text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=9)
    ax.set(title="Missing Values per Column (original dataset)", xlabel="Missing values (%)",
           ylabel="Column", xlim=(0, max(miss.max() * 1.15, 1)))
    ax.invert_yaxis()
    _save(fig, "missing_values.png")

    # 3 feature distributions (log1p for skewed voxels)
    cols = [TIME_COL] + BIOMARKERS
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, c in zip(axes.ravel(), cols):
        v = clean[c] if c == TIME_COL else np.log1p(clean[c])
        sns.histplot(v, bins=50, color="#2e86c1", ax=ax, kde=False)
        ax.set(title=c if c == TIME_COL else f"log(1 + {c})",
               xlabel="days" if c == TIME_COL else "log voxel count", ylabel="Frequency")
    fig.suptitle("Numerical Feature Distributions", fontsize=15, y=1.01)
    _save(fig, "feature_distributions.png")

    # 4 categorical distributions
    cats = CATEGORICAL + [AGE_COL]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, c in zip(axes.ravel(), cats):
        order = AGE_ORDER if c == AGE_COL else None
        sns.countplot(data=clean, x=c, hue=TARGET, hue_order=CLASS_ORDER, order=order,
                      palette="Blues", ax=ax)
        ax.set(title=f"{c} vs {TARGET}", xlabel=c, ylabel="Count")
        ax.tick_params(axis="x", rotation=15)
        if ax is not axes.ravel()[0]:
            ax.get_legend().remove()
    axes.ravel()[0].legend(title=TARGET, loc="upper right")
    axes.ravel()[-1].axis("off")
    fig.suptitle("Categorical Feature Distributions by Visual Acuity Group", fontsize=15, y=1.01)
    _save(fig, "categorical_distributions.png")

    # 5 correlation heatmap (ordinal VA)
    d = clean[[TIME_COL] + BIOMARKERS].copy()
    for b in BIOMARKERS:
        d[b] = np.log1p(d[b])
    d = d.rename(columns={b: f"log_{b}" for b in BIOMARKERS})
    d["VA_ordinal"] = clean[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)})
    d["age_ordinal"] = clean[AGE_COL].map({a: i for i, a in enumerate(AGE_ORDER)})
    corr = d.corr(method="spearman")
    summary["spearman_with_VA"] = corr["VA_ordinal"].drop("VA_ordinal").round(3).to_dict()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, cbar_kws={"label": "Spearman correlation"}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation Heatmap (Spearman, log-transformed biomarkers)")
    _save(fig, "correlation_heatmap.png")

    # 6 outlier analysis
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), BIOMARKERS):
        sns.boxplot(y=np.log1p(clean[c]), color="#85c1e9", ax=ax, fliersize=1.5)
        o = summary["outliers_iqr"][c]
        ax.set(title=f"{c}\n({o['pct_outliers']}% IQR outliers)", ylabel="log(1 + voxels)")
    fig.suptitle("Outlier Analysis of OCT Biomarkers (IQR rule, log scale)", fontsize=15, y=1.02)
    _save(fig, "outlier_boxplots.png")

    # 7 feature relationships: biomarker vs VA group
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, c in zip(axes.ravel(), BIOMARKERS):
        sns.boxplot(data=clean.assign(v=np.log1p(clean[c])), x=TARGET, y="v", order=CLASS_ORDER,
                    palette="Blues", hue=TARGET, legend=False, ax=ax, showfliers=False)
        ax.set(title=c, xlabel="VA group", ylabel="log(1 + voxels)")
    fig.suptitle("Biomarker Volumes across Visual Acuity Groups", fontsize=15, y=1.02)
    _save(fig, "feature_relationships.png")

    # 8 VA vs time since baseline
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(data=clean, x=TARGET, y=TIME_COL, order=CLASS_ORDER, palette="Blues",
                hue=TARGET, legend=False, showfliers=False, ax=ax)
    ax.set(title="Days Since Baseline by Visual Acuity Group", xlabel="VA group",
           ylabel="Days since baseline")
    _save(fig, "days_vs_va.png")

    with open(RESULTS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary
