"""Compact, column-width figures for the IEEE report (built from the real result files)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix
from src.config import CLASS_ORDER, RESULTS_DIR, FIGURES_DIR, TARGET

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8})
BLUE = "#0b5ed7"
eda = json.load(open(RESULTS_DIR / "eda_summary.json"))

# 1 class distribution
fig, ax = plt.subplots(figsize=(3.4, 2.3))
cnt = eda["target_counts"]; pct = eda["target_pct"]
ax.bar(CLASS_ORDER, [cnt[c] for c in CLASS_ORDER], color=sns.color_palette("Blues_d", 4))
for i, c in enumerate(CLASS_ORDER):
    ax.text(i, cnt[c] + 800, f"{cnt[c]:,}\n({pct[c]:.1f}%)", ha="center", fontsize=7)
ax.set(xlabel="Visual acuity group (ETDRS letters)", ylabel="Number of visits", ylim=(0, 65000),
       title="Target class distribution (cleaned data)")
fig.tight_layout(); fig.savefig(FIGURES_DIR / "r_class_dist.png", dpi=300); plt.close(fig)

# 2 Spearman correlation with VA
sp = pd.Series(eda["spearman_with_VA"]).sort_values()
fig, ax = plt.subplots(figsize=(3.4, 2.6))
ax.barh(sp.index, sp.values, color=[BLUE if v > 0 else "#c0392b" for v in sp.values])
ax.axvline(0, color="k", lw=.6)
ax.set(xlabel="Spearman correlation with ordinal VA group", ylabel="Feature",
       title="Feature-target association")
fig.tight_layout(); fig.savefig(FIGURES_DIR / "r_corr.png", dpi=300); plt.close(fig)

# 3 model comparison
c = pd.read_csv(RESULTS_DIR / "model_comparison.csv", index_col=0).sort_values("f1_macro")
fig, ax = plt.subplots(figsize=(3.4, 3.0))
y = np.arange(len(c)); h = 0.27
ax.barh(y + h, c["f1_macro"], h, label="Macro F1", color=BLUE)
ax.barh(y, c["balanced_accuracy"], h, label="Balanced acc.", color="#6ea8fe")
ax.barh(y - h, c["accuracy"], h, label="Accuracy", color="#b6d4fe")
ax.set_yticks(y); ax.set_yticklabels(c.index); ax.set_xlim(0.3, 0.62)
ax.set(xlabel="Score on validation set", title="Model comparison (validation split)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig(FIGURES_DIR / "r_compare.png", dpi=300); plt.close(fig)

# 4 test confusion matrix (normalised, with counts)
p = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
cm = confusion_matrix(p["true"], p["predicted"], labels=CLASS_ORDER)
cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.4, 2.9))
sns.heatmap(cmn, annot=np.array([[f"{cmn[i,j]:.2f}\n({cm[i,j]:,})" for j in range(4)] for i in range(4)]),
            fmt="", cmap="Blues", vmin=0, vmax=1, xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER,
            cbar_kws={"label": "Row-normalised"}, ax=ax, annot_kws={"size": 7})
ax.set(xlabel="Predicted VA group", ylabel="True VA group", title="Random Forest - test confusion matrix")
fig.tight_layout(); fig.savefig(FIGURES_DIR / "r_cm.png", dpi=300); plt.close(fig)

# 5 GUI crops from real screenshots
im = Image.open(FIGURES_DIR / "gui_result.png")
im.crop((380, 60, 1320, 900)).save(FIGURES_DIR / "r_gui_form.png")
im.crop((380, 900, 1320, 1620)).save(FIGURES_DIR / "r_gui_result.png")
print("report figures done")
