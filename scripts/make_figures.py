"""Regenerates the two data figures of the paper from the released per-case file.

Figure: per-case tumor Dice for the two single models on the 24 tumor-positive
held-out test cases (box plot), and the paired scatter of the same cases.
Every number plotted comes from results/single_model_test_per_case.csv.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

NN, HY = "nnU-Net", "Hybrid nnU-Net (ViT+gates)"
df = pd.read_csv("results/single_model_test_per_case.csv")
pos = df[df.gt_empty == 0]
d = pos.pivot(index="case", columns="model", values="dice")
a, b = d[NN].values, d[HY].values
diff = b - a
p = wilcoxon(diff).pvalue
rng = np.random.default_rng(0)

# --- box plot -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
bp = ax.boxplot([a, b], widths=0.5, showfliers=False, patch_artist=False,
                medianprops=dict(color="#E07B39", lw=1.6))
for i, (vals, col) in enumerate(((a, "#4C8CBF"), (b, "#F2A65A")), start=1):
    ax.scatter(i + rng.uniform(-0.09, 0.09, len(vals)), vals, s=22, color=col,
               alpha=0.85, edgecolor="none", zorder=3)
    ax.scatter([i], [vals.mean()], marker="^", s=70, color="#2E7D32", zorder=4)
    ax.annotate(f"mean {vals.mean():.3f}  median {np.median(vals):.3f}",
                (i, 1.045), ha="center", fontsize=8.5)
ax.set_xticks([1, 2]); ax.set_xticklabels([NN, HY], fontsize=9)
ax.set_ylabel("Tumor Dice (per case)", fontsize=9)
ax.set_ylim(0, 1.08); ax.tick_params(labelsize=8.5)
ax.set_title("Per-case tumor Dice, held-out test set", fontsize=10)
fig.tight_layout()
fig.savefig("figures/dice_box.png", bbox_inches="tight"); plt.close(fig)

# --- paired scatter -------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=300)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.scatter(a, b, s=40, color="#4C8CBF", edgecolor="none", zorder=3)
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_xlabel("nnU-Net Dice", fontsize=9); ax.set_ylabel("Hybrid nnU-Net (ViT+gates) Dice", fontsize=9)
ax.tick_params(labelsize=8.5)
above = int((diff > 0).sum()); below = int((diff < 0).sum())
ax.set_title(f"Paired per-case tumor Dice, held-out test set\n"
             f"mean diff {diff.mean():+.3f}, Wilcoxon p = {p:.2f} (n = {len(diff)}); "
             f"above diagonal {above}, below {below}", fontsize=9)
fig.tight_layout()
fig.savefig("figures/paired_scatter.png", bbox_inches="tight"); plt.close(fig)
print(f"dice box and paired scatter written; mean {a.mean():.4f} vs {b.mean():.4f}, p {p:.4f}, above {above} below {below}")
