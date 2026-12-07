"""Paired tests for the single-model test-set comparison of the paper
"Adding a Self-Attention Bottleneck to nnU-Net for Liver Tumor Segmentation".

Reads the released per-case file, pairs the two arms case by case, and prints:
  - mean and median paired difference, paired bootstrap 95% CI (10000 resamples,
    seed 0), Wilcoxon signed-rank p, and the win/tie/loss counts;
  - the Holm-adjusted p values over the ten tests reported in the paper.

The ten raw p values of the paper are typed in below because the out-of-fold and
ensemble comparisons come from runs whose per-case files are not released here;
the single-model numbers are recomputed from the CSV, never typed in.

Usage:  python paired_tests.py [results/single_model_test_per_case.csv]
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PATH = sys.argv[1] if len(sys.argv) > 1 else "results/single_model_test_per_case.csv"
N_BOOT, SEED = 10000, 0
NN, HY = "nnU-Net", "Hybrid nnU-Net (ViT+gates)"


def paired(diff, label):
    diff = np.asarray(diff, float)
    n = len(diff)
    rng = np.random.default_rng(SEED)
    bs = rng.choice(diff, (N_BOOT, n)).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = wilcoxon(diff).pvalue
    lower, tie, higher = int((diff < 0).sum()), int((diff == 0).sum()), int((diff > 0).sum())
    print(f"[{label}] n={n} mean={diff.mean():+.4f} median={np.median(diff):+.4f} "
          f"95%CI[{lo:+.4f},{hi:+.4f}] wilcoxon p={p:.4f} "
          f"hybrid lower/tie/higher={lower}/{tie}/{higher}")
    return p


def holm(ps, labels):
    k = len(ps)
    order = sorted(range(k), key=lambda i: ps[i])
    running = 0.0
    print("\nHolm step-down over the ten tests reported in the paper")
    for rank, i in enumerate(order, start=1):
        running = max(running, min(1.0, ps[i] * (k - rank + 1)))
        print(f"  {labels[i]:58s} p={ps[i]:.3f}  adjusted={running:.3f}")


df = pd.read_csv(PATH)
fp = df.pivot(index="case", columns="model", values="fp_components")
dice = df.pivot(index="case", columns="model", values="dice")
positive = df.groupby("case").gt_empty.first() == 0

print(f"file: {PATH}  cases: {len(fp)}  tumor-positive: {int(positive.sum())}")
print("totals  false-positive components: nnU-Net "
      f"{int(fp[NN].sum())}  hybrid {int(fp[HY].sum())}")
print("        tumor Dice, 24 tumor-positive cases: nnU-Net "
      f"{dice.loc[positive.values, NN].mean():.4f}  hybrid {dice.loc[positive.values, HY].mean():.4f}\n")

p_fp = paired((fp[HY] - fp[NN]).values, "FP components per case, all 26 cases")
paired((fp[HY] - fp[NN])[positive.values].values, "FP components per case, 24 tumor-positive")
p_dice = paired((dice[HY] - dice[NN])[positive.values].values, "tumor Dice, 24 tumor-positive cases")

LABELS = [
    "out-of-fold tumor Dice, fold 1",
    "out-of-fold tumor Dice, fold 2",
    "out-of-fold tumor Dice, fold 3",
    "out-of-fold tumor Dice, pooled (53 tumor-positive cases)",
    "out-of-fold liver Dice (61 cases)",
    "test-set liver Dice, three-fold ensembles",
    "test-set tumor Dice, positive-only, three-fold ensembles",
    "test-set tumor Dice, all-case, three-fold ensembles",
    "test-set tumor Dice, positive-only, single models",
    "test-set false-positive components, single models",
]
PUBLISHED = [0.030, 0.124, 0.243, 0.806, 0.170, 0.002, 0.046, 0.122, p_dice, p_fp]
holm(PUBLISHED, LABELS)
