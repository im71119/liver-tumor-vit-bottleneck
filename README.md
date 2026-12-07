# Attention bottleneck in nnU-Net for liver tumor segmentation: released results

Artifacts for the paper *Adding a Self-Attention Bottleneck to nnU-Net for Liver Tumor Segmentation: A Reproducible Protocol and a Same-Case Test on LiTS*.

The paper compares nnU-Net with the same nnU-Net carrying a multi-head self-attention block in its bottleneck, on a case-level split of the LiTS training set. The hybrid replaces the bottleneck of nnU-Net's PlainConvUNet with a Transformer encoder and multiplies each of the five shallow skip connections by an additive attention gate gated by the Transformer output, which is what the per-case files label `Hybrid nnU-Net (ViT+gates)` and what `figures/architecture.png` draws. The headline result is a null one: no tumor-Dice difference survives correction for the number of tests, one liver-Dice difference does, and the hybrid produced fewer false-positive components in every setting counted.

This repository holds the case split, the per-case results of the comparison that could be paired, and the script that recomputes the paper's statistics from those results.

## What is here

| Path | What it is |
|---|---|
| `split/split.json` | The case-level split: the 26 held-out test cases, the three excluded cases, and the five cross-validation folds of the 102 development cases. |
| `results/single_model_test_per_case.csv` | Per-case results for one hybrid model and one nnU-Net model on the 26 held-out test cases: Dice, ground-truth and predicted tumor volume, lesion counts and false-positive components. |
| `results/single_model_test_per_case_6conn.csv` | The same rows plus the same counts under a six-connectivity component definition. |
| `scripts/paired_tests.py` | Recomputes the paper's paired tests from the per-case file: mean and median paired difference, paired bootstrap 95% confidence interval, Wilcoxon signed-rank p, win/tie/loss counts, and the Holm adjustment over the ten tests the paper reports. |
| `scripts/make_figures.py` | Rebuilds the two data figures of the paper (per-case Dice distributions and the paired scatter) from `results/single_model_test_per_case.csv`. Needs matplotlib. |
| `figures/` | The five figures of the paper: the architecture, the two figures rebuilt by `make_figures.py`, the lesion and false-positive counts, and the case overlays. |

## What is not here, and why

- **The training code.** Both arms are trained with an nnU-Net-derived trainer: the baseline is a subclass of nnU-Net's trainer that fixes the epoch budget, and the hybrid wraps the bottleneck of nnU-Net's PlainConvUNet in a Transformer encoder and adds attention gates to the skip connections. That code is not in this repository, and nothing here should be read as implying that it is. Nothing in the paper depends on it being public, but a reader who wants to retrain will have to write it from the description in Section 3 of the paper, and we would rather say that plainly than imply the code is here.
- **The scoring script that produced the per-case files.** It is not published either. The per-case files it produced are published in full for the 26 test cases.
- **Per-case files for the other comparisons.** The paper also reports out-of-fold comparisons over the 61 development cases of folds 1 to 3, and ensemble comparisons on the test set. Those per-case files are not released here. That is why the false-positive claim is tested only at the single-model level in the paper: the ensemble rows could not be paired, and the paper says so.

## Reproducing the numbers

```
pip install pandas numpy scipy matplotlib
python scripts/paired_tests.py
python scripts/make_figures.py
```

Expected output, from the released file: nnU-Net 147 false-positive components against 132 for the hybrid; mean paired difference -0.5769 components (95% CI -1.5385 to +0.3462), Wilcoxon p 0.4402, hybrid lower on 12 cases, tied on 6, higher on 8; tumor Dice 0.6177 against 0.5986 over the 24 tumor-positive cases, difference -0.0191 (95% CI -0.0662 to +0.0192), p 0.6231. The script then prints the Holm adjustment over the ten tests: liver Dice on the test set is the only comparison that survives, at 0.020.

The ten raw p values of the paper are typed into the script because six of the ten come from runs whose per-case files are not released; the four that come from the released file are recomputed and not typed in.

## The split

The 26 test cases were drawn once from the 131 LiTS training volumes with seed 42 and a 0.20 test fraction. Cases 48, 50 and 51 were excluded because their mask header disagrees with the image header. The five cross-validation folds were then drawn on the remaining 102 development cases with `KFold(5, shuffle=True, random_state=12345)` applied in ascending case order; folds 0 and 4 were never trained, so the cross-validation part of the study covers folds 1 to 3.

The fold assignment in `split/split.json` was checked against the released out-of-fold results: it reproduces all 61 of them exactly. The test set is a hold-out drawn before the folds and is not one of them.

## Data

LiTS, the Liver Tumor Segmentation Benchmark, is public: <https://competitions.codalab.org/competitions/17094>. No data is redistributed here.

## License

MIT, see `LICENSE`.
