# Readout comparison results

Full run: HPC A800-SXM4-80GB, torch 2.0.1+cu118, CUDA 11.8, branch commit
`eb8e4fe`, Slurm job `15046363`. The six VisA course classes, all 960 test
images, 1/2/4/8-shot references, and reference seeds 0/1/2 were evaluated. The
20 reserved normal training images calibrated each readout and each fusion
score independently. No feature encoder was trained and no test label selected a
readout or threshold.

The tables below are means of the per-seed six-category macro averages; the
`±` values are sample SDs over the three seeds. All numbers are image AUROC
percentages. Raw results are in [`per_category.csv`](../../results/readout_comparison/per_category.csv),
[`macro.csv`](../../results/readout_comparison/macro.csv), and
[`pairwise.csv`](../../results/readout_comparison/pairwise.csv).

## Baseline reproduction

The official `top1` rows are the reproduction check against
`results/course_v2/per_seed_category.csv` / `results/course_v2/macro.csv`
from the original RTX 4060 run.

| Top-1 baseline | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| DINO, published | 94.59 | 95.45 | 96.27 | 96.82 |
| DINO, this run | 94.57 | 95.46 | 96.26 | 96.83 |
| DINO + CLIP fusion, published | 95.43 | 96.02 | 96.71 | 96.96 |
| DINO + CLIP fusion, this run | 95.43 | 96.02 | 96.72 | 96.97 |

The macro baselines agree within 0.026 percentage points. The strict per-row
reference check does **not** pass in this HPC environment: it records 282
mismatches with maximum absolute errors of 0.0035 image AUROC, 0.0335 threshold,
0.06 test FPR, and 0.02 test recall. This is expected from the different
GPU/torch/CLIP build (A800, torch 2.0.1 here versus RTX 4060, torch 2.12 in the
original run). The paired readout comparison is internally consistent; absolute
threshold-calibrated FPR/recall should be regenerated on the target environment.
The full check is in [`summary.json`](../../results/readout_comparison/summary.json).

## DINO-only readouts

Matched-field tables use the same raw 32×32 DINO patch grid. The historical
top-0.3% readout is the smoothed 448 map (`top03_sq_map`); `top03_sq` is the raw
patch-grid control and is substantially weaker.

| Shots | top1 | top1_sq | top03 | top03_sq | **top03_sq_map** | **local2x2** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 94.57 ± 1.07 | 94.73 ± 0.98 | 93.71 ± 0.93 | 93.63 ± 0.89 | 94.89 ± 0.74 | 94.88 ± 1.07 |
| 2 | 95.46 ± 0.43 | 95.59 ± 0.33 | 94.75 ± 0.45 | 94.66 ± 0.44 | 95.51 ± 0.19 | 95.44 ± 0.32 |
| 4 | 96.26 ± 0.40 | 96.44 ± 0.44 | 95.87 ± 0.37 | 95.80 ± 0.34 | 96.41 ± 0.32 | 96.37 ± 0.25 |
| 8 | 96.83 ± 0.26 | 97.01 ± 0.25 | 96.64 ± 0.28 | 96.57 ± 0.29 | 96.96 ± 0.31 | 96.78 ± 0.19 |

## Fusion readouts

Only the DINO image readout changes; the CLIP image score and the 1:1
calibration-standardized fusion stay fixed.

| Shots | top1 | top1_sq | top03 | top03_sq | **top03_sq_map** | **local2x2** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 95.43 ± 0.40 | 95.42 ± 0.50 | 95.30 ± 0.45 | 95.11 ± 0.47 | 95.78 ± 0.43 | 96.07 ± 0.43 |
| 2 | 96.02 ± 0.17 | 96.11 ± 0.12 | 95.97 ± 0.03 | 95.85 ± 0.12 | 96.42 ± 0.16 | 96.58 ± 0.18 |
| 4 | 96.72 ± 0.34 | 96.88 ± 0.33 | 96.85 ± 0.30 | 96.79 ± 0.27 | 97.19 ± 0.24 | 97.18 ± 0.35 |
| 8 | 96.97 ± 0.28 | 97.07 ± 0.30 | 96.99 ± 0.26 | 96.94 ± 0.29 | 97.30 ± 0.22 | 97.29 ± 0.24 |

## Key paired comparisons

Each cell is `a - b` in percentage points, with the exploratory 95% bootstrap
interval over the 18 category × reference-seed units. A positive value means
`a` has higher image AUROC. The primary as-used comparison is
`local2x2 - top03_sq_map`; `local2x2 - top03_sq` is the matched raw-field control.

### DINO-only

| Comparison | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| local2x2 − top03_sq_map | -0.01 [-0.46, +0.46] | -0.07 [-0.28, +0.14] | -0.04 [-0.19, +0.10] | -0.18 [-0.38, +0.00] |
| local2x2 − top03_sq (raw field) | +1.24 [+0.45, +2.13] | +0.78 [+0.33, +1.24] | +0.56 [+0.25, +0.89] | +0.21 [-0.05, +0.47] |
| local2x2 − top1 | +0.31 [-0.32, +0.95] | -0.03 [-0.48, +0.46] | +0.10 [-0.16, +0.39] | -0.05 [-0.38, +0.33] |
| top03_sq_map − top1 | +0.32 [-0.17, +0.86] | +0.05 [-0.41, +0.55] | +0.15 [-0.12, +0.44] | +0.14 [-0.19, +0.47] |
| top1_sq − top1 | +0.16 [+0.00, +0.34] | +0.13 [-0.04, +0.32] | +0.18 [+0.05, +0.31] | +0.19 [+0.08, +0.29] |

### Fusion

| Comparison | 1-shot | 2-shot | 4-shot | 8-shot |
| --- | ---: | ---: | ---: | ---: |
| local2x2 − top03_sq_map | +0.28 [+0.05, +0.52] | +0.17 [+0.01, +0.34] | -0.01 [-0.21, +0.18] | -0.01 [-0.17, +0.17] |
| local2x2 − top03_sq (raw field) | +0.95 [+0.51, +1.43] | +0.74 [+0.41, +1.08] | +0.38 [+0.11, +0.67] | +0.35 [+0.12, +0.61] |
| local2x2 − top1 | +0.64 [+0.30, +0.99] | +0.57 [+0.28, +0.85] | +0.46 [+0.22, +0.71] | +0.32 [+0.08, +0.56] |
| top03_sq_map − top1 | +0.36 [+0.01, +0.67] | +0.40 [+0.01, +0.77] | +0.47 [+0.22, +0.72] | +0.33 [+0.14, +0.55] |
| top1_sq − top1 | -0.00 [-0.17, +0.14] | +0.09 [-0.08, +0.27] | +0.16 [+0.05, +0.28] | +0.10 [+0.02, +0.18] |

## Reading the result

1. **The raw patch top-0.3% is not the historical method.** `top03_sq` is much
   weaker than the smoothed-map `top03_sq_map` in DINO-only and fusion. Comparing
   `local2x2` only against `top03_sq` gives 2×2 an apparent 0.56–1.24 pp DINO-only
   win. Against the as-used `top03_sq_map`, that advantage is gone.
2. **2×2 is not clearly superior to the correct top-0.3% readout.** In DINO-only,
   the bootstrap interval for `local2x2 − top03_sq_map` includes zero at all four
   shots. In fusion, 2×2 is slightly better at 1/2-shot (+0.28/+0.17 pp,
   intervals just above zero), and the two are tied at 4/8-shot.
3. **Both readouts improve fusion over the official top-1% score.** In fusion,
   `local2x2` is +0.64/+0.57/+0.46/+0.32 pp over `top1`, and `top03_sq_map` is
   +0.36/+0.40/+0.47/+0.33 pp over `top1`; all intervals exclude zero. This is a
   readout-only candidate improvement for the frozen DINO + frozen CLIP path,
   with no backbone or target-label training. It needs confirmation on the
   original cache/environment before adopting it as a main result.
4. **The effect is not just a threshold shift.** The threshold-calibrated image
   AP table and the FPR/recall columns in `per_category.csv` show the same
   ranking pattern. At fusion 4-shot, for example, `local2x2` has 92.33% recall
   at 17.57% test FPR versus 90.61% at 18.06% for `top1`; at fusion 1-shot it
   has higher recall (89.22% vs 88.67%) but also higher FPR (17.93% vs 16.54%).
   Absolute operating points should be recalibrated in the target environment.
5. **`top1_sq` is a small separate effect.** Squaring the official top-1%
   distances helps DINO-only by 0.13–0.19 pp, but is not a substitute for the
   stronger fusion readouts.

## Scope and interpretation limits

- `local2x2` is applied to the official DINO raw 32×32 distance grid, not A's
  joint normal-statistic or peak map. The A result's larger 2×2 gain is not
  being reproduced here.
- `top03_sq_map` is the mapping/smoothing style of the D8 map readout at 448
  pixels. It is not a native-resolution D8 run.
- All readouts are fixed before evaluation. There is no window-size, tail, or
  threshold search; no target test label is used for fitting or selection.
- The bootstrap is an exploratory category × reference-seed cluster bootstrap;
  the primary spread measure is still the per-seed sample SD.
- The HPC environment did not reproduce the per-row published scores/thresholds
  exactly, although the macro top-1% baselines match. Rerunning the branch on
  the original caches is the clean confirmation step.
