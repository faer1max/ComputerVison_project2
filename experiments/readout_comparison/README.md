# Readout comparison (separate branch)

This branch isolates image-level readout functions on the same frozen
AnomalyDINO patch grids. It does not change the main course protocol, retrain
any model, or alter a pixel map. The question is specifically:

> On the same 448-pixel DINO 1-NN patch-distance field, how do the global
> top-0.3% readout (with or without squaring) and the local 2×2 readout compare?
> Does the ordering change after the fixed DINO + CLIP image-score fusion?

Completed results are in [`RESULTS.md`](RESULTS.md).

The code labels `top03_sq` (square the distances, then average the largest 0.3%
of the 32×32 patch values) versus `local2x2` (maximum mean of a contiguous 2×2
window on the same raw patch grid) as the primary matched-field pair. The
project's earlier top-0.3% readout actually used the smoothed 448 map, so the
as-used comparison is `top03_sq_map` versus `local2x2`. `RESULTS.md` reports
both; the raw `top03_sq` control is much weaker and must not be mistaken for the
historical top-0.3% method. `top1` is the official AnomalyDINO readout and
serves as the baseline. The other entries isolate the tail fraction, the squared
transform, and the historical smoothed-map variant.

## What stays fixed

- Official VisA `1cls` split, the six course products, and all 960 test images.
- The first 20 normal training images as calibration; nested 1/2/4/8-shot banks
  drawn with seeds 0, 1, and 2 from the remaining normal training images.
- Frozen DINOv2 ViT-S/14 at 448 pixels, official foreground masking, eight
  reference rotations, exact 1-NN search, and the cached 32×32 patch grids.
- For the fusion setting, the fixed CLIP image scores and the existing 1:1
  calibration-standardized fusion. Only the DINO image readout is replaced.
- All 20 calibration normals calibrate each readout separately; no test label is
  used to choose a readout, tail fraction, or threshold.

The pixel map is never recomputed for a readout variant. Therefore image-only
readout changes leave pixel metrics untouched; this script reports image
metrics, and the main pixel results remain the reference.

## Readouts

| Name | Field | Image score |
| --- | --- | --- |
| `top1` | raw 32×32 patch grid | mean of the largest 10 distances (official AnomalyDINO) |
| `top1_sq` | raw 32×32 patch grid | same top-1% mean after squaring all distances |
| `top03` | raw 32×32 patch grid | mean of the largest 3 distances |
| `top03_sq` | raw 32×32 patch grid | same top-0.3% mean after squaring all distances |
| `top03_sq_map` | 448×448 smoothed map | square, bilinear resize, Gaussian σ=4, mean of the largest 603 pixels |
| `local2x2` | raw 32×32 patch grid | maximum mean of a contiguous 2×2 window |

`top03_sq_map` is the D8-style map readout at 448 pixels. It squares before
upsampling, uses the same interpolation and Gaussian smoothing as
AnomalyDINO's `dists2map`, and uses `ceil(448 × 448 × 0.003) = 603` pixels. It
is reported as a separate protocol variant, not as the matched patch-grid
comparison. In the earlier project notes, `top-0.3` was sometimes measured on
that smoothed map while 2×2 was measured on a raw patch grid; this branch makes
that difference explicit.

## Run

The script consumes the feature caches already written by
[`course_v2/forward.py`](../../course_v2/forward.py); it does not run an
encoder. From the repository root, with the same assets and VisA data as the
main protocol:

```powershell
$env:CVPROJECT_ASSETS = (Get-Location).Path
$env:CVPROJECT_DATA_ROOT = Join-Path (Get-Location) 'data/VisA'

# Only needed if the caches do not exist yet.
python course_v2/forward.py dino --output outputs/course_v2
python course_v2/forward.py clip --output outputs/course_v2

python experiments/readout_comparison/compare.py `
  --cache outputs/course_v2/full `
  --data-root data/VisA `
  --reference-csv results/course_v2/per_seed_category.csv `
  --output results/readout_comparison
```

`--settings dino` runs only the original AnomalyDINO setting; the default is
both `dino` and `fusion`. `--device cpu` is supported for a smoke test but is
slow for real grids. The optional `--reference-csv` check verifies that the
recomputed `top1` scores reproduce the committed per-seed DINO and fusion
results. The committed CSV is rounded to four decimals for AUROC and two
decimals for FPR/recall, so the check uses those published precisions. A
mismatch is recorded in `summary.json`, the main result files are still written,
and the command continues by default so cross-hardware score-scale differences
do not prevent reporting. Add `--fail-on-reference-mismatch` to make the check
fatal.

For a pipeline smoke test, use the same four queries as `forward.py --smoke`:

```powershell
python experiments/readout_comparison/compare.py `
  --cache outputs/course_v2/smoke --data-root data/VisA --smoke `
  --settings dino --output results/readout_smoke
```

## Outputs

`results/readout_comparison/` contains:

- `per_category.csv`: one row per category, seed, shot, setting, and readout,
  with image AUROC, image AP, calibration Q95 threshold, test FPR, and test
  recall.
- `macro.csv`: per-seed category means, then their mean and sample SD across
  seeds; the delta columns compare each readout with `top1` in the same setting.
- `pairwise.csv`: all readout pairs, `readout_a - readout_b`, for image AUROC and
  image AP. A positive delta means `readout_a` is higher. The primary pair is
  `top03_sq` minus `local2x2`. Confidence intervals are an exploratory cluster
  bootstrap over the 18 category × reference-seed units; the per-seed SD in
  `macro.csv` is the primary spread measure.
- `scores/<category>.npz`: test-image scores with shape
  `(seeds, shots, readouts, test images)` for each requested setting, plus the
  image names, labels, seed and shot lists, and readout names.
- `summary.json`: protocol, readout definitions, and the optional top-1%
  reproduction check.

All AUROC and AP values are fractions; multiply by 100 to read percentage
points. A readout change does not change the underlying patch map or any pixel
metric.

## Scope

- The 2×2 rule used here is fixed and is applied to the official DINO patch
  grid. A's publicly reported 2×2 gain was measured on its joint normal-statistic
  or peak map, so this is a matched readout comparison, not a reproduction of
  A's full pipeline.
- Only top-1%, top-0.3%, squared-distance, and 2×2 variants are included. No
  search over window sizes, tails, or thresholds is performed.
- No target-category labels, test labels, or new training are used to fit or
  select the readouts.
- Run this on its own branch; merge only after reviewing the generated
  comparison.
