# Direction A results so far: CLIP zero-shot cube harvested and gated

Status: execution in progress. Everything below was produced in this session on the
GPU host described in `HARVEST_PLAN.md` and evaluated locally on the Windows CPU.
The DINO family was still running when this note was written; the few-shot CLIP
family (F) needs the DINO masks and is queued behind it.

## 1. What was harvested (CLIP, family Z and the reference half of family F)

| Item | Count | Notes |
| --- | --- | --- |
| Query images | 1,284 | 324 normal validation + 960 test, six categories |
| Reference images | 143 | unique images from `part2/reference_selections.csv`, all normal fit rows |
| Input scales | 448, 518, 672 | one forward per image per scale |
| Total forwards | 4,281 | 1,427 images x 3 scales, no retries |
| Layers per image | 8 | `[3,6,9,12,15,18,21,24]`, both attention streams |
| Tokens dumped | 448 only | layer-24 V-V, float16, CLS excluded |
| Cube size | 3.42 GiB | transferred as one tar, sha256 `ed729f50...` |

Every record now carries `category`, `split`, `label`, `index`, `rel_path` and the
source `image_sha256` (amendment A1 of the plan), and top-level query records are
named by inventory index rather than by file stem. That change was forced by a real
defect found during the run: **47 test pairs share a stem across
`Data/Images/Normal` and `Data/Images/Anomaly`** (for example
`capsules/062.JPG` appears twice), so stem naming silently overwrote 47 records.
The index naming plus the per-record hash makes that impossible and detectable.

## 2. Fidelity gates

| Gate | What | Result |
| --- | --- | --- |
| G1 | rebuild the 960 test maps per six categories and diff against the published Part 2 maps | **pass**, max abs error 6.0e-5 (median 1.0e-6, p95 7.9e-6) |
| G2 | rebuild CLIP native image score | **pass**, max error 1.0e-6 |
| G5 | every record's `image_sha256` equals the inventory | **pass**, 1,284 records, 0 mismatches |
| G8 | cosines recomputed from the float16 `tok24` equal the stored cosines | **pass**, max 5.1e-5 |
| G4 | checkpoint and backbone hashes | recorded in `manifest/run_meta.json` |

The G1 tolerance is 1e-4 rather than 1e-6 because the Part 2 maps were produced on a
different GPU with a different torch build; the residual is float32 kernel noise,
not a pipeline difference. The independent confirmation is that the rebuilt A0 row
reproduces the published macro numbers exactly (below).

## 3. First Direction A results (image level, CPU, no tuning)

Macro over the six categories, thresholds calibrated on normal validation only
(95% quantile, strict greater-than), fusion before smoothing, one smoothing pass:

| Variant | Layers / scale | Image AUROC | Image AP | Test FPR |
| --- | --- | --- | --- | --- |
| A0 published path | layer 24, 448 | **0.9026** | 0.9491 | 0.0467 |
| A1a official depth sum | 6+12+18+24, 448 | 0.8932 | 0.9430 | 0.0606 |
| A1b | 12+18+24, 448 | 0.9033 | 0.9491 | 0.0533 |
| A1b | 18+24, 448 | **0.9039** | **0.9495** | 0.0517 |
| A1c mean (= A1a, monotone) | 6+12+18+24, 448 | 0.8932 | 0.9430 | 0.0606 |
| A1c max | 6+12+18+24, 448 | 0.9011 | 0.9486 | **0.0367** |
| A2 logit margin | 6+12+18+24, 448 | 0.8332 | 0.9082 | 0.0717 |
| A3 scale average | 6+12+18+24, 448+518+672 | 0.8752 | 0.9332 | 0.0483 |

A0 reproduces the published CLIP row to four decimals in every category, which is
the end-to-end sanity check for the whole rebuild.

Four observations, stated as measurements rather than conclusions:

1. **The official four-depth sum does not improve the zero-shot image score.** It
   costs 0.0094 macro AUROC. The damage is concentrated in capsules (0.9155 to
   0.8628) and pipe_fryum (0.9640 to 0.9068), while cashew improves (0.8696 to
   0.9246). The mean and the sum are the same ranking by construction, which the
   identical A1c row confirms.
2. **Layer 6 is the harmful term.** Dropping it recovers A0 and slightly exceeds it
   (12+18+24: +0.0007; 18+24: +0.0013). Layer 6 is the first block where DPAM turns
   on its V-V path, so it is the least refined of the four selected depths.
3. **Saturation is informative.** Replacing the two-class posterior with the raw
   cosine margin costs 0.07 AUROC. The softmax is not cosmetic; the model was
   trained with that temperature.
4. **Averaging scales hurts here.** The three-scale average loses 0.027 AUROC.
   Whatever the 518/672 passes add, it is not additive with the 448 evidence under
   an unweighted mean.

## 3b. Pixel level, same four rows

The pixel pass (pixel threshold = 99% quantile of normal-validation map pixels,
pixel AUROC/AP over all test pixels of a category) settles the hypothesis:

| Variant | Image AUROC | Pixel AUROC | Pixel AP | Pixel recall at 1% FPR | Test image FPR |
| --- | --- | --- | --- | --- | --- |
| A0 | 0.9026 | 0.9649 | 0.3126 | 0.6606 | 0.0467 |
| A1a (official sum) | 0.8932 | 0.9579 | 0.2776 | 0.5916 | 0.0606 |
| A1b (18+24) | **0.9039** | **0.9687** | **0.3176** | **0.6688** | 0.0517 |
| A1c max | 0.9011 | 0.9474 | 0.2826 | 0.5733 | 0.0367 |

Two facts worth recording:

* **A0 reproduces the published Part 2 CLIP numbers exactly**: image AUROC 0.9026,
  pixel AUROC 0.9649, pixel AP 0.3126. The rebuild, the metric code and the harvest
  are therefore the same pipeline that produced the released results, not a
  look-alike.
* **The depth fusion is a real trade, not a free win.** The official four-depth sum
  loses on both image and pixel metrics. Dropping layer 6 keeps a small, consistent
  gain on both (image +0.0013, pixel AUROC +0.0038, pixel AP +0.0050, recall at 1%
  pixel FPR +0.008). Whether that survives the three-seed / three-scale check and
  the size-stratified analysis is the next question; it is well inside the noise of
  a single split at k=0, so it must not be reported as an improvement yet.

Per-category pixel AP shows where the gain sits: pipe_fryum 0.3124 to 0.3346 and
fryum 0.2212 to 0.2334 improve, candle 0.3024 to 0.2740 degrades. The categories
that gain are the ones with the most small defects, which is the direction the plan
predicted, but one split cannot separate that from a seed effect.

## 3c. DINO depth axis and the CLIP few-shot memory branch

Both families were evaluated with the same evaluator, the same thresholds and the
same image score as Part 2, which is what makes the rows comparable.

| Method | k=1 | k=2 | k=4 | k=8 |
| --- | --- | --- | --- | --- |
| AnomalyCLIP zero-shot, layer 24 (A0) | 0.9026 | 0.9026 | 0.9026 | 0.9026 |
| CLIP-space memory only (M2, layer 24 tokens) | 0.9149 | 0.9226 | 0.9261 | 0.9388 |
| DINOv2 layer 12 (**the published baseline**) | **0.9438** | 0.9474 | 0.9580 | 0.9666 |
| DINOv2 layer 9 | 0.8872 | 0.8936 | 0.9034 | 0.9096 |
| DINOv2 layer 6 | 0.8435 | 0.8581 | 0.8777 | 0.8866 |
| Published Part 2 DINO (common score) | 0.9440 | 0.9473 | 0.9579 | 0.9665 |

Three results:

1. **The DINO row reproduces Part 2** to within 2e-4 at every k, so the DINO half
   of the cube and the evaluator are the same pipeline as the released results.
2. **Depth helps DINO monotonically**: layer 12 > layer 9 > layer 6 by a wide
   margin at every k (0.944 vs 0.887 vs 0.844 at k=1). For AnomalyDINO the last
   layer is not an arbitrary choice; earlier layers lose about 3 and 6 AUROC
   points. A naive multi-layer fusion that includes layer 6 has to beat that
   handicap first, which is worth testing but is not free.
3. **A CLIP-space memory bank built from the same k references beats zero-shot
   CLIP at every k** (0.9149 against 0.9026 at k=1, 0.9388 against 0.9026 at k=8)
   but stays below DINO with identical references (0.9438 / 0.9666). That is the
   first direct measurement of the user's hypothesis: the CLIP branch *can* use
   the shots, it just uses them less efficiently per reference than DINOv2 does.

## 3d. Fusion results: the text prior and the references, k by k

Fixed, pre-registered rules; both columns are standardised on the normal validation
split of their own group before fusion; three seeds averaged, six categories.

| Pair and rule | k=1 | k=2 | k=4 | k=8 |
| --- | --- | --- | --- | --- |
| CLIP zero-shot text only (A0) | 0.9026 | 0.9026 | 0.9026 | 0.9026 |
| CLIP memory only (M2) | 0.9149 | 0.9226 | 0.9261 | 0.9388 |
| text + CLIP memory, rank | **0.9320** | **0.9340** | **0.9369** | **0.9425** |
| text + CLIP memory, min | 0.9294 | 0.9334 | 0.9353 | 0.9448 |
| text + CLIP memory, mean | 0.9246 | 0.9264 | 0.9288 | 0.9346 |
| text + CLIP memory, max | 0.9032 | 0.9056 | 0.9068 | 0.9122 |
| DINO layer 12 only | 0.9438 | 0.9474 | 0.9580 | 0.9666 |
| text + DINO, rank | 0.9552 | 0.9569 | 0.9612 | 0.9641 |
| text + DINO, min | 0.9463 | 0.9502 | 0.9571 | 0.9626 |
| text + DINO, mean | 0.9467 | 0.9487 | 0.9526 | 0.9560 |
| text + DINO, max | 0.9304 | 0.9341 | 0.9376 | 0.9236 |

What this says about the original question:

* **The CLIP branch does gain from the shots, and keeping the text prior helps
  beyond the memory alone.** Memory only: 0.9149 at k=1. Memory plus the text axis
  with rank fusion: 0.9320 (+0.017 over memory, +0.029 over zero-shot). The gain
  survives to k=8 (0.9425).
* **But it never catches DINO with the same references** (0.9320 against 0.9438 at
  k=1, 0.9425 against 0.9666 at k=8). Adding the references to a CLIP-space memory
  does not make CLIP a better few-shot learner than DINOv2; it makes CLIP's own row
  stop being blind to the references.
* **The most accurate fused row is text+DINO at k=1** (0.9552, +0.011 over DINO
  alone), and the advantage decays to nothing by k=8 (0.9641 against 0.9666). That
  reproduces, with a different and equally untuned fusion rule, the decay curve
  measured earlier in `direction_d/fusion_gain_vs_shot.json` (+0.018 at k=1 to
  +0.004 at k=8). Two independent constructions agreeing on the shape is the
  strongest statement this session can make about the text prior: it substitutes
  for references when references are scarce, and stops mattering when they are not.
* **Rule choice matters more than k for the CLIP-space pair.** max fusion discards
  the gain entirely (it lets the noisier branch dominate), while rank and min keep
  it. That is a warning for any "adaptive gate" claim: an unweighted maximum is
  already a gate, and a bad one.

## 3e. DINO depth fusion (Direction A on the DINO side)

| Layers | Rule | k=1 | k=2 | k=4 | k=8 |
| --- | --- | --- | --- | --- | --- |
| 12 | single | 0.9438 | 0.9474 | 0.9580 | 0.9666 |
| 9+12 | mean | 0.9347 | 0.9400 | 0.9483 | 0.9558 |
| 9+12 | max | 0.9443 | 0.9478 | 0.9580 | 0.9661 |
| 6+9+12 | mean | 0.9268 | 0.9345 | 0.9461 | 0.9535 |
| 6+9+12 | max | 0.9423 | 0.9477 | 0.9582 | 0.9663 |

**No DINO depth fusion beats layer 12 alone.** Mean fusion dilutes with the weaker
layers; max fusion is statistically identical to the single layer. Together with the
single-layer rows (0.944 / 0.887 / 0.844 for layers 12 / 9 / 6 at k=1) this closes
the depth question for DINOv2 ViT-S/14 in this protocol, and it is a clean negative
result for the multi-layer half of Direction A.

## 4. Harvest completion and what remains

Everything on the GPU host is finished and the machine is idle:

| Job | Result |
| --- | --- |
| CLIP, three scales, 8 layers, 2 streams | 4,281 forwards, 1,284 + 143 records, 3.42 GiB, transferred with matching sha256 |
| DINO, layers 6/9/12, 12 configurations per category | 432 distance files, 1,195 mask caches, 40 min GPU (39 of them FAISS search), 255 MB, transferred |
| clipfs (CLIP-space memory, CPU on the host) | 144 files, 83 MB, transferred |

Known cosmetic gap: the per-image mask cache holds 1,195 of 1,284 entries because
six categories contain a Normal/x.JPG and an Anomaly/x.JPG with the same stem (47
pairs, plus variant effects), and that cache is still stem-named. Every distance
file carries its own mask array, so nothing downstream depends on the cache; it is
used only by the masked ablation of the CLIP memory, where those images currently
fall back to an all-ones mask. Fix if the masked ablation is ever reported.

Not done, by decision or by scope:

* the M4 prompt adapter (the decision was to look at M0-M3 first);
* the A4 coarse-to-fine pass;
* pixel-level metrics for the DINO / memory / fusion rows (only the A0-A3 rows have
  them so far), which is the largest remaining measurement and costs about 2 minutes
  per configuration;
* gate G7 (reference calibration must not move AUROC) needs M1, which has not been
  built yet.

## 5. Files

| Path | Content |
| --- | --- |
| `direction_a/harvest/` | the cube: `clip/`, `clip_scaled/s518`, `clip_scaled/s672`, `ref/`, `ref_scaled/`, `gpu_maps/`, `manifest/` |
| `direction_a/local/rebuild_maps.py` | map reconstruction and gates G1/G2/G8 |
| `direction_a/local/evaluate_variants.py` | the variant table and the metric code |
| `direction_a/local/variant_metrics_image.csv` | the eight rows in Section 3 |
| `direction_a/local/variant_metrics_pixel.csv` | the four rows in Section 3b |
| `direction_a/remote/harvest_clip.py` | GPU harvest, three scales, per-record hashes |
| `direction_a/remote/harvest_dino.py` | GPU harvest, multi-layer features, masks, distances |
| `direction_a/remote/clipfs_dist.py` | CPU CLIP-space distances from the stored tokens |

## 6. Next stage (planned, nothing executed)

Two follow-up studies are pre-registered and share one feature library:

* `DINO_AGGREGATION_PLAN.md` - aggregate the DINOv2 patch field into image-level
  features (percentiles, top-q means, the geometric-decay family `a_i t^i (1-t)`,
  calibrated areas, blob geometry), then combine them with fixed rules and with a
  learned combiner, split into two explicitly separated classes: simple thresholds with
  no fitting at all, and XGBoost trained on the other five categories (plan v2).
* `../direction_d/FUSION_D_STAGE2_PLAN.md` - the same machinery applied to the
  DINO + CLIP few-shot fusion, including the three-level (map / score / feature) study
  and the label-free adaptive gates.

Registry: `aggregation_spec.json`. Nothing below this line has been run.
