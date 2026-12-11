# Direction A: what AnomalyCLIP still has, and what the saved maps already show

Status: research note, not an executed Part 3 result. Section 2 is measured on
existing Part 2 outputs (reproducible with
`part3/direction_a/existing_map_diagnostics.py`). Sections 3-5 are code-level
inventory and a pre-registered plan; nothing in Section 5 has been run here,
because the local Windows machine has no CUDA torch environment. The GPU side is
now specified separately: see `HARVEST_PLAN.md` (host, artifact schema, stages,
fidelity gates) and `harvest_schema.json`. No threshold, map, label or CSV was
modified by any of this work.

## 1. Why this belongs to Direction A

The course roadmap defines Direction A as "fuse patch features from multiple
DINOv2 layers or image scales ... test whether fine features improve tiny
scratches without increasing background false positives". Three facts, checked
against the pinned clone, make AnomalyCLIP a cheap place to test that idea:

* one forward pass can return patch tokens from any subset of the 24 layers, at
  no extra vision cost, and the code already fuses depth *inside* each layer
  (DPAM replaces the attention of layers 6-24 with V-V attention, so the layer-24
  token is the accumulation of 19 such blocks);
* the released training and test scripts use **one** layer, 24, at **518** input
  (`train.sh`, `test.sh`), so the course adapter's `[24]` is faithful to the
  release, and the only deviation in A0 is the shared 448 protocol;
* the released implementation *can* fuse four depths and its argparse default
  asks for them (`test.py:184`), but the shipped shell scripts never do.

So multi-depth fusion on top of AnomalyCLIP is a **new variant**, not a
restoration of something the prompts were trained on. It is still the cheapest
Direction A experiment available, because the tensors are already computed; it is
also riskier than it first looked, because nothing in the released training
supervised it. Section 4 rewrites that argument.

## 2. What the saved maps show (measured, read-only)

Macro over the six required categories. CLIP is the deterministic zero-shot
run; DINO is ViT-S/14 seed 42, 1-shot, as a reference point. All thresholds are
re-derived from the normal validation split per signal (target image FPR 5%,
the project's `method="higher"` quantile rule), never from test labels.

| Quantity (macro) | CLIP | DINO 1-shot s42 |
| --- | --- | --- |
| image AUROC, common map score | 0.9026 | 0.9408 |
| image AUROC, native image score | 0.8913 | 0.9324 |
| image AUROC, fixed 1:1 rank fusion of the two | **0.9215** | 0.9383 |
| Spearman(native, map) | 0.7726 | 0.9838 |
| Spearman(native, map), anomalous images only | 0.6797 | 0.9744 |
| Spearman(native, map), normal images only | 0.3723 | 0.9392 |
| decision disagreement between the two heads | 19.1% | 5.7% |
| recall at each head's own 5% calibration | 0.7000 (map) / 0.6983 (native) | 0.7917 / 0.7417 |
| test FPR at each head's own calibration | 0.0467 / 0.1017 | 0.0717 / 0.0617 |
| half-maximum area / GT area (median) | 4.0x | 7.2x |
| half-maximum area inside the mask (median purity) | 0.196 | 0.147 |
| pixel recall at the 1% pixel-FPR threshold (median) | 0.948 | 0.996 |
| normal-image pixel false-alarm rate (median) | 0.0072 | 0.0094 |
| median GT defect area | 0.23% of the frame | 0.23% |

Recall at the stored operating point, stratified by annotated defect area
(anomalies only, 600 images):

| GT area (fraction of 448x448) | n | CLIP map | CLIP native | DINO map | DINO native |
| --- | --- | --- | --- | --- | --- |
| < 0.002 | 307 | 0.528 | 0.629 | 0.648 | 0.590 |
| 0.002-0.005 | 133 | 0.850 | 0.752 | 0.917 | 0.910 |
| 0.005-0.010 | 51 | 0.961 | 0.824 | 1.000 | 0.941 |
| 0.010-0.020 | 62 | 0.887 | 0.758 | 0.903 | 0.774 |
| >= 0.020 | 47 | 0.872 | 0.787 | 1.000 | 1.000 |

Four observations, and one that is only suggestive.

1. **The two CLIP heads are not redundant.** Spearman 0.77 overall, 0.68 within
   anomalies and 0.37 within normal images, and the heads disagree on 19% of
   decisions. A fixed, untuned 1:1 rank fusion is +0.019 macro image AUROC over
   the map score and +0.030 over the native score. That is a diagnostic upper
   bound of what a calibrated gate (Direction D) could use, not a method: the
   weights were fixed a priori and nothing was tuned on test.
2. **The two DINO heads are redundant.** Spearman 0.98, disagreement 5.7%, and
   the same fusion is slightly *worse* (0.9383 vs 0.9408). The native top-1%
   patch score is almost the same statistic as the map top-1% score. Text-guided
   evidence is therefore a genuinely new channel only for CLIP.
3. **The saved maps are broad, not sharp.** Median GT area is 0.23% of the frame
   (~460 px, i.e. roughly two 14x14 patches at 448), yet the half-maximum
   response region covers about 4x the annotated area and only about 20% of it
   falls inside the mask. Pixel recall at the 1% pixel-FPR threshold is 0.95
   while the published pixel AP is 0.31: the response covers the defect but is
   not specific. Both methods upsample a 32x32 patch grid to 448 and then apply
   `gaussian_filter(sigma=4)` (`AnomalyDINO/src/utils.py:25-30`,
   `part2/benchmark.py:123`). Interpolation and smoothing cannot create detail
   the 14-px patch grid never had, which is exactly the limit Direction A
   attacks.
4. **The smallest defects are where CLIP's map is weakest**, and the only place
   where CLIP's *native* score beats its *map* score (0.629 vs 0.528 in the
   <0.2% bin). For DINO the ordering is the opposite. The two information
   channels fail on different images, which is again an argument for using both
   rather than averaging them away.
5. Suggestive only: DINO's median overshoot (7.2x) is larger than CLIP's (4.0x)
   while its purity is lower (0.147 vs 0.196). Extent ratios depend on the peak
   inside a broad response and on the mask's own size; do not read them as a
   ranking of the two methods' localisation quality.

## 3. Signal inventory: what the released model produces

Line references are to the pinned clone under `external/AnomalyCLIP/`.

| # | Signal | Produced at | Used by the course pipeline today | What it can buy |
| --- | --- | --- | --- | --- |
| E1 | Patch tokens from **any depth subset** (up to all 24), each `[1,1024,768]` after `ln_post` and `proj` | `AnomalyCLIP.py:284-296, 381-387`; requested via `features_list` | **Partly.** `part2/benchmark.py:120` passes `[24]`, which is what `train.sh`/`test.sh` also pass | Depth pyramid. Code support: argparse default `[6,12,18,24]` and a per-layer map **sum** (`test.py:97-109`); the released runs do not use them. Depth is already partly fused inside the layer-24 token by DPAM |
| E2 | **Dual-path tokens** per modified block: V-V (value-key) path and original-attention path | `AnomalyCLIP.py:71-94, 135-174` | **Partly.** `x[0]` (V-V) is kept as patch tokens, `x_ori`'s CLS is the image feature; the original-path *patch* tokens are computed and dropped | A second, more semantic patch stream at zero extra cost, plus a natural disagreement measure between "patch-aligned" and "semantic" evidence |
| E3 | Pre-projection 1024-d patch features (block output before `ln_post`/`proj`) | computed inside `AnomalyCLIP.py:381-387` but never returned | **No** | Higher-dimensional geometry before the 1024->768 squeeze; relevant if patch features are to be fused with DINO's 384-d distances |
| E4 | **Text depth states**: 8 layer-wise compound prompt blocks, 12 main context tokens, 2 final text embeddings | `prompt_ensemble.py:218-264`; `AnomalyCLIP.py:497-515` | **No.** Only the 2 final embeddings are used (`benchmark.py:110`) | Depth-matched image-text alignment (layer-d patches against depth-d text), prompt-token ensembles, and a text-side perturbation ensemble as an uncertainty proxy |
| E5 | **Two anchors per pixel**: cosine to the normal prompt and to the abnormal prompt | `model_load.py:230-235` | **Collapsed.** `benchmark.py:122-123` takes a 2-class softmax at t=0.07 then `(p_abn + 1 - p_norm)/2` | A signed margin map, a "still normal" consistency map for background suppression, and a saturation-free (logit-space) map |
| E6 | Global CLS image embedding (768-d) and the 2-way image posterior | `AnomalyCLIP.py:387`; `benchmark.py:121` | Yes as `native_score` | Category-agnostic embedding for calibration/clustering, nearest-normal retrieval, and gated fusion with DINO distances |
| E7 | Interpolated positional embedding -> arbitrary patch grid | `AnomalyCLIP.py:362-370` | **No** (fixed 448 -> 32x32) | 518 -> 37x37 and 672 -> 48x48 grids, i.e. 1.16x and 1.5x finer *relative* resolution, at 1.34x and 2.25x the vision cost |
| E8 | Attention affinity matrices (computed but not returned) | `AnomalyCLIP.py:76-79` | **No** | A free foreground/objectness mask, the standard alternative to PCA masking for cutting background false alarms (Direction B) |

Two precise details that are easy to get wrong:

* **The saved CLIP map is a posterior, not a margin.** Because the similarity is
  a 2-class softmax, `p_norm + p_abn = 1`, so
  `(p_abn + 1 - p_norm)/2 = p_abn`. The stored map is literally the abnormal-class
  probability; E5's two channels have already been merged and cannot be
  recovered from the saved `.npy` files. Any purity/logit experiment must go
  back to the cosines, and should also smooth in logit space: the current
  pipeline smooths a saturated posterior with `sigma=4` after bilinear
  upsampling.
* **The positional embedding is mutated in place.** `AnomalyCLIP.py:370`
  assigns `self.positional_embedding.data = cat([...interpolated...])`. A
  multi-scale experiment that changes the input size twice in one process will
  interpolate from an already-interpolated embedding. Reload the visual encoder,
  or save and restore the tensor, between scales.

## 4. What the released configuration actually is (this section corrects an earlier draft)

An earlier draft of this note claimed that the prompt learner was trained against
four layer maps and that the adapter used a quarter of it. That was wrong, and
the error is worth recording because it changes the framing of A1.

`train.sh` and `test.sh` both pass `--features_list 24 --image_size 518`. The
released checkpoints were therefore fit with a **single** patch-token stream
(layer 24) at 518 input, and the released test runs read them back the same way.
`train.py:89-100` does sum focal and dice over every layer in `features_list`, but
with `features_list = [24]` that loop has one element. The four-layer default
lives only in the argparse defaults (`test.py:184`), which the shipped scripts
override.

Consequences, all of which matter for Part 3:

1. **A0 is faithful, not lossy.** `part2/benchmark.py:120` passing `[24]` matches
   the released training configuration. Multi-depth fusion is a genuinely new
   variant and must be presented as one.
2. **Depth is not entirely absent.** `DPAM_replace(20)` swaps the attention of
   layers 6-24 for V-V attention (`AnomalyCLIP.py:345-353`), so the layer-24
   patch token already aggregates 19 blocks of patch-aligned mixing. Adding
   layer 6/12/18 tokens adds *parallel shallow evidence*, not "the missing
   depth".
3. **The real deviation in A0 is resolution.** The released regime is 518
   (37x37 grid); the course protocol is 448 (32x32). This is a legal protocol
   choice, but it means the adapter runs the checkpoint outside its training
   geometry, and A3 is partly a test of whether returning to 518 helps.
4. **A1 got riskier.** Nothing supervised the prompts for multi-depth fusion, so
   the cheap cost argument survives but the "it can only help" intuition does
   not. That is exactly why A1b/A1c (depth subsets and fusion rules, weights
   fixed a priori) are pre-registered next to A1a, and why a negative result is
   a publishable outcome for Part 3.

The cost argument itself is unchanged: one `encode_image` call can return every
requested layer, so a depth variant costs one cosine matmul and one interpolation
per extra layer, not another forward pass.

## 5. Pre-registered Direction A experiment matrix

Specification: `direction_a_spec.json` in this directory. Summary:

| Id | Change | Extra compute | Hypothesis to test |
| --- | --- | --- | --- |
| A0 | Current adapter: `features_list=[24]`, 448, posterior map, sigma 4 | 1.00x | Reference point |
| A1a | Four-depth set `[6,12,18,24]`, sum of maps (the argparse default, not the released run) | ~1.00x vision | Whether parallel shallow evidence raises pixel AP/AUPRO and half-max purity; a null result is plausible |
| A1b | Depth subsets `[12,18,24]`, `[18,24]`, `[6]`, `[6,12]` | ~1.00x | Which depth carries the tiny-defect signal |
| A1c | Fusion rule: sum (as in `test.py`) vs mean vs max vs rank-average, fixed a priori | ~1.00x | Whether a rule beats the sum without tuning |
| A2 | Keep the two cosines; map = margin, and smooth in logit space | ~1.00x | Purity/AP change without any new network |
| A3 | Input scales 448/518/672, fuse in map space | up to 2.25x | Finer relative resolution on small defects vs background FP cost |
| A4 | Coarse-to-fine: pass 1 at 448, crop a fixed window around the peak, pass 2 at 448 | ~1.3x | Test-time refinement; must be reported as such |

Non-negotiable controls, inherited from the project contract:

* same `experiment_protocol.json` geometry for the 448 variants, same test split,
  same 448x448 masks with nearest resize and `>0`;
* image threshold from normal validation only, target FPR 5%, strict `>`;
  pixel threshold from normal-validation pixels, target 1%;
* report image AUROC/AP/FPR, pixel AUROC/AP/AUPRO, plus the two diagnostics this
  note introduces (half-maximum purity, overshoot ratio) and per-defect-size
  recall, because a purity change is invisible in AUROC alone;
* report forward passes, wall time, peak allocated GPU memory and memory-bank
  size for every variant;
* if fusion weights are fitted rather than fixed, fit them on the normal
  validation split only and say so, and do not re-select the image threshold on
  the same split without noting the reuse;
* use `checkpoints/9_12_4_multiscale_visa/epoch_15.pth` (sha256 `415c5dcb...`)
  as the reported zero-shot configuration. The directory suffix names the
  **evaluation** dataset, not the training one: pairing `train.sh` with
  `test.sh` shows `_multiscale` is VisA-trained and MVTec-tested, while
  `_multiscale_visa` is MVTec-trained and VisA-tested. So the course adapter is
  correctly zero-shot on VisA, and the sibling `9_12_4_multiscale/epoch_15.pth`
  (sha256 `94ce202d...`) was trained on VisA and must never be used for a VisA
  result.

Pre-declared decision rules:

* A1 is accepted as an improvement only if macro pixel AP **and** AUPRO rise on
  the same six categories while the normal-image pixel false-alarm rate at the
  pre-calibrated threshold does not increase; a gain in AUROC alone is not
  enough, given observation 3 in Section 2;
* A3 is accepted only if its gain on the <0.2%-area bin is not paid for by a
  larger background false-alarm increase, which is the failure mode the course
  brief names explicitly;
* any variant that needs a new checkpoint, prompt fitting or adapter training
  moves out of Direction A into the explicitly-studied small-adapter category.

## 6. Open questions this note does not answer

* Whether the depth fusion of A1 actually helps on VisA at 448. The measurement
  above only shows the mechanism is present and the adapter is using a quarter
  of it.
* Whether CLIP patch tokens at different depths are mutually comparably
  normalised. AnomalyCLIP normalises each layer's patch features before the
  cosine, which makes naive feature concatenation (as opposed to map fusion)
  non-trivial; map-space fusion is the safe first step.
* Whether the 19% CLIP head disagreement is mostly saturation of the 2-class
  softmax. It can be tested without a GPU from the cosine maps once A2 exists.
