# Direction D, stage 2: fusing DINOv2 and CLIP evidence in the k-shot setting

Status: **plan, not executed.** Written 2026-11-16 19:25. Stage 1 produced the
contribution curve and the CLIP-memory branch (`FEW_SHOT_CLIP.md`,
`DIRECTION_A_RESULTS.md` sections 3c-3d). This document pre-registers the fusion study
that follows from it, and reuses the feature library from
`part3/direction_a/DINO_AGGREGATION_PLAN.md` (task 1).

## 0. In one paragraph

Stage 1 measured that a zero-shot text prior adds ~0.011 image AUROC on top of k-shot
DINO at k=1, and nothing at k=8; worse, the fusion *loses* to DINO alone at k=8. This
stage asks where that goes wrong and whether it can be fixed without touching test
labels: complete the branch ablation (three streams, all pairs, the triple), compare
three places to fuse (map / score / feature), try four label-free adaptive gates whose
real test is whether they switch the CLIP weight off at k=8, quantify CLIP's marginal
value by dropping its feature group inside a leave-one-category-out learner, and test
the "text substitutes for references on small defects" claim at pixel level. ~1.5 h of
CPU compute, ~6 h including the write-up.

## 1. Where stage 1 stopped

Measured, macro over six categories, thresholds from normal validation only:

| k | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| CLIP zero-shot, layer 24 (text only) | 0.9026 | 0.9026 | 0.9026 | 0.9026 |
| CLIP memory only (M2) | 0.9149 | 0.9226 | 0.9261 | 0.9388 |
| text + CLIP memory, rank | 0.9320 | 0.9340 | 0.9369 | 0.9425 |
| DINOv2 layer 12 only | 0.9438 | 0.9474 | 0.9580 | 0.9666 |
| text + DINO, rank | **0.9552** | **0.9569** | **0.9612** | 0.9641 |
| text + DINO, max | 0.9304 | 0.9341 | 0.9376 | 0.9236 |

Three problems this stage has to fix, all visible in that table:

1. **The fusion loses at k=8.** text+DINO rank (0.9641) is below DINO alone (0.9666),
   so "combine CLIP and DINO" is currently a k<=4 story that degrades into a loss.
2. **The gain is partly an operating-point shift.** In the stage-1 z-variant the test
   FPR at the validation threshold rose from ~0.05 to 0.065-0.073, so part of the
   recall gain is bought, not earned. AUROC is threshold-free and the AUROC gain is
   real; the recall numbers are not comparable as printed.
3. **Only one fusion rule family was tried, and it was applied to image scores.** The
   map, the score and the feature vector are three different places to combine, and the
   choice changes what the fusion can preserve (localisation vs ranking).

## 2. The protocol discipline the report must keep

From `FEW_SHOT_CLIP.md` section 1, and it stays in force: every table says which
question it answers.

* **Q1 (best detector at k references).** Every branch may use the references. A CLIP
  branch that ignores them is leaving information on the table.
* **Q2 (how much a zero-shot text prior adds to visual memory).** CLIP stays zero-shot
  by construction; the k-dependence belongs to DINO alone.

A row is never presented without this label, because row "text only + DINO" and row
"text + CLIP memory + DINO" are answering different questions and their AUROCs are not
comparable as a ranking.

Frozen as before: 448 protocol, masks nearest `>0`, image threshold 95% quantile of
normal validation, pixel threshold 99%, AUPRO 8-connected/200 thresholds/0.30, seeds
42/43/44, nested references, frozen backbone. Nothing is selected on test labels; any
weight schedule that depends on k must be derived from validation normals, from the
reference side, or from the other five categories (and then labelled as Class L, the protocol change).

## 3. Assets already on disk

| asset | path | content |
| --- | --- | --- |
| DINO distances | `harvest/dino/dist` (+ `dist_layer/9,6`) | (n,1024) per (cat, seed, shot, split) |
| CLIP memory distances | `harvest/clipfs/dist` | (n,1024), 1 - max cosine to the nearest reference patch, layer 24 |
| CLIP text maps | `harvest/clip/<cat>/<split>/*.npz` | 8 layers x 2 streams of cosines + `tok24` (1024x768 fp16) |
| reference tokens | `harvest/ref/<cat>/*.npz` | same schema for the 143 references |

Two consequences worth stating:

* `tok24` is stored for **queries and references**, so *any* text anchor can be applied,
  and any CLIP-space per-reference distance can be computed, **on the local CPU**. Only
  a *new* anchor (tuned prompt) needs the GPU text encoder, which is exactly the
  deferred M4.
* DINO stores distances only, not features, so per-reference DINO structure needs the
  optional GPU dump (stage Y1, Section 9).

## 4. Stages

### Q0 - freeze the fusion inputs (no results)

Deliver a single `fusion_inputs.npz`-style contract per (category, seed, shot) holding:
the three image-score columns (text, memory, dino), their per-group validation z
statistics, the DINO/text/memory feature vectors from task 1, and the per-image keys
(index, rel_path, sha256, label). Same key order in every split, asserted by hash, so
the alignment bug class that cost the previous session 47 records cannot recur.

Blocking check: the three columns must reproduce stage-1 numbers to 1e-6
(text 0.9026, memory 0.9149/0.9226/0.9261/0.9388 at k=1/2/4/8, dino
0.9438/0.9474/0.9580/0.9666). If not, the pipeline changed; stop.

### Q1 - the 3x4 branch ablation, completed

Rows {text, CLIP memory, DINO} x k {1,2,4,8}, plus every pair and the triple, at the
image level, with a fixed rule set. This is the table stage 1 only half-filled: it holds
two of the three pairs, but neither the third pair (memory + DINO) nor the triple, and
it has no pixel-level columns.

Output: `local/fusion_grid.csv` (long: row, rule, k, category, seed, metrics).

New columns required in **every** fusion row from now on, so the operating-point
question stops being hidden:

* `auroc`, `ap` (threshold-free, primary);
* `test_fpr_at_val_threshold` and `recall_at_val_threshold` (the honest operating point);
* `recall_at_matched_fpr` - recall at the score threshold that gives 5% FPR on the test
  normals, reported as a *descriptive* matched-operating-point comparison, never used
  for selection. This is what separates "better ranking" from "looser threshold".

### Q2 - where to combine: map, score, or feature

The same pair/triple fused at three levels, with the a-priori rules only:

| level | operation | what it should preserve |
| --- | --- | --- |
| map | fuse the 32x32 grids (z-scored per stream from validation normals), then one aggregation | localisation / pixel AP |
| score | aggregate each stream to one number, then fuse | ranking / image AUROC |
| feature | concatenate the task-1 feature vectors, one combiner | best AUROC, worst interpretability |

Pre-registered prediction H-D2: map-level wins pixel AP, score-level wins image AUROC,
and the two differ by about 0.005 in each direction - a trade, not a winner. If one
level wins on both, that is a strong result and must be triple-checked (it usually
means one stream is dominating).

### Q3 - adaptive weights without test labels

Four gates, all pre-registered, all computable from data that is legal at deployment:

| gate | definition | what it assumes |
| --- | --- | --- |
| `G-none` | fixed 1:1 | the branches are equally informative at every k |
| `G-invvar` | w_b proportional to 1 / Var(validation-normal scores of b), normalised | the less noisy branch should count more |
| `G-loo` | for each branch, score a **held-out normal reference** against the bank built from the other k-1; w_b proportional to 1 / (mean LOO score of b), normalised | a branch that calls its own category's normals anomalous should count less |
| `G-sat` | w_CLIP proportional to the marginal novelty of the k-th reference under DINO (how much the new reference still explains), i.e. CLIP gets weight exactly while DINO is still saturating | CLIP substitutes for references, so its relative value tracks reference saturation |

`G-loo` needs per-reference distances: available for CLIP now from `tok24` on the CPU,
needs stage Y1 for DINO. `G-loo` is therefore first run CLIP-side only (weights from
CLIP's own LOO reliability, with DINO fixed at 1), which is already a meaningful test.

The real test of a gate is not whether it wins but whether **it switches itself off**:
at k=8, a working gate must approach w_CLIP -> 0, because that is what the data says.
A gate that keeps a positive CLIP weight at k=8 while the fixed fusion loses there has
failed, even if its macro number is fine.

### Q4 - the learned fusion (task 1's Class L, clearly labelled)

Reuse task 1's Class L verbatim: XGBoost 3.4.1 (installed under `part3/.deps`),
leave-one-category-out, calibrated features, nested hyperparameter choice,
label-permutation control. The feature vector
is the union {dino*, text*, clipfs*}. The scientific payload is the **feature-group
dropout** ablation: train with `clipfs*` removed, with `text*` removed, with `dino*`
removed, and report each group's marginal contribution at each k. That is the cleanest
available answer to "what does CLIP actually add to a few-shot DINO detector", and it
is a number, not an opinion.

Reported outside the protocol, next to the number: "trained on the other five VisA
categories with their anomaly labels".

### Q5 - localisation, and the defect-size claim

Stage 1 asserted that the text prior substitutes for references exactly on small
defects (`FEW_SHOT_CLIP.md` section 2, and the direction-A diagnostics). Nobody has
tested that at k>0 yet. Q5 produces, for the four best rows at each k:

* pixel AUROC, pixel AP, AUPRO;
* recall by annotated defect area, bins `[0, 0.002, 0.005, 0.01, 0.02, 1.0]`
  (`existing_map_diagnostics.py:bin_name`), macro over categories;
* normal-pixel FPR at the pre-calibrated pixel threshold.

Acceptance (spec rule): a row is an improvement over DINO at the same k only if macro
image AUROC **and** pixel AP rise, the <0.2% bin recall does not fall, and the
normal-pixel FPR does not rise. Plus the stage-2 statistical floor: |delta| >= 0.005,
paired bootstrap CI excluding 0, sign consistent in >= 5/6 categories or 3/3 seeds.

### Q6 - the deliverable table

One table that answers the user's question directly: for each k, the best row *inside*
the protocol, the best row *outside* it, and the marginal value of the CLIP side
(measured by feature-group dropout and by the difference between the triple and the
DINO-only row). Plus the contribution curve redrawn with the clean operating-point
columns.

### Q7 - write-up

`part3/direction_d/FUSION_RESULTS.md`: replaces the proposals in `FEW_SHOT_CLIP.md`
sections 3-5 with measurements, keeps the Q1/Q2 framing, and states the verdict per
prediction below. `FEW_SHOT_CLIP.md` itself is not rewritten; it is the stage-1 record.

## 5. Pre-registered predictions

| id | prediction | refuted by |
| --- | --- | --- |
| H-D1 | the triple beats the best pair at k<=2 and does not beat DINO alone at k=8 | the triple winning at k=8 by >= 0.005, or losing at k=1 |
| H-D2 | map-level fusion wins pixel AP, score-level wins image AUROC, both by ~0.005 | one level winning both |
| H-D3 | no label-free gate beats fixed 1:1 by >= 0.005; gates mostly reproduce the decay they were designed from | a gate winning by >= 0.01, or a gate that keeps CLIP weight at k=8 unchanged |
| H-D4 | Class L's gain over fixed rules is >= 0.005 at k=1 and within noise at k=8, and the CLIP feature group contributes < 0.003 marginal at every k | the CLIP group contributing more than the DINO group |
| H-D5 | the text prior's benefit concentrates in the <0.2%-area bin at k=1-2 and vanishes by k=8 | a uniform benefit across bins |

H-D3 and H-D4 are the load-bearing ones: they decide whether the answer to "combine
DINO and CLIP" is a method or a curve. Either outcome is publishable as a project
result; only the wording differs.

## 6. Budget

| stage | compute | wall clock |
| --- | --- | --- |
| Q0 | < 2 min | 0.5 h |
| Q1 | ~5 min (reuses task-1 features) | +0.5 h |
| Q2 | ~15 min (map-level fusion + smoothing) | +1 h |
| Q3 | ~20 min (per-reference CLIP distances on CPU) | +1.5 h |
| Q4 | ~10 min | +0.5 h |
| Q5 | ~40 min (16 configurations x ~2.5 min) | +1 h |
| Q7 | - | +1 h |
| total | ~1.5 h compute | **~6 h** |

Shares task 1's feature library, so running the two plans back to back costs about
10-11 h of wall clock, not 12.

## 7. Optional GPU stage

`Y1 - DINO patch features`: 1,284 queries + 143 references, layer 12 (and layer 6 for
the depth difference), fp16, ~2.2 GB, ~1,427 forwards. Unlocks per-reference DINO
distances (for `G-loo` and the nearest/second-nearest gap) and DINO-space
residualisation. Trigger: only if the CLIP-side `G-loo` result is non-trivial in Q3.

`M4 - prompt adapter`: still deferred by decision. It is the only option that changes
the text anchors, it needs gradients on the prompt only, and it must be labelled a
small adapter, never a zero-shot row. It is not part of this plan.

## 8. Stop rules

* If Q0's reproduction check fails, stop.
* If Q1 shows the triple never beating the best pair at any k, skip Q2's feature level
  and report the negative.
* If Q3's gates all land within 0.003 of fixed 1:1, report "the gate is not where the
  gain is" and put the effort into Q4/Q5 instead of adding a fifth gate.
* If Q5's matched-FPR column shows the stage-1 recall gain was entirely operating-point
  shift, correct `FEW_SHOT_CLIP.md` section 2's recall sentences with a dated note
  rather than silently leaving them.

## 9. Files

| path | role |
| --- | --- |
| `part3/direction_d/local/fusion_inputs.py` | Q0 contract and reproduction gate (new) |
| `part3/direction_d/local/fusion_grid.py` | Q1/Q2 rows and levels (new) |
| `part3/direction_d/local/fusion_gates.py` | Q3 gates, per-reference CLIP distances (new) |
| `part3/direction_d/local/fusion_learned.py` | Q4 Class L (XGBoost) and dropout ablation (new) |
| `part3/direction_d/local/fusion_pixel.py` | Q5 pixel/AUPRO/bins (new) |
| `part3/direction_d/local/fusion_grid.csv`, `fusion_gates.csv`, `fusion_learned.csv`, `fusion_pixel.csv` | results (new) |
| `part3/direction_d/FUSION_RESULTS.md` | the write-up (new) |
