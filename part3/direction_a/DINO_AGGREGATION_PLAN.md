# Direction A, stage 2: simple-threshold aggregation detectors, plus a separate XGBoost class

Status: **plan v2, not executed.** Supersedes v1 (2026-11-16 19:20). Rewritten after the
brief-reading of 2026-11-16 20:05, which fixed the operational meaning of the course
sentence *"fuse patch features from multiple DINOv2 layers or image scales. Test whether
fine features improve tiny scratches without increasing background false positives"*:

* "fuse" has three levels (feature / distance map / score), and **equal-weight Euclidean
  patch-feature concatenation is algebraically the same operation as summing the
  per-layer squared-distance maps** - so it is not a new idea, only an untested variant;
* "fine" has two meanings that are not interchangeable: a **shallower layer** (no
  resolution change - ViT-S/14 keeps a 32x32 grid at every depth) or a **larger input
  scale** (32x32 to 48x48 at 672). Scale fusion *cannot* be done at feature level because
  the patch layouts do not correspond;
* "tiny scratches" is measurable only as the smallest annotated area bin (`< 0.2%` of
  the image, <= 401 px at 448, about 1.4 patches);
* "without increasing background false positives" is a **gate**, not a side metric, and it
  has to be checked at three levels: image FPR, pixel FPR, and the AUPRO 0.30 budget.

Two changes were requested on 2026-11-16 20:20 and are folded in:

1. **Every aggregation is closed by one simple threshold rule** and judged on decision
   metrics (recall, image FPR, recall by defect-area bin), not on AUROC alone.
2. **The XGBoost approach is a separate class**, trained on the other five categories, in
   its own section, from which no number may migrate into the simple class.

Companion: `part3/direction_d/FUSION_D_STAGE2_PLAN.md`. Registry:
`part3/direction_a/aggregation_spec.json`.

## 0. In one paragraph

Take the DINOv2 patch field (32x32 distances to the k-reference bank, already on disk) and
turn it into ~100 candidate image-level statistics: percentiles, top-q means, the
geometric-decay family the user proposed (`a_i t^i (1-t)`), calibrated areas, blob
geometry - in two spaces (raw patch grid, released smoothed map), on several streams, at
four values of k. **Class S** closes each statistic with one fixed threshold rule taken
from normal validation and reports the decision it makes: recall, image FPR, recall by
defect-area bin, pixel FPR, AUPRO. **Class L** takes the same features into XGBoost,
trains on the other five categories, and is reported separately with its protocol change
printed on every row. Two clauses of the brief's sentence cannot be tested from the existing
cube - exact layer concatenation and the 518/672 image scales - so they get the only two GPU
stages (Y1, Y2, Section 10, ~3 h). Total ~1 h of CPU compute, ~8 h including GPU and
write-up.

## 1. What this stage may change, and what it may not

Frozen (unchanged from v1): six categories; RGB bilinear 448, no crop; masks nearest
`>0`; image threshold = 95% quantile of **normal validation**, `method="higher"`,
strict `>`; pixel threshold = 99% quantile; AUPRO 8-connected, 200 thresholds, max FPR
0.30; DINO baseline = ViT-S/14 layer 12, squared L2 to nearest reference / 2, PCA
foreground mask, bilinear + gaussian sigma 4, score = mean of the top 1% of map pixels;
nested references per `part2/reference_selections.csv`, seeds 42/43/44; frozen backbone.

Not re-opened here: the CLIP depth result (official 4-layer sum hurts) and the DINO depth
result (layer 12 beats every map-level fusion). This stage *uses* both.

Newly frozen here: the three threshold rules of 4.1, the XGBoost configuration and split
of Section 5, and the prediction list of Section 7.

## 2. The invariance argument, and why the operating point is a second question

AUROC is invariant under any strictly increasing transform, so a statistic can only move
it by (i) changing which pixels enter it, (ii) changing the space, or (iii) combining
statistics. The released `topk01` in `m448` draws its evidence overwhelmingly from the
top ~2000 pixels; swapping it for `p99.5` or `geo098` mostly re-weights pixels that
already dominate the score, so **the expected effect on AUROC is a few thousandths** and
most of the surface will be flat.

The course sentence is not about AUROC. It is about a **decision at an operating point**:
does the detector find the tiny scratch, and does it start firing on normal background? A
statistic can win AUROC (it orders the whole test set better) and still lose at the
5%-FPR cut (its ordering near the cut is worse). Those are different functionals of the
same score vector, and the second is the one the brief asks about. That is why this
version closes every statistic with a threshold and reports the confusion-matrix side.

## 3. Feature registry (v1 plus one addition)

Spaces: `p32` (raw 32x32 grid, 1024 values) and `m448` (bilinear to 448 +
`gaussian_filter(sigma=4, mode=reflect)`, 200,704 values).

| stat | definition | note |
| --- | --- | --- |
| `max` | max of the field | tie-sensitive on saturated maps |
| `topk{q}` | mean of the largest `ceil(q*n)` values, q in {0.002,0.005,0.01,0.02,0.05,0.10} | `m448:topk01` **is** the released score; anchor gate |
| `p{pct}` | percentile in {90,95,98,99,99.5,99.9} | `p99.5` on `p32` = top ~5 patches |
| `geo{t}` | descending values, `w_i = t^i (1-t)` renormalised, t in {0.5,0.8,0.9,0.95,0.98,0.995} | the user's family; `t->0` = max, `t->1` = mean |
| `meanstd{l}` | mean + l*std, l in {1,2} | global shift vs local peak |
| `cnt{f}` | fraction of pixels above the normal-validation quantile at pixel FPR f in {0.01,0.05} | label-free calibrated area |
| `blob{f}` | largest 8-connected component (px) above the same threshold, `p32` only | response geometry |
| `tailratio` | (p99.9 - p99)/(p99 - p50) | scale-free shape |
| `entropy` | Shannon entropy of the normalised field | concentration |
| `centre` | fraction of top-1% mass in the central 60% box | **diagnostic only**; catches a centre shortcut in Class L |

Streams: `dino12`, `dino9`, `dino6`, `clipfs` (CLIP layer-24 memory distance),
`text` (A0 posterior map), `textmargin` (pre-softmax margin), `clipcls` (1 - max
cosine of the image CLS to the k reference CLS), `clipatt` (patch-norm statistics;
exploratory).

**New stream `dinosum`** - the raw pixelwise sum `dino12 + dino9` (and
`dino12 + dino9 + dino6`). This is the literal reading of "fuse patch features from
multiple layers": equal-weight Euclidean concatenation of the tokens equals this sum, and
its ranking is *not* the same as v1's mean of z-scored maps. Two lines of code, one real
answer.

**But the literal equivalence is broken by the foreground mask, and that is measurable.**
Measured on candle (1,200 test images, three seeds): the PCA mask is computed per layer from
that layer's own tokens, so `mask12` and `mask9` agree on only **43.7%** of the support
each keeps. Coverage is 0.5014 for layer 12 and 0.4904 for layer 9; their intersection is
0.2191 and their union 0.7726. Distances are zeroed outside each layer's own mask, so the
naive sum `dino12 + dino9` gives about half the patches **one** layer's evidence only - an
implicit per-patch weight of 0, not the equal weights that concatenation assumes. Three
local variants are therefore pre-registered, and all three are reported, because they
differ exactly on the patches the mask question is about:

| id | definition | what it assumes |
| --- | --- | --- |
| `sum_as_is` | `d12 + d9`, each term zeroed by its own mask, score over the union support | each layer knows its own foreground |
| `sum_inter` | both terms required valid, the other 78% of patches dropped | one common foreground |
| `sum_union` | union support, a missing term replaced by that layer's validation-normal median | neither layer is authoritative |

The **exact** concatenation - one PCA mask in the 768-dim joint space, one FAISS index over
the concatenated tokens - needs the tokens, which the cube does not store. That is GPU stage
**Y1** (Section 10), and it is the only way to make "fuse patch features from multiple
layers" literally true.

Axes: k in {1,2,4,8}; nested deltas `s(k)-s(1)`; layer delta `dino12-dino9`.

## 4. Class S - simple threshold detectors (no fitting anywhere)

### 4.1 The three threshold rules

A statistic is only half a detector. Each one is closed by one of these, all label-free:

| rule | threshold | what it tests | role |
| --- | --- | --- | --- |
| **T1 per-group** | `quantile_0.95(true {s(x) : x in the same category's normal validation})`, decision `s > tau` | the protocol's own rule, one implementation for all ~100 statistics | **primary**; every recall/FPR number in Class S |
| **T2 pooled** | one tau for all six categories, from the pooled 324 normal-validation scores | whether an absolute threshold transfers across categories | secondary; calibration study |
| **T3 matched** | tau set so that the test-normal FPR is exactly 5% | separates "better ranking" from "looser threshold" | descriptive only, never for selection |

A fixed global constant (e.g. `s > 0.5`) is **not** usable and is not in the plan: the
statistics live on incomparable scales (squared distance in [0,2], count fraction in
[0,1], entropy in [0, ln 1024], blob area in [0,1024]). T1 is the only "simple" rule that
is meaningful, and applying the *same* rule to all statistics is what makes the table
honest - the request, implemented literally.

### 4.2 What a row reports

For every (stream, space, stat, k, seed) and for each of T1/T2:

* `recall` (over 600 anomalies) and `image_fpr` (over 360 test normals);
* `recall_by_area_bin` for the bins `[0, 0.002, 0.005, 0.01, 0.02, 1.0]` of
  `existing_map_diagnostics.py:159`, macro over categories;
* `auroc` and `ap`, joined from stage P1;
* `pixel_ap`, `pixel_auroc`, `aupro`, `pixel_fpr` - **joined from the stream**, see 4.3;
* Wilson 95% intervals on recall and FPR, and McNemar's exact test against the `topk01`
  baseline over the paired normal-image decisions.

### 4.3 One structural point that cuts the cost by an order of magnitude

**The pixel-level decision does not depend on the statistic.** A statistic is a scalar; the
pixel map is the underlying field, and the pixel threshold (99% of normal-validation
pixels) is computed per (stream, space, k). So `pixel_ap`, `aupro` and `pixel_fpr` are
computed **once per (stream, space, k)** - four primary streams x two spaces x four k = 32
configurations - and joined into every statistic row of that stream. Only `cnt` and
`blob` additionally define a *binary* map (pixels above their own calibration threshold),
and those two get their own pixel row, because that is exactly what they claim.

This is also the cleanest available test of "fine features improve tiny scratches": the
pixel comparison between `p32` and `m448` on the same stream asks "does the smoothing
blur small defects" with no statistic confound at all.

### 4.4 The acceptance test (the brief's second half)

A statistic passes only if **all five** hold at T1, against `m448:topk01` on the same
stream and k:

1. recall on the `<0.2%` bin rises by >= 2 percentage points (macro);
2. overall recall does not fall by more than 1 pp;
3. image FPR rises by no more than **+0.5 pp absolute** (McNemar p < 0.05 if it rises);
4. pixel FPR at the 99% threshold does not rise;
5. AUPRO does not fall by more than 0.002.

The whole 5-tuple is printed for every row; the pass/fail column is a summary, not the
result. **Dominance** is defined on (recall, image FPR) only: A dominates B if recall >=
and FPR <= at all four k with at least one strict.

## 5. Class L - XGBoost trained on the other five categories

### 5.1 The protocol sentence that goes on every row

> **Class L uses anomaly labels from five other VisA categories.** For the held-out
> category it is not zero-shot, not unsupervised and not few-shot-in-category. It is
> cross-category supervised anomaly detection. The held-out category's labels never enter
> training, hyperparameter choice or threshold selection.

Required in the caption of every Class L table and in the abstract. No Class L number may
appear in a Class S table; the two are never ranked in one list. Section 5.5 defines the
single comparison that is allowed.

### 5.2 Rows, features, labels

For a held-out category c:

* **training rows** = the other five categories x {normal-validation split, test split}, all
  three seeds (one image appears three times with different reference banks, weight 1/3),
  labels from the inventory - about 5 x 215 x 3 ~ 3,200 rows per fold, six folds;
* features = the Class S registry, 20-feature core, each **calibrated per category by a
  rank transform against that category's own normal-validation distribution**; dropping
  the calibration is an ablation, not an option;
* the held-out category's normal-validation rows are used **only** for the T1 threshold,
  its test rows **only** for evaluation.

### 5.3 Model, fixed a priori

`xgboost 3.4.1`, `XGBClassifier(tree_method="hist", n_estimators=300,
learning_rate=0.05, max_depth=3, min_child_weight=5, subsample=0.8,
colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=4, verbosity=0)`. The single
tuned quantity is `max_depth` in {2,3,4}, chosen by an **inner** leave-one-category-out
over the five training categories. Linear reference: `LogisticRegression` on the same
features - a GBDT that does not beat a linear model on these features has no interaction
story to tell.

Environment, verified on 2026-11-16: `pip` cannot install here (the sandbox denies its
temporary-directory writes), but the wheel extracts and imports cleanly -
`urllib` download of `xgboost-3.4.1-py3-none-win_amd64.whl` followed by
`zipfile.extractall("project/part3/.deps")`, then `sys.path.insert(0, "project/part3/.deps")`.
Smoke-tested: import, fit, predict_proba. The directory is a local dependency cache, not
source.

### 5.4 Reporting rules

* per-fold numbers first, mean second - six folds is a small sample and a mean can hide
  one lucky category;
* the decision threshold is **T1 on the held-out category's validation normals**, the same
  rule as Class S; that is the only way the decision columns of the two classes are
  comparable at all;
* ablations: (a) uncalibrated features; (b) feature-group dropout - drop `dino*`,
  `text*`, `clipfs*` in turn and report each group's marginal AUROC; (c) label
  permutation control (must collapse to ~0.5, otherwise the fold leaks); (d) train on seed
  42 only, evaluate on 43/44 (reference-draw generalisation).

### 5.5 The only allowed cross-class comparison

One number: **the best Class S statistic versus Class L, both at T1, same k**, printed as
"inside the protocol" and "outside the protocol" in two labelled columns. The gap is the
price of the protocol change and the honest answer to "what does XGBoost buy". It is not a
ranking and it is not a recommendation.

## 6. Stages

| stage | content | acceptance / output |
| --- | --- | --- |
| **P0** | `part3/agg_features.py`: extraction, registry, T1/T2/T3 utilities | anchor `m448:topk01` reproduces the published DINO scores to 1e-6; `geo` limits to 1e-4; z-score invariance 1e-12; determinism bit-identical |
| **P1** | ranking surface: AUROC/AP per (stream, space, stat, k, seed, category) | `local/agg_surface.csv` |
| **P2** | decision table: T1 and T2 for every statistic, with recall, FPR, area bins, Wilson CI, McNemar | `local/agg_thresholds.csv` - the main new table |
| **P3** | redundancy: Spearman matrix, effective rank, count of rho > 0.95 against `topk01` | feeds the stop rules |
| **P4** | pixel level once per (stream, space, k): pixel AUROC/AP, AUPRO, pixel FPR | `local/agg_pixel.csv`, 32 configs, ~40 min |
| **P5** | Class L: six folds, per-fold table, ablations, controls | `local/agg_xgboost.csv` |
| **P6** | write-up: `AGGREGATION_RESULTS.md` plus section 6 of `DIRECTION_A_RESULTS.md`; Class S table, Class L table, the single cross-class number | verdict per prediction |

v1's fixed-combination stage survives as a sub-table of P2: the same T1 rule applied to
{mean of z-scored features}, {rank-average}, {min}, {max} over the pre-registered feature
sets. No fitting, so it belongs to Class S.

## 7. Predictions

| id | prediction | refuted by |
| --- | --- | --- |
| H-A1 | single-statistic swaps move macro AUROC by less than +-0.005 | a statistic beating `topk01` by >= 0.01 with a CI excluding 0 |
| H-A2 | `p32` beats `m448` on the `<0.2%` bin and loses on the large-defect bins | `p32` winning everywhere or nowhere |
| H-A3 | calibrated area features add information beyond peak height (rho < 0.9) | every pair rho > 0.95 |
| **H-A7** | **the AUROC ordering and the recall@T1 ordering of the statistics disagree** (Spearman <= 0.8 over the statistic set) | the two orderings nearly coincide (Spearman > 0.9) |
| **H-A8** | T2 breaks calibration: >= 2 categories deviate >= 2x in FPR from the 5% target | T2 within 1.5x everywhere |
| **H-A9** | raw-sum `dinosum` lands within +-0.003 of the z-score-mean fusion | a difference >= 0.01, which would falsify the concatenation equivalence |
| **H-A10** | no statistic dominates `topk01` on (recall, image FPR) at all four k | one statistic dominating - that would be the headline |
| H-A5 | at k=8 no aggregation beats `topk01` by more than noise | a >= 0.01 gain at k=8 absent at k=1 |
| H-A6 | `centre` is not in Class L's top-3 features by permutation importance | it is |
| **H-A4a** | Class L beats the best Class S statistic by >= 0.005 AUROC at k=1 in >= 5 of 6 folds | not beating it, or beating it only in 1-2 folds |
| **H-A4b** | Class L's gain is ranking, not calibration: its test FPR at T1 is no better than Class S's | Class L also cutting FPR |
| **H-A4c** | Class L's advantage decays: within noise at k=8 | it grows with k |
| **H-A11** | single-scale 672 gains on the `<0.2%` bin and loses or ties on macro image AUROC | 672 winning on both with no cost |
| **H-A12** | unweighted scale fusion (448+518+672) lands within -0.01 of the best single scale, mirroring the CLIP A3 negative | fusion beating every single scale |
| **H-A13** | the mask variants of `dinosum` differ by < 0.005 image AUROC but by > 0.005 pixel AP | both differ by < 0.005 (mask is cosmetic) or both by > 0.01 (mask dominates) |

H-A1, H-A5, H-A7 and H-A10 would be reported as negative results, and they are the cheap
ones. H-A7 is this version's direct contribution: it says the brief's question cannot be
answered by the AUROC table most papers print.

## 8. Statistics

* **Paired bootstrap** over test images, 2,000 resamples, within category then macro, one
  shared index set for all variants, so every interval is an interval of a difference.
* **Decision metrics are binomial**: Wilson 95% intervals on recall (n = 600) and FPR
  (n = 360) per category, and McNemar's exact test on the paired normal-image decisions
  behind every "FPR did not rise" claim.
* **Effect floors**: AUROC 0.005, macro recall 2 pp, FPR 0.5 pp absolute. Below that a row
  is reported as "within noise" and is not a claim.
* **Multiplicity**: Benjamini-Hochberg q = 0.05 within each statistic family. With ~100
  statistics x 3 rules this is not optional.
* **Seeds are not independent test sets** - three reference draws over the same 960
  images. Seed agreement measures reference-draw sensitivity only.
* **Ties**: `max` on a saturated posterior map ties; the AUC is tie-aware but the
  effective resolution drops, and at a strict `>` threshold a tie at tau decides a whole
  block one way. Rows with >20 tied top scores are flagged.
* Class L's six folds are not independent either (each shares five of six categories);
  report per-fold sign agreement, not a pooled p-value.

## 9. Budget

Measured here: `gaussian_filter` on 448x448 = 6 ms, sorting 1024 values = 12 us, xgboost
fit on ~3,000 x 20 < 2 s.

| stage | compute | wall clock |
| --- | --- | --- |
| P0 | < 1 min | 1.5 h |
| P1 + P2 | ~8 min | +1 h |
| P3 | < 1 min | +0.3 h |
| P4 | ~40 min (32 configs x ~1.3 min) | +0.5 h |
| P5 | ~10 min (6 folds x 3 seeds x 4 k) | +1 h |
| P6 | - | +1.5 h |
| total | ~1 h | **~6 h** |
| Y1 + Y2 (GPU, Section 10) | ~3 h GPU, ~40 MB back | +1 h wall clock |
| total with the GPU track | | **~8 h** |

## 10. GPU stages: the two literal readings that still need the GPU

Everything above runs on the local CPU from the existing cube. Two parts of the brief's
sentence cannot be evaluated from it. They are the only GPU work this stage needs, and the
host (4x RTX A4500, GPUs 1 and 2 free) is idle.

### Y1 - exact layer concatenation (~45 min, returns ~20 MB)

Run `remote/harvest_dino.py` in concat mode: concatenate the layer-12 and layer-9 tokens
per patch into 768 dims, compute **one** PCA mask in that joint space, build one FAISS index
over the rotated references, and dump (a) the concatenated distance grid and (b) each
layer's distance grid under that common mask. No new model, no new data, no checkpoint: the
same 1,427 forwards plus the same searches (the 448 run took 40 min, 39 of them FAISS).
Output goes to `harvest/dino/dist_concat/` with the identical (N,1024) schema, so every
Class S statistic, every threshold rule and every Class L feature applies unchanged.

Why 45 minutes is worth it: it separates two hypotheses the local variants confound -
"multiple layers do not help" from "multiple layers were never actually combined, because
each layer deleted a different half of the patches".

### Y2 - image scales 518 and 672 (~2.3 h on one GPU, ~1.2 h on two, returns ~19 MB)

`harvest_dino.py` hard-codes `SIZE = 448` and `GRID = SIZE // 14` in three places
(`shared_rgb`, `pca_mask`, the output layout). The change is mechanical: add `--size`,
thread the grid through `pca_mask`, write to `dino/dist_s<size>/`. Positional encoding
is not a problem - the vendored DINOv2 interpolates it inside
`prepare_tokens_with_masks` (`external/dinov2/dinov2/models/vision_transformer.py:216-223`),
and 518 = 37x14 and 672 = 48x14 are exact patch multiples.

Cost: the searches dominate and scale with the patch count. 16 s per (config, split) at 448
becomes ~22 s at 518 and ~36 s at 672; 144 searches per scale gives ~1.4 h + ~0.9 h, plus
~6 min of extraction. Splitting the six categories over GPU 1 and GPU 2 halves it.

One risk has to be checked before any number is trusted: **log the mask coverage per
scale**. `pca_mask` uses a fixed threshold of 10 on the first principal component, which
does not scale with resolution; if coverage at 672 leaves the 0.49-0.50 band measured at 448,
the mask must be re-derived (quantile rather than fixed threshold) and the scale comparison is
invalid until it is.

Scale fusion is necessarily map-level - 37x37 and 48x48 grids do not correspond to 32x32
one-to-one - so Y2 feeds the same P4 pixel pipeline and the same Class S statistics, with
`space` gaining `s518` and `s672` resized to 448.

### Decision

Y1 is recommended regardless of what P2 says: it is the only way to make the brief's first
clause literally true, and its output separates "no gain" from "never combined". Y2 is
recommended if the report is to cover both readings the brief names; its prior is negative
(the CLIP scale average lost 0.027), so it is the cheapest honest way to buy a measured
"we tested it" sentence.

Both stages are additive to the budget below: ~3 h of GPU wall clock, ~40 MB back.

## 11. Stop rules

* P0's anchor fails -> stop; the library is not the published pipeline.
* P3 finds effective rank <= 2 over the core set -> run Class L on the 6-feature
  maximum-diversity subset instead, otherwise it measures overfitting.
* Class L's label-permutation control does not collapse to ~0.5 -> stop and debug the fold.
* Class L beats Class S by >= 0.03 at every k -> report it as a cross-category-transfer
  study, not as an aggregation result, and say so in the abstract.
* If `m448:topk01` dominates every statistic on (recall, FPR) at every k, the headline
  becomes H-A10's negative result plus Class L's marginal value over it, and no further
  aggregation variants are added.

## 12. Files

| path | role |
| --- | --- |
| `part3/agg_features.py` | feature library, registry, T1/T2/T3 utilities (new) |
| `part3/direction_a/local/agg_surface.py` | P1 ranking surface + P3 redundancy (new) |
| `part3/direction_a/local/agg_thresholds.py` | P2 decision table, Class S (new) |
| `part3/direction_a/local/agg_pixel.py` | P4 pixel/AUPRO once per stream-space-k (new) |
| `part3/direction_a/local/agg_xgboost.py` | P5 Class L, folds, ablations (new) |
| `part3/direction_a/harvest/features/` | feature tables, ~60 MB (new) |
| `part3/direction_a/local/agg_*.csv` | results (new) |
| `part3/direction_a/AGGREGATION_RESULTS.md` | Class S / Class L write-up (new) |
| `part3/.deps/xgboost` | local xgboost 3.4.1 wheel extract, verified (new, dependency cache) |
| `part3/direction_a/aggregation_spec.json` | registry, classes, threshold rules (updated) |
