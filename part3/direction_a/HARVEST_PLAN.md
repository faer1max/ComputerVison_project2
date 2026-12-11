# Harvest plan v2: three signal families for the joint few-shot CLIP + DINO study

Supersedes v1 of this file and narrows/nests with `direction_d/FEW_SHOT_CLIP_RUN_PLAN.md`.
This document is the single specification the two sessions share, so nothing is
harvested twice.

Execution status (this document is now partly a record, not only a plan):

| Family | State |
| --- | --- |
| Z - CLIP zero-shot, 448 + 518 + 672, 8 layers, 2 streams | **done**, 4,281 forwards, 1,284 query + 143 reference records, 3.42 GiB, gates G1/G2/G5/G8 pass |
| F - CLIP few-shot reference half (`ref/`, `tok24`) | **done** (part of the same pass) |
| F - CLIP-space distance grids (`clipfs/`) | queued behind the DINO masks |
| D - DINO layers 6/9/12, masks, distances | **running**, resumable per category |
| A4 crop pass, M4 prompt adapter | not started by decision |

Results so far: `DIRECTION_A_RESULTS.md`.

## 0. What changed from v1

| v1 | v2 |
| --- | --- |
| Direction A framing only (layers, scales) | Direction A **and** the few-shot CLIP study (D), because they need the same forward pass |
| one CLIP cube at 448/518/672, 8 layers, 2 streams | the 448 base cube as actually implemented in `direction_d/remote/harvest_clip.py`, plus `s518/` and `s672/` groups for the scale axis |
| CLIP patch tokens only for a 16-image audit subset | **layer-24 V-V tokens for all 1,284 queries and all 143 reference images** (the bridge that makes any future text anchor evaluable on CPU) |
| CLIP-space memory not covered | **the third signal family**: reference-side records, so CLIP-space few-shot distances, reference calibration and prompt tuning all become CPU work |
| dataset roles implied | **explicit fit / validation / test role table** in Section 3, including which data a prompt adapter may be trained on |
| no reconciliation with the D session | Section 5 lists exactly what the existing `harvest_clip.py` already produces and the four amendments it still needs |

## 1. Host facts

Verified over SSH on 2026-11-16 (the `direction_d` session re-verified it with a
transfer-speed probe):

| Fact | Value |
| --- | --- |
| Access | `ssh -o BatchMode=yes gpu-host`, host `gpu-host` |
| OS / Python | Ubuntu 22.04, system Python 3.10.12, no torch; venv at `~/cv/venv` |
| GPU | 4x RTX A4500 20,470 MiB, driver 580.76.05, sm_86 |
| Free GPU memory observed | GPU0 ~13.5 GiB, **GPU1 ~19.9 GiB, GPU2 ~19.8 GiB**, GPU3 ~0.7 GiB |
| CPU / RAM | 128 cores, 503 GiB |
| Disk | `/` 3.2 TB free, `/data2` 2.5 TB free, `$HOME = /path/to/workspace` with other users' data already there |
| Package sources | PyPI ok, `download.pytorch.org/whl/cu121` 200 |
| Upload speed | 14.5 MiB/s measured, so ~1.7 GB payload is about 2 min |

Rule that both sessions follow: **GPU 1 and 2 only**, never 0 or 3; nothing under
`~/data` or other users' directories is touched or deleted; every stage runs under
`nohup` with a log and is resumable per category.

## 2. The research question, and why three families

The question: **DINO and CLIP are combined on a k-shot task, and the CLIP branch,
being zero-shot, never uses the k reference images.** What has to be measured to
answer it, and to answer the Direction A question at the same time?

| Family | Content | Serves |
| --- | --- | --- |
| **Z - CLIP zero-shot** | per-patch cosines to the two text anchors, per layer, per scale, both attention streams; patch norms; both global descriptors; text anchors; layer-24 tokens | the zero-shot baseline (M0), every layer/scale fusion variant (A0-A3), the numeric core of all fusion rules |
| **F - CLIP few-shot** | reference-side records (tokens + cosines) for the 143 reference images; reference calibration statistics; CLIP-space distance grids per (category, seed, shot); tuned text anchors when a prompt adapter is studied | M1 calibration, M2 CLIP-space memory, M3 text+memory fusion, M4 prompt tuning |
| **D - DINO** | exact nearest-neighbour distance grids per (category, seed, shot) at validation and test level; PCA query masks; layer-12 (and optional deeper) grids; native patch scores | the DINO row of every comparison, the fused rows, and the DINO half of the layer/scale axis |

The measured motivation is already in the workspace: fixed 1:1 fusion of
zero-shot CLIP with k-shot DINO buys +0.018 image AUROC at k=1 and only +0.004 at
k=8 (`direction_d/fusion_gain_vs_shot.json`). The contribution of the text branch
flattens exactly where extra references should be helping, which is the gap the
F family exists to measure.

## 3. Data roles: what is trained, calibrated and tested on what

This table is normative. Any variant that violates a cell is not reported.

| Data | Identity | Size | Allowed roles | Forbidden roles |
| --- | --- | --- | --- | --- |
| MVTec AD | not present in this workspace | - | provenance of the borrowed prompt weights only | evaluation, calibration, references |
| AnomalyCLIP prompts | `checkpoints/9_12_4_multiscale_visa/epoch_15.pth`, sha256 `415c5dcb...`, trained on MVTec upstream, frozen here | 21.6 MiB | a frozen component | VisA gradient training in rows M0-M3 |
| DINOv2 ViT-S/14 backbone | `weights/dinov2_vits14_pretrain.pth`, sha256 `b938bf1b...`, frozen | 84 MiB | a frozen component | any gradient |
| CLIP ViT-L/14@336px backbone | `weights/ViT-L-14-336px.pt`, sha256 `3035c92b...`, frozen | 891 MiB | a frozen component | any gradient |
| VisA normal **fit** rows | 2,921 images, `split_normal_train(category,'train')` minus validation, seed 42 | 2,921 | reference sampling for k=1/2/4/8 (nested prefixes from `part2/reference_selections.csv`), DINO bank, CLIP memory bank, source of synthetic defects for M4 | thresholds, reported metrics |
| VisA normal **validation** rows | 324 images, seed 42 | 324 | image threshold (5% quantile) and pixel threshold (1% quantile) calibration, fusion-weight-free gate checks, harvest queries | references, M4 training, any reported score other than the calibration check |
| VisA official **test** rows | 960 images (360 normal + 600 anomaly), untouched split | 960 | evaluation only | thresholds, references, fusion weights, layer or scale choice, prompt choice, failure-case selection |
| Synthetic defects | generated from **fit** rows only (fixed seed, generator code shipped), CutPaste-style transplant | e.g. 972 | M4 prompt tuning, prompt model selection | thresholds, reported metrics, the validation split |

Three consequences that the earlier drafts got wrong or left implicit:

1. **Validation must stay clean.** `FEW_SHOT_CLIP_RUN_PLAN.md` S5 proposes
   generating the synthetic-defect split from the 324 normal validation images,
   while the same 324 images calibrate every threshold. Generate the synthetic
   split from **fit** rows instead (there are 2,921 of them and at most 8 are
   references), or the M4 rows inherit a validation leak.
2. **References come from fit only.** Both the DINO bank and the CLIP memory bank
   use `part2/reference_selections.csv` verbatim: 143 unique images, 270 use
   records, nested prefixes, so k=1 is a prefix of k=8 and the comparison is
   matched-budget by construction.
3. **M4 is training, and must be labelled as such.** The object being optimised
   is the prompt learner (12 context tokens + 8x4 compound tokens, ~10^7
   parameters); the vision tower and both backbones stay frozen. Every M4 row
   carries an `adapter` label, model selection is leave-one-reference-out over
   the k references, and it is never placed in the same table as the zero-shot
   rows without that label.

## 4. Artifact schema v2

Remote root `~/cv/harvest/`, local root `project/part3/direction_d/harvest/`.
Key names at 448 follow the implemented `harvest_clip.py` exactly, so the
existing evaluator keeps working; the scale groups and the DINO/CLIP-few-shot
families are additive.

```
harvest/
  manifest/
    text_anchors.npz     text [2,768] fp32 (final anchors), compound [8,n_ctx_t,768] fp32
    images.csv           category, split, label, rel_path, sha256, width, height   (from harvest_inventory.csv)
    references.json      category -> ordered reference image list (143 entries in total)
    run_meta.json        host, GPU, torch/CUDA, layers, scales, timings, peak memory, hashes
  clip/<cat>/<split>/<stem>.npz          Z family, 448 base (implemented)
  clip_scaled/<cat>/<split>/<stem>.npz   Z family, s518/ and s672/ groups (A axis, to add)
  ref/<cat>/<stem>.npz                   F family, reference-side records (implemented)
  clipfs/dist/<cat>/seed_<s>/shot_<k>/<split>.npz   F family, CLIP-space distances (derived)
  dino/
    dist/<cat>/seed_<s>/shot_<k>/<split>.npz        D family, layer-12 grids
    dist_layer/<layer>/<cat>/seed_<s>/shot_<k>/<split>.npz   D family, extra layers (A axis)
    mask/<cat>/<scale>/<stem>.npz                   PCA query masks (image level)
  gpu_maps/<scale>/<cat>/<stem>.npy     GPU-computed maps for the 48-image sample (gate G6)
  clip_crop/<cat>/<split>/<stem>.npz    A4 coarse-to-fine pass (optional stage)
  logs/
```

### 4.1 Z family - CLIP zero-shot record (`clip/<cat>/<split>/<stem>.npz`)

| Key | Shape | dtype | Meaning |
| --- | --- | --- | --- |
| `cos_vv` | (8, 1024, 2) | float32 | cosine to [normal, abnormal], V-V stream, layer order `[3,6,9,12,15,18,21,24]` |
| `cos_ori` | (8, 1024, 2) | float32 | same, original-attention stream (equals `cos_vv` on layers <= 5, no dual path) |
| `norm_vv`, `norm_ori` | (8, 1024) | float32 | projected token L2 norm before normalisation |
| `cls`, `cls_vv` | (768,) | float32 | global descriptors, L2-normalised |
| `tok24` | (1024, 768) | float16 | layer-24 V-V patch tokens, CLS excluded |
| `layers` | (8,) | int16 | layer indices, authoritative for row order |
| `meta_json` | scalar | str | `rel_path`, `kind`, `size`, `grid`, `layers`; amendment A1 adds `category`, `split`, `label`, `image_sha256` |

Untouched and correct: `tok24` is what makes any text anchor, including a tuned
one, evaluable on CPU. The map of the zero-shot row is
`p = softmax([c_n, c_a]/0.07)`, `map = (p_a + 1 - p_n)/2`, upsample to 448 and
`gaussian_filter(sigma=4)`, which reproduces `part2/benchmark.py:122-123` exactly.

Scale groups (amendment A3, for the A axis): `clip_scaled/<cat>/<split>/<stem>.npz`
holds the same `cos_vv`, `cos_ori`, `norm_vv`, `norm_ori`, `cls`, `cls_vv`, `layers`,
`meta_json` keys under the prefixes `s518/` and `s672/`, with grids 37 and 48.
`tok24` is **not** dumped at 518/672 by default (it would add ~5.4 GB); if a
multi-scale CLIP-space memory row is wanted, the GPU writes its distance grids
instead, which is 124 MB.

### 4.2 F family - CLIP few-shot records

| Record | Path | Content | Size |
| --- | --- | --- | --- |
| reference record | `ref/<cat>/<stem>.npz` | identical keys to a Z record, restricted to the 448 base (including `tok24`), for the 143 unique reference images | 254 MB |
| CLIP-space distances | `clipfs/dist/<cat>/seed_<s>/shot_<k>/<split>.npz` | `dists (N,1024) float32` = `1 - max_r cos` to the nearest reference patch, `mask`, `meta_json`; computed from `tok24` of queries and references | 62 MB |
| reference calibration | `manifest/reference_stats.csv` | per category, seed, k, layer, scale: mean/SD of the text margin over reference patches (the M1 statistics) | < 1 MB |
| tuned anchors (M4 only) | `manifest/tuned_anchors/<cat>/<variant>.npz` | `text [2,768]`, loss/entropy trace, step count, sha256, LOO log | ~2 KB per variant |

Why this is enough: M2 and M3 need `d(x)` and `m(x)` on the *same* grid as M0,
and both are computable from `tok24` plus `text_anchors.npz`. M1 needs only the
reference-side margin distribution. M4 needs a frozen vision tower and a
trainable text side, so the only thing that must cross the wire afterwards is the
tuned anchor itself.

### 4.3 D family - DINO records

| Record | Path | Content | Size |
| --- | --- | --- | --- |
| distance grids | `dino/dist/<cat>/seed_<s>/shot_<k>/<split>.npz` | `dists (N,1024) float32` = exact squared L2 from FAISS `IndexFlatL2` to the nearest normal reference patch, `0` at masked patches; `native (N,)` | 62 MB |
| extra layers | `dino/dist_layer/<layer>/...` | same schema for layers 6 and 9 (A axis: depth fusion for DINO) | +124 MB |
| query masks | `dino/mask/<cat>/448/<stem>.npz` | PCA foreground mask per image, the mask actually applied | 15 MB |
| bank records | `manifest/dino_banks.json` | per configuration: reference list, bank rows, rotation angles, build seconds | < 1 MB |
| features (remote only) | `~/cv/scratch/dino_feat/...` | fp16 tokens, deleted per scale after use | ~18 GB |

Reference rotations stay at the eight angles Part 2 used, applied to the resized
RGB image (`part2/benchmark.py:68-70`); the CLIP memory primary variant uses **no**
rotation, with rotations as a pre-registered ablation, because that is a
difference a report has to state rather than hide.

### 4.4 Size budget

| Component | Bytes |
| --- | --- |
| Z family 448 (1,284 queries + 143 references, cosines + norms + CLS + `tok24`) | 2.55 GB |
| Z family 518/672 (cosines + norms only) | 1.01 GB |
| F family (CLIP-space distances + reference stats + tuned anchors) | 0.07 GB |
| D family (layer-12 grids + masks + two extra layers) | 0.20 GB |
| GPU sample maps (48 images x 3 scales) | 0.04 GB |
| optional: A4 crop pass | 0.26 GB |
| optional: multi-scale CLIP memory grids | 0.12 GB |
| **Brought back, default scope** | **~3.87 GB** |
| **Brought back, with both options** | **~4.25 GB** |

## 5. Reconciliation with `direction_d/remote/harvest_clip.py`

Already implemented and correct (do not redo): the 448 base cube, both attention
streams, the `tok24` dump, the reference records, `text_anchors.npz`,
`run_meta.json`, resumability per image, the free-memory guard, and the internal
cross-check that the extended forward agrees with `model.encode_image` on a
sample (tolerance 1e-4).

Four amendments are still needed before the cube is complete for both families:

| # | Amendment | Why |
| --- | --- | --- |
| A1 | add `category`, `split`, `label`, `image_sha256` to the per-record `meta_json` | gate G5 must be checkable per record, and the evaluator should not have to re-derive the label from a path |
| A2 | add `dino/` (distance grids + masks) to the same job, using `faiss` from the same venv | the DINO family is the other half of every fused row and needs the same images in the same order |
| A3 | add the `s518/` and `s672/` groups for the scale axis | without them the A half of Direction A cannot be evaluated on CPU; the vision cost is one extra forward per scale |
| A4 | compute the CLIP-space distance grids (`clipfs/`) on the 128-core host rather than locally | the same computation on a laptop CPU is tens of minutes per category; on the host it is seconds, and both give bit-identical results because the bank is at most 8x1024 rows |

The `direction_d` plan additionally proposes generating the synthetic-defect
split from validation images; Section 3 replaces that with fit rows.

## 6. Stages and gates

| Stage | Work | Where | Est. |
| --- | --- | --- | --- |
| S0 | venv, torch cu121, deps; two identical forwards must give bit-identical cosines | GPU 1 | 15 min |
| S1 | payload tar (hashed) to `~/cv`, extract, gate G5 on the manifest | both | 5 min |
| S2 | Z family at 448 + F reference records + `tok24` | GPU 1 | **done** (8 min, 1,427 forwards) |
| S3 | Z family at 518 and 672 (cosines and norms only) | GPU 1 | **done** (same job, 3 scales per image) |
| S4 | D family: fp16 features + PCA masks + FAISS grids, layers 6/9/12 | GPU 2 + CPU | **running**, ~13 min per category (search bound) |
| S5 | F family distance grids from `tok24` on the host CPU, 12 configurations per category | CPU | 5-15 min |
| S6 | transfer back, re-run gates locally | both | 10 min |
| S7 | optional: A4 crop pass; M4 prompt tuning from fit-derived synthetic defects | GPU 1 | 25 min |

Gates, unchanged numbering, plus two from the D session:

| Gate | Check | Tolerance |
| --- | --- | --- |
| G1 | A0 test maps rebuilt from the cube match `part2` maps | 1e-6 |
| G2 | `native_score` and `score` rebuilt match `predictions.csv` | 1e-6 |
| G3 | remote DINO features vs the local `cache/dino` arrays | 1e-5 |
| G4 | checkpoint `415c5dcb...` and backbones `3035c92b...`, `b938bf1b...` | exact |
| G5 | every harvested image sha256 equals `harvest_inventory.csv` | exact |
| G6 | GPU sample maps at 518/672 match the CPU reconstruction | 1e-6 |
| G7 | M1 reference calibration leaves per-category AUROC unchanged against M0 | 1e-12 |
| G8 | cosines recomputed from `tok24` equal the stored `cos_vv[-1]` | 1e-6 |

G1, G2, G4, G5 and G8 are cheap and run first; G3 and G6 are the checks that
prove the remote pipeline is the same pipeline as Part 2.

## 7. Provenance

Checkpoint naming trap, resolved with evidence from the pinned clone: the
directory suffix names the **evaluation** dataset. `train.sh` trains
`..._multiscale` on VisA and `..._multiscale_visa` on MVTec; `test.sh` evaluates
`..._multiscale` on MVTec and `..._multiscale_visa` on VisA. The file the pipeline
loads, `9_12_4_multiscale_visa/epoch_15.pth` (sha256 `415c5dcb...`), is therefore
the MVTec-trained prompt set evaluated zero-shot on VisA. Its sibling
`..._multiscale/epoch_15.pth` (`94ce202d...`) was trained on VisA and must never
produce a VisA number; every script asserts the hash before loading.

Each of M0-M3 reports VisA-prompt-free, frozen-backbone behaviour. M4 is the only
row that changes any parameter, and it is reported separately with its step
count, loss trace and LOO selection.

## 8. Local evaluation stack

`D:\anaconda\python.exe` (3.12.7, numpy 1.26.4, scipy 1.13.1, scikit-image 0.24.0,
scikit-learn 1.5.1, matplotlib 3.9.2) runs the project's own `part1/03_evaluate.py`
unchanged. `part1/common.py` imports torch only inside functions, so no GPU is
needed locally. Free space on `D:` is 101.6 GB against a 4.25 GB cube.

## 9. Risks

| Risk | Mitigation |
| --- | --- |
| Two sessions racing on the same host | one job per stage, GPU 1 for S2 and GPU 2 for S3/S4, `nohup` logs, resumable per category |
| Cube fails G1 | stop; diff bilinear interpolation and the gaussian boundary mode before any variant |
| Validation leak via M4 synthetics | Section 3: synthetics from fit rows only |
| CLIP memory collapses at k=1 | expected; log it as a finding, check bank rows and normalisation first |
| Tuning degeneracy | margin term against synthetic defects, <= 20 steps, LOO selection, entropy trace reported |
| Remote disk | fp16 features deleted per scale; peak under 20 GB against 2.5 TB |

## 10. Open decisions

1. **Extra DINO layers** (6 and 9) for the depth axis: +124 MB, +5 min GPU.
2. **Multi-scale CLIP memory** (518/672 distance grids): +124 MB, +4 min.
3. **A4 crop pass**: +257 MB, only matters if the coarse-to-fine variant is studied.
4. **M4 timing**: after S6, gated on M3 showing a gain over M2.

