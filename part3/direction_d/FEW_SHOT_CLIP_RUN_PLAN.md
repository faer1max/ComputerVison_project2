# Few-shot CLIP: run plan

Status: plan, nothing executed. Host facts in Section 1 were verified over SSH on
2026-11-16; no file, weight or result has been transferred or produced yet.

Companion documents: `direction_d/FEW_SHOT_CLIP.md` (why these variants exist and
what the existing artefacts already show) and `direction_a/HARVEST_PLAN.md` (the
broader A+D harvest this plan deliberately narrows).

## 0. Question, and what is deliberately out of scope

**Question.** Does AnomalyCLIP's CLIP branch, which is zero-shot today, gain from
k normal references, and how does the gain scale with k = 1/2/4/8?

**In scope.** Every mechanism by which the k references can act on the CLIP branch:

| Row | Mechanism | Can change within-category ranking |
| --- | --- | --- |
| M0 | none (zero-shot baseline) | n/a |
| M1 | reference calibration only | **no** (invariant test) |
| M2 | CLIP-space patch memory, no text | yes |
| M3 | text axis + CLIP memory, fixed fusion rules | yes |
| M4 | prompt tuning on the references (small adapter) | yes |

**Out of scope, on purpose.** DINO rows are reused from the existing Part 2
outputs (78 configurations) instead of being re-run. Multi-scale input, coarse-to-fine
crops and DINOv2 memory changes belong to Direction A / the wider harvest. No
gradient ever touches DINOv2 or the CLIP vision tower. No test label is used to
pick a threshold, a fusion weight, a layer or a prompt.

## 1. Verified host facts (2026-11-16)

| Fact | Value |
| --- | --- |
| Reachability | `ssh -o BatchMode=yes gpu-host` works, host `gpu-host` |
| OS / Python | Ubuntu 22.04, system Python 3.10.12, **no torch installed** |
| CPU / RAM | 128 cores, 503 GiB (470 GiB available) |
| GPU | 4x RTX A4500, 20,470 MiB each, driver 580.76.05 |
| Free GPU memory | GPU0 13.5 GiB, **GPU1 19.9 GiB, GPU2 19.8 GiB**, GPU3 0.7 GiB |
| Disk | `/` 3.2 TB free, `/data2` 2.5 TB free, `$HOME` = `/path/to/workspace` (950 GB already in use by others) |
| Package sources | PyPI reachable (numpy wheel downloaded), `download.pytorch.org/whl/cu121` returns 200 |
| Tools | `bash`, `tar`, `rsync`, `sha256sum` present; no `~/da` yet |
| Upload throughput | 14.5 MiB/s measured (50 MiB probe), so a 1.7 GB payload is ~2 min |
| Local payload | six-category images+masks 676 MiB / 4,811 files; CLIP backbone 890.8 MiB; AnomalyCLIP code 698 MiB but only `epoch_15.pth` (21.6 MiB) is needed |

Consequences: use **GPU 1 and GPU 2 only** (GPU 0 has another user's 6.5 GiB, GPU 3
is full), keep the payload on `/data2` (`$HOME`), and never delete anything under
`~/data` or the 950 GB already in `$HOME`.

## 2. Frozen protocol

Identical to Part 1/2 and to `experiment_protocol.json`; the shared evaluator is
reused unchanged, not reimplemented.

* Categories: candle, capsules, cashew, chewinggum, fryum, pipe_fryum.
* Geometry: RGB bilinear resize to 448x448, no crop, no padding; masks nearest
  resize and `>0`; official test split untouched.
* Normal split: 2,921 fit / 324 validation images (seed 42). References are drawn
  **only** from the fit rows.
* Reference sets: reuse `part2/reference_selections.csv` verbatim (72 DINO
  configurations, 270 use records, at most 8 unique images per category and seed,
  nested prefixes for 1/2/4/8). Using the same lists is what makes CLIP rows
  directly comparable to the DINO rows already published.
* Three random selections = seeds 42/43/44, as in Part 2.
* Thresholds: image threshold = 95% quantile of **normal validation** scores
  (`method="higher"`, strict `>`); pixel threshold = 99% quantile of
  normal-validation map pixels. Recalibrated per method and per k, never from test.
* Image score: primary = common heatmap score, mean of the highest ceil(1%) of the
  448x448 map (= 2,008 pixels), the same aggregate as every published Part 2 row.
  Secondary = the method's own native score. Both columns are always named
  explicitly; they are never mixed.
* Pixel metrics: pixel AUROC, pixel AP, AUPRO with 200 thresholds, 8-connected
  regions, integration limited to background FPR 0.30 (the course's stated
  connected-region limit; state it in the report exactly like this).
* Image-level and pixel-level results live in separate tables and separate CSV
  columns, per the PDF.

## 3. Methods, formulas, and pre-registered rules

Notation: for patch x, `c_n(x)`, `c_a(x)` are the cosines to the normal and
abnormal text anchors; `m(x) = c_a(x) - c_n(x)`; `d(x) = 1 - max_r cos(x, r)` over
reference patches r from the k selected images. All features are L2-normalised.
`z(.)` is standardisation by mean/SD of that scalar over **normal validation** data.

* **M0**: `map = (p_a + 1 - p_n)/2` with `p = softmax([c_n, c_a]/0.07)`, then bilinear
  upsampling to 448 and `gaussian_filter(sigma=4)`. This is byte-identical to
  `part2/benchmark.py:122-123` and must reproduce the published maps (gate G1).
* **M1** (calibration, R1): `score = (m̄ - μ_ref)/σ_ref` where `m̄` is the image score
  of M0 and `μ_ref, σ_ref` come from the k reference images. Threshold from
  reference quantiles. **Invariant gate G7**: per-category AUROC must equal M0 to
  within 1e-12, otherwise the calibration leaked into the ranking.
* **M2** (memory only, R2): `map = d(x)` upsampled and smoothed exactly like DINO
  (`dists2map`: bilinear to 448 then `sigma=4`).
* **M3** (text + memory, R2 with text prior). Fixed rules, no fitting, all reported:
  `z(m)`, `z(d)`, `0.5 z(m) + 0.5 z(d)`, `rank-mean`, `max(z(m), z(d))`,
  `min(z(m), z(d))` (agreement gate), `d * sigmoid(m/0.07)` (text as plausibility,
  memory as magnitude), and the λ-curve `λ z(m) + (1-λ) z(d)` for λ in
  {0.25, 0.5, 0.75}. Fusion happens on maps **before** smoothing, then the fused map
  is smoothed once, so M0/M2/M3 share one smoothing count.
* **M4** (prompt tuning, R3, optional and gated on M3): optimise only the prompt
  learner (12 context tokens + 8x4 compound tokens); `L = mean entropy(p_a)` over
  augmented references plus a margin term against synthetic defects generated from
  the same references (fixed seed, code shipped). Adam, <= 20 steps, per category.
  Model selection uses leave-one-reference-out, never the test split. Every M4 row
  carries an "adapter" label and is never merged into the zero-shot table.

Pre-registered decisions about the memory bank, all reported as ablations rather
than silently chosen:

* reference rotations: primary = none; ablation = the eight rotations DINO uses
  (this matters most at k = 1 and is a likely source of disagreement with DINO rows);
* foreground masking of the query: primary = none (M0 has none); ablation = the
  official PCA mask. Without a mask, M2 is expected to fire on background texture;
  that is a result, not a bug to hide;
* layer for the CLIP memory: primary = layer 24 V-V; ablation = layer 12 and layer 6;
* precision of the stored features: fp32 for the distances (k <= 8 references makes
  the bank small enough); fp16 only for the audit token dump.

## 4. Data flow and the single GPU pass

The GPU is used once. Everything else is CPU, from a local cube.

```
GPU host                                   Windows machine
--------                                   ---------------
payload tar (1.7 GB)  <----- scp --------
run_harvest.py  ->  ~/cv/harvest/          scp back 2.4 GB  ->  part3/direction_d/harvest/
   clip/<cat>/<split>/<stem>.npz             evaluate_*.py  ->  results/part3_few_shot_clip/
   ref/<cat>/<seed>/<stem>.npz
   gpu_maps/<cat>/<stem>.npy        (48-image sample, gate G6)
   manifest/*.json, *.csv, text_anchors.npz
```

Per-image record (`clip/<cat>/<split>/<stem>.npz`, 448 only, 8 layers
`[3,6,9,12,15,18,21,24]`, 2 streams):

| Key | Shape | dtype | Bytes | Meaning |
| --- | --- | --- | --- | --- |
| `cos_vv` | (8, 1024, 2) | float32 | 64 KB | cosines to [normal, abnormal], V-V stream |
| `cos_ori` | (8, 1024, 2) | float32 | 64 KB | same, original-attention stream (equals `cos_vv` on layers <= 5, which have no dual path) |
| `norm_vv`, `norm_ori` | (8, 1024) | float32 | 64 KB | patch L2 norm before normalisation |
| `cls`, `cls_vv` | (768,) | float32 | 6 KB | global descriptors of both paths |
| `tok24` | (1024, 768) | float16 | 1.5 MB | layer-24 V-V patch tokens, so any text anchor can be applied later on CPU |
| `meta_json` | scalar | str | <1 KB | category, split, label, rel_path, sha256 |

Totals: 1,284 query images -> cosines 168 MB + tokens 1.95 GB; 144 reference
images -> cosines 19 MB + tokens 216 MB; `text_anchors.npz` (2 final + 8 depth
states) is a few KB. **~2.4 GB back**, ~120 GB generated remotely and never
transferred (fp16 features and the venv are deleted or left behind).

Why tokens at layer 24: it is the only way to evaluate M4 and any future text
anchor without a second GPU trip. It costs 2 GB and saves a full session.

## 5. Stages, commands, gates

Run everything under `nohup`, one shard per category. `CUDA_VISIBLE_DEVICES=1`
(first pass) and `=2` (second pass), never 0 or 3.

### S0 - environment and determinism (15 min)

```bash
ssh gpu-host
mkdir -p ~/cv/{src,payload,harvest,logs,hf}
python3 -m venv ~/cv/venv && source ~/cv/venv/bin/activate
pip install -U pip wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4 pillow scipy tqdm ftfy regex thop faiss-cpu
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

Gate S0: two forwards of the same image at all 8 layers give bit-identical cosines
with `cudnn.deterministic=True`, `benchmark=False`, and free GPU memory stays above
6 GiB throughout.

### S1 - payload (5 min)

```powershell
tar -cf _scratch\cv_payload.tar -C project `
  data/VisA/candle data/VisA/capsules data/VisA/cashew `
  data/VisA/chewinggum data/VisA/fryum data/VisA/pipe_fryum `
  weights/ViT-L-14-336px.pt `
  external/AnomalyCLIP/AnomalyCLIP_lib external/AnomalyCLIP/prompt_ensemble.py `
  external/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth `
  experiment_protocol.json part2/reference_selections.csv part1/common.py `
  part2/course_inputs.py part2/benchmark.py part3/direction_d/remote
Get-FileHash _scratch\cv_payload.tar -Algorithm SHA256
scp _scratch\cv_payload.tar gpu-host:~/cv/payload/
ssh gpu-host "cd ~/cv/payload && sha256sum cv_payload.tar && tar -xf cv_payload.tar -C ~/cv/src"
```

Gate S1: the remote `sha256sum` equals the local `Get-FileHash`; every image hash in
`manifest/images.csv` equals the local VisA file (G5).

### S2 - CLIP harvest (10-15 min)

`remote/harvest_clip.py` walks the 1,284-image list, computes one forward per image
with `features_list=[3,6,9,12,15,18,21,24]`, `DPAM_layer=20`, and writes the record
above; it also writes the 48-image `gpu_maps/` sample and the reference records.

The one non-trivial code change: `Transformer.AnomalyCLIP_forward` returns only the
V-V stream (`x[0]`). A 10-line subclass or forward hook must also capture `x[1]`.
No checkpoint, weight or published number is touched; the V-V stream is exactly what
`part2/benchmark.py` sees, so gate G1 still validates the pipeline.

Gates G1/G2/G4/G5 must pass before anything is evaluated.

### S3 - transfer back and local verification (10 min)

```powershell
scp -r gpu-host:~/cv/harvest project/part3/direction_d/harvest
# Not implemented in this release: verify_harvest.py (harvest recording itself was produced
# outside the published tree). Evaluate the published harvest with part3/direction_d/evaluate.py.
```

### S4 - CPU evaluation of M0/M1/M2/M3 (20-40 min, no GPU)

`evaluate.py` rebuilds every map from the cube, applies the protocol in Section 2,
and writes the artefacts in Section 6. Nothing here can reach the GPU or the network.

### S5 - optional M4 prompt tuning (about 20 min GPU, no dataset-wide pass)

The layer-24 token dump is what makes this cheap. A tuned prompt changes only the
*text* embedding, and `cos(tok24, t')` can then be evaluated on the CPU from arrays
we already hold. So M4 never needs a second pass over the 1,284 query images:

1. On the GPU host, generate the synthetic-defect split from the 324 normal
   validation images (fixed seed, generator code shipped) and run one vision pass
   over those images, keeping their tokens remotely (~3 min).
2. Tune the prompt learner against the reference tokens (already in the cube) and
   the synthetic tokens, using only text-encoder forwards, <= 20 steps, model
   selection by leave-one-reference-out.
3. Ship back the tuned text embedding (2 x 768 floats, about 2 KB) with its sha256
   and the loss/entropy trace. The image-side evaluation stays local and CPU-only.
4. Report the tuning cost honestly: steps, text-forward count, wall time, peak GPU
   memory, and the fact that the vision tower was never re-run.

Without the synthetic split, M4 degenerates into entropy minimisation on normal
images, whose optimum is `p_a -> 0` everywhere; Section 8 lists that as a known
failure mode rather than something to discover later.

## 6. Metrics, exactly as the PDF 6.2 requires

| PDF 6.2 item | Reported as | Artefact |
| --- | --- | --- |
| Image-level AUROC and AP | per category, mean/SD over 3 seeds, macro row | `metrics.csv` (`image_auroc`, `image_ap`) |
| FPR at the selected operating threshold | validation FPR and test FPR per category, both named; threshold quoted | `metrics.csv` (`image_threshold`, `validation_fpr`, `test_fpr`) |
| Pixel AUROC, pixel AP | per category and macro | `metrics.csv` |
| AUPRO with the connected-region limit | per category and macro; limit stated as "background FPR <= 0.30, 200 thresholds, 8-connected" | `metrics.csv` (`aupro`) |
| Few-shot stability | mean +/- sample SD over seeds 42/43/44, first averaging six categories within a seed, per k and per method | `stability.csv`, `few_shot_curves.png` |
| Efficiency: extraction time, scoring time, peak GPU memory, memory-bank size | per method and k, measured on the GPU host | `efficiency.csv` (`feature_seconds`, `scoring_seconds`, `peak_gpu_allocated_bytes`, `bank_bytes`, `bank_patches`) |
| Qualitative: input / GT / map / thresholded prediction | 4-panel figures at the fixed operating point | `qualitative/<method>_<cat>.png` |
| >= 20 categorised FP/FN | per-case table with an explicit cause column | `failure_cases.csv`, `failures.png` |
| Image and pixel separated | two tables, never one merged ranking | README + report tables |
| Threshold never chosen on test | enforced by construction in `evaluate.py` and checked by gate G7 | `verification.json` |

Cause taxonomy for the failure table (fixed before looking at cases): background
texture false alarm (no mask), sub-patch defect (area < 0.2%), reference
under-coverage at small k (defect resembles the k references), text/memory
disagreement (`m` high, `d` low or the reverse), annotation or mask mismatch,
smoothing/boundary artefact, and image-score vs pixel-map disagreement. This mirrors
what `part2/export_failures.py` already does so the report can compare causes
across methods.

## 7. Expected outcome, stated in advance

* M1 changes no AUROC (gate G7). It can only move FPR. If it moves AUROC, there is a
  bug.
* M2 at k = 1 is expected to be clearly worse than DINO at k = 1: the CLIP ViT-L
  patch space is not trained for patch retrieval the way DINOv2's is, and there is no
  PCA mask in the primary variant. A weak M2 is a legitimate result and the honest
  baseline for M3.
* M3 is the row the question is really about. The published fusion curve says the
  zero-shot text prior is worth ~+0.018 image AUROC at k = 1 and ~+0.004 at k = 8
  **when applied to DINO's distances**; whether it is worth more when applied to a
  CLIP-space distance is unknown and is exactly what S4 measures.
* M4 is the only row that can beat M3 in principle, and the only one that costs GPU
  time per variant. It is skipped if M3 shows no gain over M2, because adapting
  prompts cannot fix a distance space that does not separate the categories.

## 8. Risks and kill switches

| Risk | Mitigation |
| --- | --- |
| Shared box, other users | GPU 1/2 only; `torch.cuda.set_per_process_memory_fraction(0.5)`; abort if free memory < 6 GiB at start |
| Harvest does not reproduce A0 | stop at G1; diff bilinear interpolation (`align_corners=False`) and the gaussian boundary mode first |
| M2 collapses (all maps tied) | check the bank row count and normalisation before drawing conclusions; a degenerate k=1 bank is a real finding, log it |
| Prompt tuning degeneracy (M4) | margin term against synthetic defects, <= 20 steps, leave-one-reference-out selection, report the entropy trajectory |
| Threshold protocol drift | `evaluate.py` recomputes thresholds from validation in the same call that scores the test split; gate G7 plus a unit test on a two-category sample |
| Transfer interrupted | one hashed tar each way; the cube is resumable per category |
| Someone else fills GPU 1/2 | poll `nvidia-smi` before each stage; stages are short enough to move to another free card |

## 9. Decisions needed before I implement the scripts

1. **M3 fusion rules.** All eight pre-registered rules (more report surface) or the
   subset {rank-mean, product/gate, min-agreement} (less).
2. **Reference rotations for the CLIP memory.** Primary without rotations is cleaner
   theoretically; with rotations it matches DINO's matched-budget comparison. My
   recommendation: keep both, rotations as an ablation, because k = 1 is where the
   numbers will be decided.
3. **M4 now or after S4?** Recommendations: run S0-S4 first (~1.5 h total), then
   decide M4 from M3's result.
4. **Token dump scope.** Layer 24 only (2 GB back, M4 evaluable) or layers 12+24
   (4.2 GB back, adds the ablation). Recommendation: layer 24 only.
5. **DINO re-run.** Not proposed: the 78 existing configurations already satisfy the
   matched-budget comparison. Confirm that reusing them (rather than re-running with
   identical code) is acceptable for the report.

## 10. Deliverables

* `project/results/part3_few_shot_clip/`: `metrics.csv`, `stability.csv`,
  `efficiency.csv`, `failure_cases.csv`, `few_shot_curves.png`,
  `qualitative/*.png`, `README.md`, `verification.json`, `run_metadata.json`.
* `project/outputs/course448/part3_few_shot_clip/`: rebuilt maps and scores per
  configuration (local only, never in Git).
* `project/part3/direction_d/harvest/`: the evidence cube plus its manifest hashes.
* Scripts: `part3/direction_d/remote/{harvest_clip.py,make_image_list.py}` and
  `part3/direction_d/{evaluate.py,verify_harvest.py,plot_few_shot.py,export_failures.py}`.
* One paragraph per row for the report's Method and Experiments sections, plus the
  contribution curve over k, which is the figure the whole plan exists to produce.
