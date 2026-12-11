# Linux/HPC reproduction log (A800, 2026-12-11)

This note records an independent Linux reproduction of the published pipeline on an HPC
A800 node, including the exact environment and the parts that do **not** reproduce
bit-for-bit. It complements [PREPARATION](../PREPARATION.md), which documents the
recorded Windows environment.

## Environment actually used

| Item | Recorded release | This reproduction |
| --- | --- | --- |
| OS | Windows x64 | Linux (Slurm, emergency_gpu) |
| GPU | RTX 4060 Laptop 8 GB | NVIDIA A800-SXM4-80GB, driver 570.86.10 / CUDA 12.8 |
| Python | 3.11.17 | 3.11.9 (venv) |
| torch / torchvision | 2.12.0+cu130 / 0.27.0+cu130 | 2.6.0+cu124 / 0.21.0 (driver on this cluster does not support CUDA 13) |
| numpy / pandas / sklearn | 2.4.6 / 3.0.6 / 1.9.1 | same pins for Part 1; Part 2 uses the documented 1.26.4 / 2.2.3 overlay |
| FAISS | conda CPU 1.8.0 (win-64 lock) | pip faiss-cpu sidecar in `part2/.faiss` (POSIX branch) |
| Data | VisA raw 1,929,840,640 B | same archive, size/SHA validated |
| Weights | DINOv2 ViT-S/14 + CLIP ViT-L/14@336px | same files, official SHA256 verified |

Asset downloads from this cluster to AWS/OpenAI/Facebook hosts are throttled to
~0.03-1 MB/s and long connections reset, so data and weights were downloaded on a
separate host and transferred over SSH (rsync). The repository downloader is otherwise
usable: `scripts/prepare_assets.py` now falls back from `curl.exe` to `curl` on POSIX.

## Commands used

```bash
# environment (venv from the cluster Python 3.11)
python -m venv ~/envs/cvp
~/envs/cvp/bin/pip install torch==2.6.0 torchvision==0.21.0
~/envs/cvp/bin/pip install -r part1/requirements.txt tifffile PyYAML
~/envs/cvp/bin/pip install --no-deps --target part2/.deps -r part2/requirements-deploy.txt
~/envs/cvp/bin/pip install --no-deps --target part2/.faiss faiss-cpu
python scripts/prepare_visa.py

export CVPROJECT_ASSETS=$PWD CVPROJECT_DATA_ROOT=$PWD/data/VisA
export CVPROJECT_OUTPUT_ROOT=$PWD/outputs/course448/part1
export CVPROJECT_PART2_OUTPUT=$PWD/outputs/course448/part2
python part1/verify.py
python part1/01_template_baseline.py && python part1/02_autoencoder.py && python part1/03_evaluate.py
python scripts/verify_part1_release.py
python part2/benchmark.py dino --smoke && python part2/benchmark.py clip --smoke
python part2/check_contract.py
python part2/benchmark.py dino && python part2/benchmark.py clip
python part2/verify_results.py
python part3/direction_d/fusion_gain_vs_shot.py
python part3/direction_e/verify_retrieval.py .
```

Timing observed on this node (single A800, 8 CPU cores requested): Part 1 chain
(template ECC + AE training + evaluation + verifiers + export) about 35 minutes;
Part 2 ~2.4 minutes per DINO configuration (the upstream per-image randomized-PCA
foreground mask dominates), six CLIP categories about 15 minutes; the CPU-only
Part 3 E verifier takes seconds. The full Part 1 + Part 2 + verification + plot and
failure export + fusion + Direction E job completed in 3 h 29 min (exit 0).

## What reproduces

- **Pipeline chain**: every command above runs on Linux after the POSIX FAISS/curl
  adjustments; Part 1 verifiers (image and recomputed pixel/AUPRO metrics), Part 2
  smoke tests, contract checks, per-group metrics, fusion and the Direction E verifier
  all complete without manual intervention.
- **Part 1 template baseline**: reproduces the archived image/pixel/AUPRO metrics to
  numerical precision (differences <= 3e-4, mostly <= 1e-7) on the new OS/OpenCV build.
- **Part 2 DINO + CLIP**: all 78 configurations completed and matched the archive.
  image AUROC/AP/validation FPR/test FPR differ by exactly 0; pixel AUROC differs by
  at most 1.3e-7, pixel AP by 5.8e-7 and AUPRO by 1.5e-6 (float noise); DINO native
  scores differ by at most 2e-4. The 78-group / 16,692-map verifier passed and
  recomputed three pixel-metric groups from the raw maps. The reference lists, frozen
  caches and metrics are deterministic across the different torch/CUDA build.
- **Part 3 D fusion**: 24/24 archived zscore/rank numbers were reproduced exactly on
  the regenerated Part 2 predictions (1-shot DINO 0.9440 -> fused 0.9620, 8-shot
  0.9665 -> 0.9704; recall/FPR and CLIP-alone values also identical). A missing parent
  directory for the default output path is now created automatically.
- **Part 3 E**: `verify_retrieval.py` passes on a fresh clone (2,722 source cells,
  288 macro checks, 43 comparisons), with the documented one-argument form now writing
  to a temporary directory.

## What does not reproduce bit-for-bit

- **Part 1 autoencoder metrics**: training is nearly identical (validation MSE within
  ~1e-5 of the archive), but the best-normal-validation checkpoint is selected at epoch
  9 vs 10 for cashew and fryum because the two epochs are almost tied. That flips the
  saved checkpoint and changes the archived test metrics (fryum image AUROC 0.8126 vs
  0.7098). Other categories differ by <= 0.014 AUROC. This is training/hardware
  nondeterminism plus near-tie checkpoint selection, not a pipeline break. A rerun on
  the recorded GPU would be needed for the exact archived autoencoder numbers.
- **Direction A features**: the harvest used an unseeded randomized PCA foreground mask
  in the original run. The current code pins `random_state=42` (so future harvests are
  deterministic), but archived Direction A/D numbers were produced with the unseeded
  version and can shift slightly when re-harvested.
- **Direction F**: the archived per-group `offline_metrics.json`/`reviewed_metrics.json`
  consumed by `summarize.py` have no producer in the published tree; the aggregate
  `offline.csv`/`reviewed.csv` can be regenerated, but the summarizer needs those
  archived JSON files (or an extension of the scripts).
- **Hardware-gated studies**: `run_dino_real.py` and several follow-up evaluation
  scripts assert an RTX 4060 device name, and the A4500 sweep driver is not published.
  Those results remain archive-only on other hardware.

## Notes for reproducing on other Linux clusters

1. Install the Part 2 overlay exactly as documented; the runner does not assert the
   NumPy version, so verify `part2/.deps` exists before launching full runs.
2. Long links to dataset/model hosts may need resume/chunked downloads; validate the
   official SHA256 values before use.
3. Use a fresh `CVPROJECT_PART2_OUTPUT` root for a new environment. The run identity
   covers repository sources and the reference list but not the weight files or the
   installed torch version, so different model builds can share an output root.


## Direction A update (2026-12-12)

The complete Direction A chain was reproduced on the A800 (2 h 01 min for the DINO
half and 35 min for the CLIP continuation). The DINO layer-12 and layer-fusion tables
matched exactly (72/72 rows, zero difference); clipfs matched exactly as well
(72/72 rows, zero difference; macro AUROC 0.9149/0.9226/0.9261/0.9388). The
rebuild/fidelity gate compared 960 CLIP maps with max map error 2.4e-7 and max score
error 1.8e-7, and all six categories passed G1/G2/G8. Variant tables differ by at
most 4e-4 (image) and 1.1e-7 (pixel), and the text+memory fusion table differs by at
most 1e-4 in image AUROC with identical validation/test FPR. The initial CLIP attempt
failed on a legacy dependency issue (new setuptools no longer ships pkg_resources;
ftfy/regex/tabulate/thop were absent). Pinning setuptools==78.1.0 and installing those
packages fixed the import; this requirement is now recorded here for other Linux runs.
