# Few-shot industrial visual anomaly detection on VisA

The five-page Project 2 brief defines the main experiment. On six VisA products, we compare closest-template difference, official frozen AnomalyDINO, and an image-score fusion of AnomalyDINO with frozen AnomalyCLIP. Start with the checkpoint-to-results commands below. The [recorded cross-product D8 study](part3/EXPERIMENTS.md) and its [CPU browser demo](demo/README.md) use a separate reference protocol.

## Reproduce from checkpoints

Run from the repository root in Windows PowerShell with Python 3.11 and a CUDA GPU. The full run was tested on an RTX 4060 Laptop GPU with PyTorch 2.12.0+cu130. Allow space for the 1.9 GB VisA archive, model weights, and about 4 GB of forward caches. The template method uses normal images directly. Both neural models load frozen checkpoints for forward inference. Part 3 uses an equal-weight formula.

1. Follow [environment, upstream sources and VisA preparation](PREPARATION.md), sections 1–4. This pins the official AnomalyDINO, DINOv2 and AnomalyCLIP code, downloads the original DINOv2 ViT-S/14 and CLIP ViT-L/14@336px weights into `weights/`, and prepares the VisA official `1cls.csv` split. The pinned AnomalyCLIP source includes the MVTec-trained prompt checkpoint at `external/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth`, intended for VisA evaluation. If the official DINO download is unavailable, [stage and verify the original-format file](PREPARATION.md#safe-fallback-when-the-upstream-dino-tls-endpoint-is-unavailable).
2. Install the [compatible Part 2 dependencies and CPU FAISS sidecar](part2/README.md#install-isolated-compatibility-dependencies). AnomalyCLIP imports its compatibility packages from `part2/.deps`. The stage timing command uses CPU FAISS.
3. Run the six-category comparison. Optional `--smoke --categories candle` on the two forwards, the two evaluation commands and the timing command checks the pipeline on four test images in a separate output subdirectory. Use a fresh output directory when changing checkpoint files, code or data.

```powershell
$env:CVPROJECT_ASSETS = (Get-Location).Path
$env:CVPROJECT_DATA_ROOT = Join-Path (Get-Location) 'data/VisA'

python course_v2/forward.py dino --output outputs/course_v2
python course_v2/forward.py clip --output outputs/course_v2
python course_v2/evaluate.py template --output outputs/course_v2
python course_v2/evaluate.py dino --output outputs/course_v2
python course_v2/time_retrieval.py --output outputs/course_v2
python course_v2/export.py --output outputs/course_v2 --results results/course_v2
```

The DINO evaluation also computes fusion. Each completed category writes a checkpoint-feature cache, calibration and test scores, per-run metrics, and representative heatmaps under `outputs/course_v2/full/<category>/`. The export verifies the reference/calibration assignments and produces the per-seed, per-product and macro CSVs.

## Evaluation protocol

- Use the official VisA `1cls` split for candle, capsules, cashew, chewinggum, fryum and pipe_fryum. Evaluate all 960 test images, with all-zero ground-truth masks for normal images. All models use RGB at 448 × 448 with bilinear resizing and nearest-neighbor ground-truth masks.
- For each product, sort normal training filenames, reserve the first **20** exclusively for calibration, then draw nested **1/2/4/8-shot** prefixes with seeds **0, 1 and 2** from the remaining sorted filenames. All three methods reuse these selections. Image decisions use a score strictly above the linear 95th percentile of the 20 normal scores.
- The template baseline picks the single reference with the smallest mean absolute RGB difference. It smooths and morphologically opens the grayscale residual map and scores its highest 1% of pixels. AnomalyDINO uses official agnostic foreground masking, eight reference rotations, exact 1-NN and official native top-1% patch scoring. GPU exact search is checked against CPU FAISS.
- The improvement addresses cases where tiny defects produce a local response yet a weak DINO image score. Normalize the native DINO and CLIP image scores using the means and standard deviations of the 20 normal calibration images, then average them at fixed 1:1 weight. Fusion retains the exact DINO heatmap, so pixel AUROC is identical. Report image AUROC from continuous scores, pixel AUROC from all test pixels, and sample standard deviation over seeds after equally averaging the six products within each seed.

[Calibration images](results/course_v2/calibration_images.csv) · [Shared reference filenames](results/course_v2/reference_selections.csv) · [Per-product and seed results](results/course_v2/per_seed_category.csv) · [Macro mean and sample SD](results/course_v2/macro.csv) · [CLIP-only image baseline](results/course_v2/clip_only.csv) · [Small-defect analysis](results/course_v2/small_defects.csv) · [Five difficult cases](results/course_v2/five_difficult_cases.png)

| Normal references | Template image AUROC | AnomalyDINO image AUROC | Fusion image AUROC | DINO and fusion pixel AUROC |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 60.51% | 94.59% | 95.43% | 98.09% |
| 2 | 60.75% | 95.45% | 96.02% | 98.36% |
| 4 | 61.42% | 96.27% | 96.71% | 98.55% |
| 8 | 64.57% | 96.82% | 96.96% | 98.69% |

At one shot, fusion raises macro image recall from 80.94% to 88.67% at the normal-calibrated operating points. Test false-positive rate rises from 13.37% to 16.54%. The ranking gain comes with a higher false-alarm rate at this operating point.

## Stage timings

Encoder forward uses batch size 1, three warm-up images, CUDA-event timings, and peak allocated GPU memory on an RTX 4060 Laptop GPU. The interval covers the visual encoder on a preprocessed 448 × 448 tensor. Retrieval uses four CPU FAISS threads on an Intel Core Ultra 7 155H and times only exact 1-NN queries on already extracted and normalized features. Each group repeats the same test queries three times, using the first 12 test images with nonempty foreground queries among those sampled. Its table also gives descriptor bank size. Compare encoder entries within the GPU table and retrieval entries within the CPU table. The two timings measure different stages on different devices.

[Encoder forward](results/course_v2/encoder_forward.csv) · [Vector retrieval](results/course_v2/retrieval.csv)

## Run the course inspection demo

The course demo accepts a VisA product image, uses the seed-0 two-shot AnomalyDINO bank, and calibrates on the 20 reserved normal training images. Run it after asset preparation.

```powershell
python course_v2/inspect_image.py --category candle --image data/VisA/candle/Data/Images/Anomaly/001.JPG --output outputs/course_demo
```

Open `outputs/course_demo/prediction.png` for the image, continuous heatmap overlay and pixel mask. `prediction.json` records the input score, Q95 cutoff, OK/NG decision, reference filenames and calibration filenames.

The [recorded course demo package](anomaly_demo.zip) contains the two inspected inputs, a command-and-result walkthrough video and their prediction panels and scores.

## Published cross-product checkpoints

The supplementary cross-product checkpoints are published on [Hugging Face](https://huggingface.co/faer1max/AIAA3201-VisA-Anomaly-Detection). The pinned revision includes 48 source-validation selections and 24 other final-four-block checkpoints. Each file contains the trainable parameter subset to apply on top of the original DINOv2 ViT-S/14 backbone. The [manifest](https://huggingface.co/faer1max/AIAA3201-VisA-Anomaly-Detection/resolve/03b11e33636552fecdac6caac3b5f5b03b61d909/dino_real_4060/CHECKPOINTS.csv) records each fold, arm, seed, step and SHA-256 checksum.

```powershell
python -m pip install huggingface_hub
hf download faer1max/AIAA3201-VisA-Anomaly-Detection --revision 03b11e33636552fecdac6caac3b5f5b03b61d909 --include "dino_real_4060/*" --local-dir outputs/part3
```

The deployed D8 pair uses `A/D8-102/step-180.pt` and `B/D8-102/step-060.pt` under `outputs/part3/dino_real_4060/`. The [supplementary CPU demo](demo/README.md) also ships inference-ready TorchScript files and reference banks. Its two-command quick start runs without the raw VisA archive.

Prebuilt standalone bundles for Windows x64, Linux x64 and Apple Silicon macOS are attached to [GitHub Releases](https://github.com/faer1max/ComputerVison_project2/releases). They contain the TorchScript encoder, the six reference banks and the example images, so no Python environment or VisA download is needed; see [the demo packaging recipe](packaging/README.md).

Replay the published D8-102 checkpoints on the original six-product target split and reference banks. The evaluation selects the published source-validation steps from the manifest, checks their SHA-256 digests, restores their parameters and exports target metrics.

```powershell
python experiments/cross_category_study/replay_checkpoints.py --checkpoints outputs/part3/dino_real_4060 --output outputs/part3/dino_checkpoint_replay
```

Add `--smoke` for a short check, or pass `--arms D0 D1 D2 D3 D4 D5 D6 D7 D8 --seeds 101 102 103` for the published arm/seed grid. The output directory contains the frozen-feature cache and the target metrics and predictions for each fold, reference seed and bank compression.

## Project requirement versions and recorded protocol

The earlier report and supplemental studies use seeds 42, 43 and 44, a random 90/10 normal split and, for the classical baseline, an ECC-aligned mean template built from up to 24 references. The [Part 2 report](part2/REPORT.md), [Part 3 experiments](part3/EXPERIMENTS.md) and [Linux A800 reproduction log](docs/HPC_REPRODUCTION.md) document that archived run. The current comparison and course demo above use the five-page brief's shared reference and calibration rules.
