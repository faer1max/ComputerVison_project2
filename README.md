# Few-shot industrial visual anomaly detection on VisA

This repository contains the team's recorded experiments on six VisA products. Part 1 measures aligned template residuals and convolutional autoencoder reconstruction errors. Part 2 builds a DINOv2 patch memory bank and evaluates AnomalyCLIP. Part 3 investigates layer and score fusion, memory compression, selective review, cross-product transfer and native-resolution inference. The [Part 3 experiment catalog](part3/EXPERIMENTS.md) links each study to its code, outputs and reproduction commands.

## How the recorded experiments differ from the assignment

| Setting | Project 2 assignment | Protocol used for these results |
| --- | --- | --- |
| Reference sampling | Seeds 0, 1 and 2 | Seeds 42, 43 and 44 for the Part 2 DINO runs and the paired Part 3 fusion analysis |
| Calibration | Reserve the first 20 sorted normal training files per product and exclude them from reference selection | Random 90/10 normal fit/validation split (split seed 42). The 324 held-out normal images calibrate thresholds across six products. References come from the fit split. |
| Template baseline | Compare with the nearest template from the same 1/2/4/8 references used by DINO | ECC-align up to 24 normal fit images per product and average the successfully aligned references into one template. |

All methods use the six requested VisA products, the official 1-class test set and 448 by 448 inputs. The reference and calibration changes can affect both anomaly ranking and thresholded decisions. For example, the recorded 8-shot fryum banks use 007.JPG, 011.JPG and 001.JPG for seeds 42, 43 and 44 respectively. The assignment would reserve those three normal training files for calibration. The template and DINO comparisons also have different reference budgets. The results below describe the recorded protocol. A rerun with the assignment's reference and calibration lists would be a new experiment.

The Part 3 score-fusion experiment uses the original paired Part 2 predictions for all four shot budgets. The fixed equal-weight fusion changes the image decision score. Pixel localization uses the existing DINO heatmap. At 1-shot, mean image AUROC increases from 0.9440 to 0.9620. At 8-shot it increases from 0.9665 to 0.9704.

## Reproduction coverage

Parts 1 and 2 have data preparation, model acquisition, training or inference, evaluation and verification commands. They require the documented Windows environment, the VisA dataset and the specified weights. The Part 3 fusion result was replayed from the original Part 2 predictions. The release has not undergone a fresh-machine, end-to-end rerun of every experiment.

The Direction E verifier rebuilds the comparisons from the published per-product measurements. The original GPU sweep driver is unavailable, so the archive cannot regenerate those timings from scratch. Fresh hosted Qwen predictions require compatible service access and may vary between calls. Several cross-product experiments require an RTX 4060 and upstream training outputs. The two-round SkillOpt follow-up has offline diagnostics only. See the [experiment-specific prerequisites and results](part3/EXPERIMENTS.md).

## Reproduce the experiments

Use Windows x64 with a CUDA GPU. Run every command from the repository root in the same PowerShell session.

1. Follow [environment, source, data and weight preparation](PREPARATION.md), sections 1 through 4. These steps install Python and PyTorch, pin the upstream repositories, retrieve the original weights and prepare the official VisA split.
2. Run the training, inference and evaluation commands in [Part 1](part1/README.md). They build an ECC-aligned mean template per product, train six normal-only autoencoders for ten epochs, calibrate thresholds and export the evaluation. The single-image demo in that guide produces a score, OK/NG decision and heatmap. See the [example prediction](results/part1_course448/demo_template.png).
3. Follow [Part 2](part2/README.md) to create the isolated FAISS environment, verify the reference selections, run both full benchmarks and export per-category metrics and difficult examples. DINO uses 1, 2, 4 and 8 references. CLIP uses the MVTec-trained prompt checkpoint. The completed benchmark writes validation and test predictions under the full subdirectory of CVPROJECT_PART2_OUTPUT.
4. Follow the [Part 3 reproduction guide](part3/EXPERIMENTS.md) for the full set of studies. For the paired score-fusion experiment, run the command below. It reads those predictions, checks that the two models scored the same files in the same order, and writes the six-category macro results and sample standard deviations to part3/direction_d/fusion_gain_vs_shot.json.

```powershell
python part3/direction_d/fusion_gain_vs_shot.py
```

Inspect the [few-shot curves](results/part2_course448/few_shot_curves.png), [classified failure cases](results/part1_course448/FAILURE_ANALYSIS.md) and [method comparisons](results/part12_comparison/README.md). The Part 3 image-level decision uses the DINO localization map for pixel output. Fusion adds the cost of CLIP inference.
