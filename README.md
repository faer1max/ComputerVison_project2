# Few-shot industrial visual anomaly detection on VisA

This repository contains the team's recorded experiments on six VisA products. Part 1 measures aligned template residuals and convolutional autoencoder reconstruction errors. Part 2 builds a DINOv2 patch memory bank and evaluates AnomalyCLIP. Part 3 investigates layer and score fusion, memory compression, selective review, cross-product transfer and native-resolution inference. The [Part 3 experiment catalog](part3/EXPERIMENTS.md) links each study to its code, outputs and reproduction commands.

## Try the inspection demo

Upload a product image to the [local CPU demo](demo/README.md) or [watch the 20-second recording](demo/inspection.mp4). The demo includes the six product templates and shows the anomaly score, OK/NG decision and pixel heatmap. The two cashew examples can run immediately after installing the demo dependencies.

## Project requirement versions and recorded protocol

We designed and ran these experiments using the earlier six-page Spring 2027 Project 2 brief, `AIAA3201_Project2_Few_Shot_Industrial_Visual_Anomaly_Detection_Spring2027.pdf` (Sections 5.1, 5.2 and 6.2). The five-page version now available on Canvas, `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`, specifies the sampling and calibration rules more precisely. The table shows which settings came from the brief and which we chose for the experiments.

| Setting | Earlier brief used for the experiments | Recorded implementation | Current Canvas brief |
| --- | --- | --- | --- |
| Reference sampling | Evaluate 1/2/4/8 shots with at least three random seeds. The brief leaves the seed values open. | We chose seeds 42, 43 and 44 for AnomalyDINO and reused the predictions in the Part 3 score-fusion comparison. | Use seeds 0, 1 and 2 at each shot count and reuse the selected references across methods. |
| Calibration | Choose thresholds using only normal training or validation images and state the target false-positive rate. | We split normal training images 90/10 using split seed 42, drew references from the fit split, and used the 324 held-out normal images across six products for calibration. | Reserve the first 20 normal training filenames in sorted order per product for calibration only. Use the 95th percentile of their image scores for the demo threshold. |
| Template baseline | Section 5.1 suggests aligning each test image to the closest normal template. The brief gives no fixed template count or shared AnomalyDINO reference list. | We used ECC to align up to 24 normal fit images per product and averaged successful alignments into one template. This averaging step was our implementation choice. | Use the same 1/2/4/8 normal references as AnomalyDINO and compare each test image with its closest template. |

The earlier brief explicitly allowed flexibility in Part 1. Its "Method Flexibility" guidance (p. 2) permitted a technically sound alternative to the suggested roadmap provided it fulfilled the core task and evaluation protocol. Section 5.1 (p. 3) also allowed ECC, feature-based homography or another justified registration method. We chose ECC for registration and a single averaged normal template as our baseline variant. The current Canvas roadmap compares each test image with the closest of the shared few-shot references, so the two baselines use different reference budgets and scoring procedures.

Both briefs use the same six VisA products. All reported comparisons here use the recorded protocol. For example, the recorded 8-shot fryum banks include `007.JPG`, `011.JPG` and `001.JPG` for seeds 42, 43 and 44, respectively. The current Canvas rule reserves those three images for calibration. Reproducing the current protocol would require new reference lists, calibration thresholds and evaluations.

The Part 3 score-fusion experiment uses the original paired Part 2 predictions for all four shot budgets. The fixed equal-weight fusion changes the image decision score. Pixel localization uses the existing DINO heatmap. At 1-shot, mean image AUROC increases from 0.9440 to 0.9620. At 8-shot it increases from 0.9665 to 0.9704.

## Reproduction coverage

Parts 1 and 2 have data preparation, model acquisition, training or inference, evaluation and verification commands. They require the documented Windows environment, the VisA dataset and the specified weights. The Part 3 fusion result was replayed from the original Part 2 predictions. The release has not undergone a fresh-machine, end-to-end rerun of every experiment.

The Direction E verifier rebuilds the comparisons from the published per-product measurements. The original GPU sweep driver is unavailable, so the archive cannot regenerate those timings from scratch. Fresh hosted Qwen predictions require compatible service access and may vary between calls. Several cross-product experiments require an RTX 4060 and upstream training outputs. See the [experiment-specific prerequisites and results](part3/EXPERIMENTS.md).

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
