# Few-shot industrial visual anomaly detection on VisA

This repository contains the team's recorded experiments on six VisA products. Part 1 measures aligned template residuals and convolutional autoencoder reconstruction errors. Part 2 builds a DINOv2 patch memory bank and evaluates AnomalyCLIP. Part 3 investigates layer and score fusion, memory compression, selective review, cross-product transfer and native-resolution inference. The [Part 3 experiment catalog](part3/EXPERIMENTS.md) links each study to its code, outputs and reproduction commands.

## Try the inspection demo

The [local CPU demo](demo/README.md) runs the cross-product fine-tuned DINOv2 ViT-S/14 with nearest-neighbor patch matching on all six products using two normal references per product and an 8× compressed patch bank. Upload an image to see its score, OK/NG decision, heatmap and pixel mask, or [watch the recorded inspection](demo/inspection.mp4). The weights, reference banks and calibration thresholds are included. The course Part 3 comparison uses frozen DINO and CLIP score fusion. The demo showcases a separate cross-product experiment that fine-tunes the last four DINOv2 blocks on labeled source products and applies the recorded normal-validation thresholds.

## Project requirement versions and recorded protocol

We designed and ran these experiments using the earlier six-page Spring 2027 Project 2 brief, `AIAA3201_Project2_Few_Shot_Industrial_Visual_Anomaly_Detection_Spring2027.pdf` (Sections 5.1, 5.2 and 6.2). The five-page version now available on Canvas, `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`, specifies the sampling and calibration rules more precisely. The table shows which settings came from the brief and which we chose for the experiments.

| Setting | Earlier brief used for the experiments | Recorded implementation | Current Canvas brief |
| --- | --- | --- | --- |
| Reference sampling | Evaluate 1/2/4/8 shots with at least three random seeds. The brief leaves the seed values open. | We chose seeds 42, 43 and 44 for AnomalyDINO and reused the predictions in the Part 3 score-fusion comparison. | Use seeds 0, 1 and 2 at each shot count and reuse the selected references across methods. |
| Calibration | Choose thresholds using only normal training or validation images and state the target false-positive rate. | We split normal training images 90/10 using split seed 42, drew references from the fit split, and used the 324 held-out normal images across six products for calibration. | Reserve the first 20 normal training filenames in sorted order per product for calibration only. Use the 95th percentile of their image scores for the demo threshold. |
| Template baseline | Section 5.1 suggests aligning each test image to the closest normal template. The brief gives no fixed template count or shared AnomalyDINO reference list. | We used ECC to align up to 24 normal fit images per product and averaged successful alignments into one template. This averaging step was our implementation choice. | Use the same 1/2/4/8 normal references as AnomalyDINO and compare each test image with its closest template. |

Both briefs allow technically justified alternatives when the core task and evaluation protocol are fulfilled. The current brief specifies which normal images to use for calibration and references. The [original project notes](PROJECT_NOTES.md) summarize the earlier brief. Its "Method Flexibility" guidance (p. 2) permitted a technically sound alternative to the suggested roadmap provided it fulfilled the core task and evaluation protocol. Section 5.1 (p. 3) also allowed ECC, feature-based homography or another justified registration method. We chose ECC for registration and a single averaged normal template as our baseline variant. The current Canvas roadmap compares each test image with the closest of the shared few-shot references, so the two baselines use different reference budgets and scoring procedures.

Both briefs use the same six VisA products. All reported comparisons here use the recorded protocol. For example, the recorded 8-shot fryum banks include `007.JPG`, `011.JPG` and `001.JPG` for seeds 42, 43 and 44, respectively. The current Canvas rule reserves those three images for calibration. Reproducing the current protocol would require new reference lists, calibration thresholds and evaluations.

The Part 3 score-fusion experiment uses the original paired Part 2 predictions for all four shot budgets. The fixed equal-weight fusion changes the image decision score. Pixel localization uses the existing DINO heatmap. At 1-shot, mean image AUROC increases from 0.9440 to 0.9620. At 8-shot it increases from 0.9665 to 0.9704.

## Evidence for the six-product evaluation

The [Part 2 report](part2/REPORT.md) and [Part 3 per-product fusion results](part3/EXPERIMENTS.md#paired-score-fusion-by-product) report the recorded reference protocol.

### Five difficult test images

![Five VisA test images with ground-truth masks, anomaly heatmaps and predicted masks](results/five_difficult_examples.png)

The five columns reproduce Figure 2 of the team report. Heatmap values are displayed relative to the pixel threshold of each run. Insets enlarge small ground-truth regions. The last two columns show the DINO heatmaps before whole-image review.

| Test image and method | Observed limitation |
| --- | --- |
| Candle, template | The image was missed. Its thresholded residual missed the annotated defect entirely. |
| Normal capsules, template | Bright boundaries triggered an image-level false alarm. |
| Chewing gum, autoencoder | Reconstruction errors appeared away from the damage; the response at the defect was weak. |
| Candle, DINO with normal-side review | DINO responded to part of the defect but missed the image-level alarm. Review recovered the detection. |
| Fryum, DINO with full gray-zone review | DINO correctly flagged the image and its predicted mask covered the tiny defect. Review reversed the correct alarm. |

A separate Part 2 result illustrates why the operating threshold matters for capsules. With 1-shot AnomalyDINO, reference seed 42 and the native image threshold, 74 of 100 anomalous capsule images were missed and none of the 60 normal images triggered an alarm. The third row of the [DINO failure panel](results/part2_course448/dino_failures.png) shows one such miss. Its score of 0.1956 fell below the 0.3141 image threshold even though the predicted pixel mask covered the annotated defect. [Case inventory](results/part2_course448/failure_cases_24.csv) · [All recorded errors at this operating point](results/part2_course448/failure_inventory.csv)

The [resource measurements](results/part2_course448/efficiency.csv) include stage times and peak allocated GPU memory. The [timing notes](part2/REPORT.md#files-to-retain-and-timing-limits) explain cache reuse and interrupted timers. A same-device, per-image timing comparison for the full template, DINO and fused pipelines is still outstanding.

## Model weights

The runnable demo includes its FP32 DINOv2 ViT-S/14 inference modules, six reference banks and calibration values. For the exact files used in the recording, download the [pinned GitHub archive](https://github.com/faer1max/ComputerVison_project2/archive/09b55928e1d89f36d6846d18823f78682a865137.zip) and open `demo/assets/d8/`. The shared encoder uses `prefix.torchscript` and `middle.torchscript`. The frozen `teacher.torchscript` supplies foreground features. The fine-tuned modules use training seed 102 and the banks use reference seed 42.

| Fine-tuned module | Training products | Held-out products | Selected step |
| --- | --- | --- | ---: |
| `tail-A.torchscript` | capsules, fryum, pipe_fryum | candle, cashew, chewinggum | 180 |
| `tail-B.torchscript` | candle, cashew, chewinggum | capsules, fryum, pipe_fryum | 60 |

For Part 1, follow the [autoencoder training instructions](part1/README.md) to regenerate the per-product weights. For Part 2, the [preparation guide](PREPARATION.md) identifies the upstream DINOv2 weights and the MVTec-trained AnomalyCLIP checkpoint. The course Part 3 score fusion uses saved predictions from these frozen models and has no additional learned weights.

### DINOv2 cross-product fine-tuning and ablations

The [pinned checkpoint collection](https://huggingface.co/faer1max/AIAA3201-VisA-Anomaly-Detection/tree/03b11e33636552fecdac6caac3b5f5b03b61d909/dino_real_4060) contains 48 source-validation selections covering eight training variants, two complementary product folds and training seeds 101, 102 and 103. The release also includes the other 24 checkpoints from the final-four-block full fine-tuning runs, giving steps 0, 30, 60, 120 and 180 for every fold and seed of that variant. The [manifest](https://huggingface.co/faer1max/AIAA3201-VisA-Anomaly-Detection/resolve/03b11e33636552fecdac6caac3b5f5b03b61d909/dino_real_4060/CHECKPOINTS.csv) lists every filename, training and held-out product group, selected step, size and SHA-256 digest.

From the repository root, use the Hugging Face CLI to download the files into the paths expected by the study code:

```powershell
hf download faer1max/AIAA3201-VisA-Anomaly-Detection --revision 03b11e33636552fecdac6caac3b5f5b03b61d909 --include "dino_real_4060/*" --local-dir outputs/part3
```

Each training checkpoint contains the trainable parameter subset. Prepare the original DINOv2 ViT-S/14 backbone as described in [PREPARATION.md](PREPARATION.md), then use the matching variant in the [cross-product training and evaluation code](experiments/cross_category_study). The two training checkpoints behind the demo are `A/D8-102/step-180.pt` and `B/D8-102/step-060.pt` under `outputs/part3/dino_real_4060/`. The native-resolution continuation starts from `B/D8-101/step-180.pt`. The [Part 3 experiment guide](part3/EXPERIMENTS.md) gives the experiment commands.

## Reproduction coverage

Parts 1 and 2 have data preparation, model acquisition, training or inference, evaluation and verification commands. They require the documented Windows environment, the VisA dataset and the specified weights. The Part 3 fusion result was replayed from the original Part 2 predictions. A Linux/A800 reproduction of the core chain, including the parts that reproduce exactly and the parts that do not, is recorded in [docs/HPC_REPRODUCTION.md](docs/HPC_REPRODUCTION.md). The release has not undergone a fresh-machine, end-to-end rerun of every experiment.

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

Inspect the [few-shot curves](results/part2_course448/few_shot_curves.png), [classified failure cases](results/part1_course448/FAILURE_ANALYSIS.md) and [method comparisons](results/part12_comparison/README.md). The paired fusion experiment uses the DINO map for localization and adds CLIP inference for the image score. The inspection demo uses the separate supervised DINOv2 fine-tuning experiment.
