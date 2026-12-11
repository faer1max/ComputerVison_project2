# Inspect a product image with fine-tuned DINOv2 ViT-S/14

This browser app accompanies the archived cross-product study. The [course demo](../README.md#run-the-course-inspection-demo) uses the five-page brief's shared references and calibration split.

Choose **Browse examples** or **Upload my image**, then click **Inspect image** when the input is ready. The detector returns an anomaly score, an OK/NG decision, a heatmap overlay and a binary defect mask. The six calibrated reference banks and model weights are included. Inference runs locally on CPU without downloading a model or installing VisA.

## Run the demo

From the repository root in a Python 3.11 environment:

```powershell
python -m pip install -r demo/requirements.txt
python demo/inspect_image.py
```

Open [the inspection page](http://127.0.0.1:8765/) and choose an image source.

- **Browse examples** lets you browse the sample library by product. Choose **Normal** or **Anomalous** to load an example. The detector uses that example's product automatically.
- **Upload my image** accepts a local JPEG or PNG. Select the product shown in the photo to apply its normal references and threshold to check for defects. You can choose the file and product in either order. Changing the product keeps your uploaded image and clears the previous result.

The upload limit is 16 MiB and 25 megapixels. **Save panel** downloads the displayed result. Press Ctrl+C in the terminal to stop the server. Use `--port 8766` if the default port is occupied.

## Standalone builds

[GitHub Releases](https://github.com/faer1max/ComputerVison_project2/releases) carry zipped bundles for Windows x64, Linux x64 and Apple Silicon macOS that need no Python installation and no VisA download. Extract the archive for the platform and follow its `README.txt`. The macOS build is arm64 because the pinned PyTorch release no longer ships an Intel macOS wheel. The bundles are unsigned, so Windows SmartScreen and macOS Gatekeeper may ask for confirmation on first launch.

The bundles are produced by [`packaging/build_demo.py`](../packaging/build_demo.py), which runs PyInstaller with [`packaging/demo.spec`](../packaging/demo.spec), launches the result, checks the recorded cashew decisions and scores, and zips the folder. [`.github/workflows/build-demo.yml`](../.github/workflows/build-demo.yml) builds all three platforms; pushing a `demo-v*` tag publishes the archives as a release.

## Recorded examples

[Download the archived D8 demo package](https://github.com/faer1max/ComputerVison_project2/blob/17ff2fc0f580ee746180f0b6cf0a4070b350e040/anomaly_demo.zip) for the video, three sample inputs, and their prediction panels and scores.

The [browser recording](inspection.mp4) shows both input modes. It starts with bundled cashew and candle examples, then switches to **Upload my image**. The Windows file picker shows the selection of `001.JPG` from `candle/Data/Images/Anomaly/`. The detector scores the uploaded image at 0.3500 and returns NG against the candle threshold of 0.1901. The table gives the two bundled cashew results. Scores below are CPU outputs, rounded to six decimals.

| Input | VisA path under cashew/Data/Images | Label | Score | Threshold | Decision | Output |
| --- | --- | --- | ---: | ---: | --- | --- |
| [Sample A](examples/sample-a.jpg) | Normal/377.JPG | Normal | 0.067689 | 0.202562 | OK | [Panel](results/sample-a.png) · [JSON](results/sample-a.json) |
| [Sample B](examples/sample-b.jpg) | Anomaly/000.JPG | Anomalous | 0.539979 | 0.202562 | NG | [Panel](results/sample-b.png) · [JSON](results/sample-b.json) |

We chose these examples to illustrate both decisions. The detector misses the previous demo's anomalous cashew, `Anomaly/078.JPG`: its archived score of 0.122059 falls below the same threshold. The detector receives only the image pixels and the selected category.

The examples were selected to show both OK and NG decisions. Their original VisA test filenames are listed below.

| Product | Normal example | Anomalous example |
| --- | --- | --- |
| candle | 0790.JPG | 001.JPG |
| cashew | 377.JPG | 000.JPG |
| chewinggum | 352.JPG | 000.JPG |
| capsules | 062.JPG | 001.JPG |
| fryum | 023.JPG | 000.JPG |
| pipe_fryum | 023.JPG | 000.JPG |

## Model selection and performance

We selected the 448 × 448, cross-product fine-tuned DINOv2 ViT-S/14 with two-shot nearest-neighbor patch matching with 8× greedy k-center compression for its six-product image-level performance. The training procedure fine-tunes the final four transformer blocks of DINOv2 ViT-S/14 using labeled defects from a separate source group. Each target product supplies two normal reference images. Eight rotations per reference form the initial bank of 16,384 patch vectors. Compression retains 2,048 vectors per product (3 MiB). A separate native-resolution 8-shot experiment covers only capsules, fryum and pipe_fryum. [Six-product comparison](../results/part3/dino_real_4060/target_macro.csv) · [Native-resolution results](../results/part3/native_kshot/macro.csv)

| Six-product evaluation | Macro accuracy at the calibrated thresholds | Image AUROC | Pixel AP |
| --- | ---: | ---: | ---: |
| Fine-tuned DINOv2, 8× bank, averaged across training seeds 101–103 and reference seeds 42–44 | 90.70% | 0.9723 | 0.5576 |
| Fine-tuned DINOv2, 8× bank, fixed demo weights and references (102 / 42) | 91.24% | 0.9776 | 0.5070 |

Among the 15 configurations in the six-product, 448 × 448, two-shot DINO transfer study, fine-tuned DINOv2 with 8× compression had the highest mean image accuracy and image AUROC. The 4× bank was close (90.66% accuracy, 0.97219 image AUROC). The full bank had the highest pixel AP (0.5609). Within the nine seed pairs for this compressed model, the deployed pair (102 / 42) ranked first by image AUROC and second by accuracy. The pair (101 / 42) had the highest accuracy (91.73%) and an image AUROC of 0.97038.

These figures come from the original held-out predictions for 960 images. Accuracy is the fraction of correct OK/NG decisions within each product, averaged equally across the six products. The first row also averages the nine seed pairs. The CPU demo was checked against archived GPU predictions on one normal and one anomalous image per product. All 12 decisions matched, scores differed by less than 0.000002, and each binary mask differed by at most one pixel. [Per-product experiment records](../results/part3/dino_real_4060/target_per_category.csv)

| Target products | Fine-tuning source | Source-validation checkpoint for seed 102 |
| --- | --- | ---: |
| candle, cashew, chewinggum | A (capsules, fryum, pipe_fryum) | Step 180 |
| capsules, fryum, pipe_fryum | B (candle, cashew, chewinggum) | Step 60 |

## From pixels to a decision

The app resizes the RGB input to 448 × 448 and applies ImageNet normalization. The frozen encoder estimates the foreground. The fine-tuned encoder compares each patch with the category's normal bank using cosine distance. The detector masks background patches, upsamples the distance grid, applies Gaussian smoothing and averages the highest-scoring fraction of pixels selected on source validation. A score strictly above the category's normal-validation 95th-percentile threshold produces NG. The heatmap colors are scaled per image for display. The binary mask uses a separate 99th-percentile normal-pixel threshold. Thresholds follow the recorded random normal-validation split described in the [project protocol](../README.md#project-requirement-versions-and-recorded-protocol). [Predictor](d8_detector.py) · [Thresholds and reference filenames](assets/d8/calibration.json)

## Rebuild the inference assets

Running the bundled demo requires only the two commands above. To regenerate its weights and banks, complete the [Part 3 supervised DINO cross-product run](../part3/EXPERIMENTS.md) in the project training environment. Keep the generated checkpoints, calibration results and frozen features under `outputs/part3/dino_real_4060`. From the repository root run:

```powershell
python demo/export_d8.py
```

The exporter reads each fold's selected checkpoint and reconstructs the reference banks with the original study code. It saves the shared encoder in two pieces, the frozen teacher tail and the two fine-tuned tails. All five modules use FP32. The calibration file records the two reference filenames, training seed, reference seed, source fold, step and thresholds for each category.

The encoder uses [Meta's DINOv2](https://github.com/facebookresearch/dinov2) with the team's fine-tuned blocks. Foreground masking and map construction follow [AnomalyDINO](https://github.com/dammsi/AnomalyDINO). See the [DINOv2 license](assets/d8/LICENSE-DINOv2.txt) and [AnomalyDINO license](assets/d8/LICENSE-AnomalyDINO.txt). The twelve sample images and derived panels are from VisA by Yang Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation* (ECCV 2022). [VisA project](https://github.com/amazon-science/spot-diff) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
