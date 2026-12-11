# Run the product inspection demo

This CPU demo uses the Part 1 ECC template baseline. Upload a JPEG or PNG and choose its product category to see the image-level anomaly score, OK/NG decision, heatmap overlay and binary pixel mask. The repository includes the six calibrated templates, thresholds and two sample inputs. The demo runs locally; image scoring requires no network connection, GPU, model download or VisA installation.

## Start the demo

From the repository root, use the project's Python 3.11 environment or create a clean Python 3.11 virtual environment. The demo dependencies are a subset of the tested Part 1 environment.

```powershell
python -m pip install -r demo/requirements.txt
python demo/inspect_image.py
```

Open [the local inspection page](http://127.0.0.1:8765/). Choose **Sample A** and click **Inspect image**, then repeat with **Sample B**. To inspect your own image, select its category and use the file picker. The form supports the six VisA products, JPEG/PNG files up to 16 MiB and up to 25 megapixels. Click **Save panel** to save the displayed result. Stop the server with Ctrl+C. Use `--port 8766` if the default port is in use.

## Watch a real inspection

The recording opens each example through the file picker and runs the detector. Both examples are held-out cashew images. They illustrate a correct OK and a correct NG decision; overall performance is measured on the full test split. [Watch the recording](inspection.mp4).

| Input | Reference label | Score | Threshold | Decision | Output |
| --- | --- | ---: | ---: | --- | --- |
| [Sample A](examples/sample-a.jpg) | Normal | 0.19023520 | 0.28137180 | OK | [Panel](results/sample-a.png) · [JSON](results/sample-a.json) |
| [Sample B](examples/sample-b.jpg) | Anomalous | 0.35452542 | 0.28137180 | NG | [Panel](results/sample-b.png) · [JSON](results/sample-b.json) |

The app calls [the published single-image predictor](../scripts/part1_demo.py). It resizes the input to 448 by 448, aligns it with the category template and computes a smoothed RGB residual map. The image score is the mean of the highest-scoring 1% of map values. A score strictly above the normal-validation threshold produces NG. The displayed pixel mask has a separate threshold. Ground-truth labels are used only in the table above. A high residual can also mark a pose, lighting or registration difference.

## Asset provenance

The templates and image/pixel thresholds in `assets/` come from the recorded six-category Part 1 run. See the [training and calibration instructions](../part1/README.md) to rebuild them and the [root README](../README.md) for the project's split and template protocol. The original test paths are `cashew/Data/Images/Normal/377.JPG` and `cashew/Data/Images/Anomaly/078.JPG`. The example JPEGs are renamed copies. The normal templates, overlays and masks are derived from VisA. Images and derived visual assets are attributed to Yang Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation* (ECCV 2022), under CC BY 4.0. [Official VisA project](https://github.com/amazon-science/spot-diff) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
