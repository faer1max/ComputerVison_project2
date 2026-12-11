# Part 3. Calibrated DINO and CLIP score fusion

Run both full Part 2 benchmarks first. From the repository root run `python part3/direction_d/fusion_gain_vs_shot.py`. By default it reads outputs/course448/part2/full. To reuse an existing run, set CVPROJECT_PART2_OUTPUT to its parent directory containing full. NumPy and the Python standard library are sufficient after the predictions have been generated.

For each product, reference seed and shot budget, take the mean of the highest-scoring 1% of each model's heatmap. Standardize each model's scores using its normal validation mean and sample standard deviation, then average the two standardized scores with equal weights. Apply the 95th percentile of the fused normal validation scores (higher quantile, strict greater-than decision). Pixel localization still uses DINO's heatmap. The paired control uses the same DINO scores, image identities and evaluation code. The JSON also includes a CLIP global-score alternative and an exploratory within-split rank comparison.

| References | DINO image AUROC | Fused image AUROC |
| --- | ---: | ---: |
| 1 | 0.9440 | 0.9620 |
| 2 | 0.9473 | 0.9631 |
| 4 | 0.9579 | 0.9668 |
| 8 | 0.9665 | 0.9704 |

At one reference, recall rose from 78.83% to 83.61% with false positives on normal images falling from 7.50% to 7.28%. At four references the false-positive rate increased from 7.04% to 7.28%. Each mean weights products equally within seed and then averages the three seeds. The paired DINO column uses its heatmap score. Part 2 separately reports the official native image score.
