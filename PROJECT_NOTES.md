# Course requirement reference and project scope

The current course brief is the five-page `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`. The [main README](README.md) describes the current course comparison. The [earlier technical checklist](docs/PART1_PART2_REQUIREMENT_CHECKLIST.md) documents the six-page brief and its archived experiment.

All three parts are mandatory. Parts 1/2 provide classical normal-only baselines and official foundation-model reproduction. Part 3 must implement at least one justified improvement for a specific failure mode, retaining a frozen main backbone unless studying a small adapter. Negative improvement results still require controlled ablations and failure analysis.

Use the official VisA single-class split and six assigned products. Reserve the first 20 sorted normal training filenames in each product for calibration, then share the 1/2/4/8 references selected with seeds 0/1/2 across the template baseline, AnomalyDINO and the Part 3 improvement. Report per-product and macro image and pixel AUROC, seed mean and standard deviation, resource measurements with device and stage boundaries, and five difficult examples. Autoencoder, standalone AnomalyCLIP, AP and AUPRO are optional.

Submit a 6–8 page CVPR LaTeX report excluding references and an inspection demo packaged as `anomaly_demo.zip` with video and representative outputs. The abstract ends with the public GitHub link. Related Work covers all ten recommended papers. Present methods, quantitative and qualitative experiments, ablations, failures and conclusions. Submit code through the public GitHub repository. An arXiv upload is optional. If using it, switch to camera-ready mode and put the arXiv ID on the first Canvas page.
