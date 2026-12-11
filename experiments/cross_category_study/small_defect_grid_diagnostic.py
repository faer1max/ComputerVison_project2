"""Measure the effect of grid sampling on annotated source-validation defects."""
from audit_d8_checkpoints import OUT, RUN
from dino_real_data import GROUPS, dists2map
from dino_real_metrics import mask_for, ranking_metrics
from run_dino_real import load_json
import numpy as np
import pandas as pd

rows = []
data = load_json(RUN / "manifest.json")["data"]
for group, categories in GROUPS.items():
    for category in categories:
        for row in data[category]["holdout"]:
            if row["label"] != "anomaly":
                continue
            mask = mask_for(row["mask"])
            if not 0 < mask.mean() <= .01:
                continue
            item = dict(source=group, category=category, image=row["image"], area_pixels=int(mask.sum()))
            for side in (32, 56):
                width = 448 // side
                coverage = mask.reshape(side, width, side, width).mean(axis=(1, 3)).astype(np.float32)
                smoothed = dists2map(coverage, (448, 448, 3))
                item[f"ap_{side}"] = ranking_metrics(smoothed[mask], np.sort(smoothed[~mask]))[1]
            rows.append(item)
frame = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
frame.to_csv(OUT / "source_small_defect_grid.csv", index=False)
for name, group in frame.groupby("category"):
    print(name, len(group), group.ap_32.mean(), group.ap_56.mean())
print("macro", frame.groupby("category")[["ap_32","ap_56"]].mean().mean())
