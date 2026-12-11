"""Score a frozen-text visual model using the project's exact 448 px protocol."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/cross_category_study"))
from dino_real_metrics import evaluate, mask_for, scores


def source_fractions():
    path = ROOT / "outputs/part3/clip_prompt_study/fraction_selection.json"
    record = json.loads(path.read_text(encoding="utf8"))
    return {fold: float(record[fold]["fraction"]) for fold in ("A", "B")}


def mask_for_row(row):
    return mask_for(row["mask"] if row["label"] == "anomaly" else None)


def _paths(rows):
    return [row["image"] if isinstance(row, dict) else str(row) for row in rows]


@torch.inference_mode()
def _forward(rows, predict, batch_size):
    paths = _paths(rows)
    maps = np.empty((len(paths), 448, 448), dtype=np.float32)
    native = np.empty(len(paths), dtype=np.float32)
    grids = np.empty((len(paths), 32, 32, 2), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        images = paths[start:start + batch_size]
        global_logits, patch_logits = predict(images)
        count = len(images)
        if global_logits.shape != (count, 2) or patch_logits.shape != (count, 1024, 2):
            raise ValueError("Expected normal/anomaly logits for CLS and 1024 patches")
        s = slice(start, start + count)
        native[s] = global_logits.float().softmax(-1)[:, 1].cpu().numpy()
        grid = patch_logits.float().softmax(-1).reshape(count, 32, 32, 2)
        grids[s] = grid.cpu().numpy()
        spatial = F.interpolate(grid.permute(0, 3, 1, 2), (448, 448),
                                mode="bilinear", align_corners=False)
        heat = ((spatial[:, 1] + 1 - spatial[:, 0]) / 2).cpu().numpy()
        gaussian_filter(heat, sigma=(0, 4, 4), output=maps[s])
    if not (np.isfinite(maps).all() and np.isfinite(native).all()):
        raise ValueError("Nonfinite CLIP predictions")
    return maps, native, grids


def score_category(rows, predict, fraction, *, cal_rows=None, output=None,
                   full=False, batch_size=2):
    """Evaluate one product; predict receives image paths, returns temperature-scaled logits."""
    if not rows or not 0 < fraction <= 1 or batch_size < 1:
        raise ValueError("Invalid evaluation rows, fraction or batch size")
    frame = pd.DataFrame(rows)
    maps, native, grids = _forward(rows, predict, batch_size)
    metrics, image_scores = evaluate(frame, maps, fraction, full=full)
    del maps
    anomaly = frame.label.eq("anomaly").to_numpy()
    metrics["native_auroc"] = float(roc_auc_score(anomaly, native))
    if cal_rows:
        if set(_paths(cal_rows)) & set(_paths(rows)):
            raise ValueError("Calibration images overlap evaluation images")
        cal_maps, _, _ = _forward(cal_rows, predict, batch_size)
        threshold = float(np.quantile(scores(cal_maps, fraction), .95, method="higher"))
        metrics.update(image_threshold=threshold,
                       pixel_threshold=float(np.quantile(cal_maps, .99, method="higher")),
                       test_fpr=float(np.mean(image_scores[~anomaly] > threshold)),
                       test_fnr=float(np.mean(image_scores[anomaly] <= threshold)))
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".pending")
        with tmp.open("wb") as f:
            np.savez_compressed(f, image=frame.image.to_numpy(dtype=str),
                                label=anomaly, image_score=image_scores, native_score=native,
                                fraction=fraction, patch_probability=grids)
        os.replace(tmp, path)
    return metrics
