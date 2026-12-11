"""CPU evaluation of DINO or Qwen patch grids using the Part 3 heatmap protocol."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label as label_regions
from sklearn.metrics import auc, average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "part3/direction_a/local"))
from evaluate_few_shot import image_score, to_map

SIZE = 448
PIXELS = SIZE * SIZE


@lru_cache(maxsize=1)
def _annotations(mask_files):
    """Keep one category's ground truth in memory between models and seeds."""
    rows = []
    for path in mask_files:
        if path is None:
            rows.append((None, (), 0))
            continue
        with Image.open(path) as src:
            mask = np.asarray(src.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
        components, count = label_regions(mask, structure=np.ones((3, 3), dtype=np.uint8))
        indices = np.flatnonzero(mask)
        regions = ()
        if count:
            ids = components.ravel()[indices]
            positions = indices[np.argsort(ids, kind="stable")]
            boundaries = np.bincount(ids, minlength=count + 1)[1:].cumsum()[:-1]
            regions = tuple(np.split(positions, boundaries))
        rows.append((mask.ravel(), regions, len(indices)))
    return rows


def _pixel_metrics(background, regions):
    """Exact tie-aware AUROC/AP; reuse the sorted negatives for region overlap."""
    if not background.size or not regions:
        raise ValueError("Pixel metrics require both background and annotated defect pixels")
    background.sort()
    for region in regions:
        region.sort()
    positive = np.concatenate(regions)
    levels, counts = np.unique(positive, return_counts=True)
    below = background.searchsorted(levels, side="left")
    same = background.searchsorted(levels, side="right") - below
    auroc = np.average((below + 0.5 * same) / background.size, weights=counts)
    true_positives = np.cumsum(counts[::-1])[::-1]
    false_positives = background.size - below
    ap = np.average(true_positives / (true_positives + false_positives), weights=counts)

    # For float32 inputs, s >= float64 threshold is equivalent to comparing
    # against its float32 ceiling. This avoids casting the full background to f64.
    low = float(min(background[0], levels[0]))
    high = float(max(background[-1], levels[-1]))
    thresholds = np.r_[np.inf, np.linspace(high, low, 200)]
    cut = thresholds.astype(np.float32)
    round_down = cut.astype(np.float64) < thresholds
    cut[round_down] = np.nextafter(cut[round_down], np.float32(np.inf))
    fpr = (background.size - background.searchsorted(cut)) / background.size
    overlap = np.mean([(r.size - r.searchsorted(cut)) / r.size for r in regions], axis=0)
    unique, start = np.unique(fpr, return_index=True)
    best_overlap = np.maximum.reduceat(overlap, start)
    inside = unique < 0.3
    aupro = auc(np.r_[unique[inside], 0.3],
                np.r_[best_overlap[inside], np.interp(0.3, unique, best_overlap)]) / 0.3
    return dict(pixel_auroc=float(auroc), pixel_ap=float(ap), aupro=float(aupro), regions=len(regions))


def evaluate_maps(val_grids, test_grids, test_rows, data_root):
    """Return image/pixel and small-defect metrics for one model, class and seed.

    Inputs are normal validation and full test distance grids in NHW order,
    and test rows in the same order as test_grids from VisA 1cls.csv.
    A small defect occupies over zero and below 0.2% of the resized image.
    small_recall is None when its denominator is zero.
    """
    val_grids = np.asarray(val_grids, dtype=np.float32)
    test_grids = np.asarray(test_grids, dtype=np.float32)
    if (val_grids.ndim != 3 or test_grids.ndim != 3 or not len(val_grids)
            or not len(test_grids) or len(test_grids) != len(test_rows)
            or val_grids.shape[1:] != test_grids.shape[1:]
            or val_grids.shape[1] != val_grids.shape[2]
            or not np.isfinite(val_grids).all() or not np.isfinite(test_grids).all()):
        raise ValueError("Expected aligned, finite, square NHW grids")
    if {r["label"] for r in test_rows} != {"normal", "anomaly"}:
        raise ValueError("Provide both normal and anomaly test images for one category")
    labels = np.array([r["label"] == "anomaly" for r in test_rows])
    mask_files = tuple(Path(data_root) / r["mask"] if positive else None
                       for r, positive in zip(test_rows, labels))
    annotations = _annotations(mask_files)
    areas = np.array([a for _, _, a in annotations])
    background = np.empty(len(test_grids) * PIXELS - areas.sum(), dtype=np.float32)
    regions = []
    offset = 0
    val_scores = []
    test_scores = []
    for grid in val_grids:
        field = to_map(grid, grid=grid.shape[0])
        val_scores.append(image_score(field, 0.003))
    for grid, (mask, components, _) in zip(test_grids, annotations):
        field = to_map(grid, grid=grid.shape[0]).ravel()
        test_scores.append((image_score(field, 0.003), image_score(field, 0.01)))
        negatives = field if mask is None else field[~mask]
        background[offset:offset + negatives.size] = negatives
        offset += negatives.size
        regions.extend(field[indices] for indices in components)

    scores, top1_scores = np.asarray(test_scores).T
    threshold = float(np.quantile(val_scores, 0.95, method="higher"))
    decisions = scores > threshold
    small = labels & (areas > 0) & (areas < 0.002 * PIXELS)
    result = dict(image_auroc=float(roc_auc_score(labels, scores)),
                  image_ap=float(average_precision_score(labels, scores)),
                  image_threshold=threshold, test_fpr=float(decisions[~labels].mean()),
                  recall=float(decisions[labels].mean()), small_count=int(small.sum()),
                  small_hits=int(decisions[small].sum()),
                  small_recall=float(decisions[small].mean()) if small.any() else None,
                  top1_image_auroc=float(roc_auc_score(labels, top1_scores)),
                  top1_image_ap=float(average_precision_score(labels, top1_scores)))
    result.update(_pixel_metrics(background, regions))
    return result
