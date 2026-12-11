"""Image and pixel metrics using the Part 2 threshold and region conventions."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from sklearn.metrics import auc, average_precision_score, roc_auc_score

from dino_real_data import common, score_maps, shared_mask


@lru_cache(maxsize=650)
def mask_for(mask):
    return shared_mask(None if mask is None else common.DATA_ROOT / mask).astype(bool)


@lru_cache(maxsize=640)
def regions_for(mask):
    count, labels = cv2.connectedComponents(mask_for(mask).astype(np.uint8), connectivity=8)
    return tuple(np.flatnonzero(labels.ravel() == component) for component in range(1, count))


def annotations(rows):
    return tuple(mask_for(row.mask if row.label == "anomaly" else None) for row in rows.itertuples())


def ranking_metrics(positives, negative_sorted):
    """Exact AUROC and AP, including half credit for tied scores in AUROC."""
    count_p, count_n = positives.size, negative_sorted.size
    scores, counts = np.unique(positives, return_counts=True)
    left = np.searchsorted(negative_sorted, scores, "left")
    right = np.searchsorted(negative_sorted, scores, "right")
    auroc = np.dot(counts, .5 * (left + right)) / (count_p * count_n)
    tp = count_p - np.cumsum(counts) + counts
    precision = tp / (tp + count_n - left)
    ap = np.dot(counts, precision) / count_p
    return float(auroc), float(ap)


def region_auc(rows, maps, negatives):
    thresholds = np.r_[np.inf, np.linspace(float(maps.max()), float(maps.min()), 200)]
    fpr = 1 - np.searchsorted(negatives, thresholds, side="left") / len(negatives)
    overlaps = []
    for row, image in zip(rows.itertuples(), maps):
        if row.label == "anomaly":
            flat = image.ravel()
            for indices in regions_for(row.mask):
                region = np.sort(flat[indices])
                overlaps.append(1 - np.searchsorted(region, thresholds, side="left") / len(region))
    pro = np.mean(overlaps, axis=0)
    unique_fpr, starts = np.unique(fpr, return_index=True)
    best_pro = np.maximum.reduceat(pro, starts)
    inside = unique_fpr < .30
    x = np.r_[unique_fpr[inside], .30]
    y = np.r_[best_pro[inside], np.interp(.30, unique_fpr, best_pro)]
    return float(auc(x, y) / .30)


def scores(maps, fraction):
    return np.array([common.image_score(image, fraction) for image in maps])


def evaluate(rows, maps, fraction, *, full=False):
    y = rows.label.eq("anomaly").to_numpy()
    image_scores = scores(maps, fraction)
    truth = annotations(rows)
    positives = np.concatenate([image[mask] for image, mask in zip(maps, truth) if mask.any()])
    negatives = np.concatenate([image[~mask] for image, mask in zip(maps, truth)])
    negatives.sort()
    pixel_auc, pixel_ap = ranking_metrics(positives, negatives)
    normal_scores = image_scores[~y]
    result = dict(image_auroc=float(roc_auc_score(y, image_scores)),
                  image_ap=float(average_precision_score(y, image_scores)), pixel_auroc=pixel_auc,
                  pixel_ap=pixel_ap, normal_q95=float(np.quantile(normal_scores, .95, method="higher")))
    if full:
        small = []
        for image, mask in zip(maps, truth):
            if 0 < mask.mean() <= .01:
                small.append(ranking_metrics(image[mask], np.sort(image[~mask]))[1])
        result.update(aupro=region_auc(rows, maps, negatives),
                      small_defect_ap=float(np.mean(small)) if small else None, small_defect_images=len(small))
    return result, image_scores


def apply_calibration(rows, values, calibration_patch, fraction):
    normal_maps = score_maps(calibration_patch)
    threshold = float(np.quantile(scores(normal_maps, fraction), .95, method="higher"))
    pixel_threshold = float(np.quantile(normal_maps.ravel(), .99, method="higher"))
    y = rows.label.eq("anomaly").to_numpy()
    predicted = values > threshold
    return dict(image_threshold=threshold, pixel_threshold=pixel_threshold,
                test_fpr=float(predicted[~y].mean()), test_fnr=float((~predicted[y]).mean()))
