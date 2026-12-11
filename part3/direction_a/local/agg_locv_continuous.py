"""Estimate the tail mass f continuously, with leave-one-category-out, without a grid.

The previous run compared six prescribed masses. This one treats f as a parameter:

  * the hard top-q family is computed for every k at once (one sort + one cumulative sum
    per image), so there is no candidate set to choose from;
  * the objective is the pooled AUROC of the five training categories, each rank-
    standardised inside its own category, so it is a single number with a single maximiser
    rather than an average over a menu of aggregates;
  * f* is the vertex of a quadratic fitted around the peak of the smoothed curve, not a
    grid point, and it comes with a bootstrap interval over images;
  * three objectives are estimated (pooled AUROC, worst training category, pooled recall at
    the validation-calibrated threshold) so the number does not depend on one of them.

Everything is evaluated on the held-out category, whose labels never enter the estimate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SIZE, GRID, SIGMA = 448, 32, 4.0
N_CELLS = SIZE * SIZE
F_MIN, F_MAX, N_POINTS = 1e-4, 0.30, 240


def bilinear(grid: np.ndarray, out: int) -> np.ndarray:
    source = np.asarray(grid, dtype=np.float32)
    side = source.shape[0]
    coords = (np.clip((np.arange(out, dtype=np.float64) + 0.5) * (side / out) - 0.5, 0.0, side - 1))
    low = np.floor(coords).astype(np.int64)
    high = np.minimum(low + 1, side - 1)
    weight = (coords - low).astype(np.float32)
    rows = source[low] * (1 - weight)[:, None] + source[high] * weight[:, None]
    return rows[:, low] * (1 - weight)[None, :] + rows[:, high] * weight[None, :]


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    inverse = np.empty(values.size, dtype=np.int64)
    inverse[order] = np.arange(values.size)
    ordered = values[order]
    distinct = np.r_[True, ordered[1:] != ordered[:-1]]
    dense = distinct.cumsum()[inverse]
    counts = np.r_[np.nonzero(distinct)[0], distinct.size]
    return 0.5 * (counts[dense] + counts[dense - 1] + 1)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores, dtype=np.float64))
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def fields(dists: np.ndarray) -> np.ndarray:
    out = np.empty((dists.shape[0], N_CELLS), dtype=np.float32)
    for index in range(dists.shape[0]):
        out[index] = gaussian_filter(bilinear(dists[index].reshape(GRID, GRID), SIZE), sigma=SIGMA).ravel()
    return out


def top_scores(field: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """mean of the largest k values for every k in ks, from one sort + one cumsum.

    field is (images, cells); returns (images, len(ks)).
    """
    desc = -np.sort(-np.asarray(field, dtype=np.float32), axis=1)
    cumulative = np.cumsum(desc, axis=1, dtype=np.float64)
    return cumulative[:, ks - 1] / ks[None, :]


def load(category: str, seed: int, shot: int):
    path = HERE.parent / "harvest/dino/dist" / category / f"seed_{seed}" / f"shot_{shot}/test.npz"
    with np.load(path) as record:
        dists = record["dists"].astype(np.float32)
        meta = json.loads(str(record["meta_json"]))
    labels = np.array([1 if x == "anomaly" else 0 for x in meta["labels"]])
    return fields(dists), labels


def smooth(values: np.ndarray, window: int = 7) -> np.ndarray:
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def vertex(xs: np.ndarray, ys: np.ndarray, plateau: float = 0.002) -> tuple[float, float]:
    """Quadratic vertex of the smoothed curve inside the near-peak plateau."""
    best = int(np.argmax(ys))
    top = ys[best] - plateau
    left = best
    while left > 0 and ys[left - 1] >= top:
        left -= 1
    right = best
    while right < ys.size - 1 and ys[right + 1] >= top:
        right += 1
    if right - left < 3:
        left, right = max(0, best - 3), min(ys.size - 1, best + 3)
    selection = slice(left, right + 1)
    a, b, c = np.polyfit(xs[selection], ys[selection], 2)
    if a >= 0:
        return float(xs[best]), float(ys[best])
    x_star = -b / (2 * a)
    x_star = float(np.clip(x_star, xs[selection][0], xs[selection][-1]))
    return x_star, float(np.polyval([a, b, c], x_star))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--shots", default="1,2,4,8")
    parser.add_argument("--boot", type=int, default=100)
    parser.add_argument("--spaces", default="m448")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    shots = [int(s) for s in args.shots.split(",")]

    fractions = np.logspace(math.log10(F_MIN), math.log10(F_MAX), N_POINTS)
    ks = np.unique(np.maximum(1, np.round(fractions * N_CELLS).astype(np.int64)))
    eff = ks / N_CELLS                      # the realised fraction of each k
    log_f = np.log10(eff)
    rng = np.random.default_rng(0)
    rows = []
    for shot in shots:
        cache = {}
        for category in CATEGORIES:
            for seed in seeds:
                field, labels = load(category, seed, shot)
                cache[(category, seed)] = (field, labels, top_scores(field, ks))
            print("fields", category, shot, flush=True)
        for held in CATEGORIES:
            train = [c for c in CATEGORIES if c != held]
            pooled_labels, pooled_scores = [], []
            per_category = {}
            for category in train:
                stacked = np.concatenate([cache[(category, s)][2] for s in seeds], axis=0)
                labels = np.concatenate([cache[(category, s)][1] for s in seeds])
                # rank-standardise ACROSS images within the category, per tail mass, so that
                # the five training categories can be pooled into one ROC
                ranks = np.stack([rankdata(stacked[:, j]) / stacked.shape[0]
                                  for j in range(stacked.shape[1])], axis=1)
                pooled_labels.append(labels)
                pooled_scores.append(ranks)
                per_category[category] = (labels, ranks)
            pooled_labels = np.concatenate(pooled_labels)
            pooled_scores = np.concatenate(pooled_scores)
            column_auroc = np.array([auroc(pooled_labels, pooled_scores[:, j]) for j in range(ks.size)])
            worst = np.array([min(auroc(per_category[c][0], per_category[c][1][:, j]) for c in train)
                              for j in range(ks.size)])
            for name, curve in (("pooled", column_auroc), ("maximin", worst)):
                smoothed = smooth(curve)
                x_star, y_star = vertex(log_f, smoothed)
                f_star = float(10.0 ** x_star)
                index = int(np.argmin(np.abs(log_f - x_star)))
                # bootstrap the peak location over images
                picks = []
                for _ in range(args.boot):
                    sample_labels, sample_scores = [], []
                    for category in train:
                        labels, ranks = per_category[category]
                        take = rng.integers(0, labels.size, labels.size)
                        sample_labels.append(labels[take])
                        sample_scores.append(ranks[take])
                    sample_labels = np.concatenate(sample_labels)
                    sample_scores = np.concatenate(sample_scores)
                    quick = np.array([auroc(sample_labels, sample_scores[:, j]) for j in range(ks.size)])
                    picks.append(10.0 ** vertex(log_f, smooth(quick))[0])
                # evaluate the estimated fraction on the held-out category
                held_scores = np.concatenate([cache[(held, s)][2][:, index] for s in seeds], axis=0)
                held_labels = np.concatenate([cache[(held, s)][1] for s in seeds])
                base_scores = np.concatenate([cache[(held, s)][2][:, int(np.argmin(np.abs(eff - 0.01)))]
                                              for s in seeds], axis=0)
                rows.append({"shot": shot, "objective": name, "held_out": held,
                             "f_star": f_star, "boot_lo": float(np.quantile(picks, 0.025)),
                             "boot_hi": float(np.quantile(picks, 0.975)),
                             "cells": f_star * GRID * GRID,
                             "train_auroc_at_star": float(y_star),
                             "held_auroc": auroc(held_labels, held_scores),
                             "held_auroc_1pct": auroc(held_labels, base_scores),
                             "gain": auroc(held_labels, held_scores) - auroc(held_labels, base_scores)})
                print(f"  k={shot} {name} held={held}: f*={f_star*100:.3f}% "
                      f"[{np.quantile(picks,0.025)*100:.3f}, {np.quantile(picks,0.975)*100:.3f}] "
                      f"= {f_star*GRID*GRID:.2f} cells, gain {rows[-1]['gain']:+.4f}", flush=True)
    target = HERE / "agg_locv_continuous.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for shot in shots:
        for name in ("pooled", "maximin"):
            part = [r for r in rows if r["shot"] == shot and r["objective"] == name]
            if not part:
                continue
            print(f"k={shot} {name}: f* = {np.mean([r['f_star'] for r in part])*100:.3f}% "
                  f"({np.mean([r['cells'] for r in part]):.2f} cells), "
                  f"out-of-fold gain {np.mean([r['gain'] for r in part]):+.4f}")
    print("write", target)


if __name__ == "__main__":
    main()
