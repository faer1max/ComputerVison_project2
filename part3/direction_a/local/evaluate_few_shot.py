"""Evaluate the reference-dependent families on the CPU: DINO distances and CLIP memory.

Two kinds of evidence share one schema: dino/dist/<cat>/seed_<s>/shot_<k>/<split>.npz
and clipfs/dist/<cat>/seed_<s>/shot_<k>/<split>.npz.

  dino    squared L2 to the nearest normal reference patch, divided by 2, 0 where the
          PCA mask removed the query patch (part2/benchmark.py:89 semantics);
  clipfs  1 - cosine to the nearest reference patch in CLIP layer-24 space.

The map is rebuilt exactly like the published path: bilinear to 448, then gaussian
sigma=4. Image score is the common heatmap score (mean of the highest 1% of map
pixels) and the threshold is the 95% quantile of the normal validation split of the
same group. Pixel metrics are optional because they dominate the runtime.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/VisA"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
KINDS = {"dino": "dino/dist", "dino6": "dino/dist_layer/6", "dino9": "dino/dist_layer/9",
         "clipfs": "clipfs/dist"}


def bilinear(grid: np.ndarray, out: int = 448) -> np.ndarray:
    source = np.asarray(grid, dtype=np.float32)
    side = source.shape[0]
    coords = (np.arange(out, dtype=np.float64) + 0.5) * (side / out) - 0.5
    coords = np.clip(coords, 0.0, side - 1)
    low = np.floor(coords).astype(np.int64)
    high = np.minimum(low + 1, side - 1)
    weight = (coords - low).astype(np.float32)
    rows = source[low] * (1 - weight)[:, None] + source[high] * weight[:, None]
    return rows[:, low] * (1 - weight)[None, :] + rows[:, high] * weight[None, :]


def to_map(dists: np.ndarray, grid: int = 32, sigma: float = 4.0) -> np.ndarray:
    return gaussian_filter(bilinear(dists.reshape(grid, grid), 448), sigma=sigma)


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


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    ordered = labels[order]
    hits = np.cumsum(ordered)
    precision = hits / (np.arange(ordered.size) + 1)
    return float((precision * ordered).sum() / max(1, ordered.sum()))


def image_score(anomaly_map: np.ndarray, top_fraction: float = 0.01) -> float:
    values = anomaly_map.ravel()
    count = max(1, int(np.ceil(values.size * top_fraction)))
    return float(np.partition(values, values.size - count)[-count:].mean())


def mask_for(relative: str) -> np.ndarray:
    path = DATA / relative.replace("/Images/", "/Masks/").replace("/Normal/", "/Anomaly/")
    path = path.with_suffix(".png")
    if not path.exists():
        return np.zeros((448, 448), dtype=bool)
    with Image.open(path) as source:
        return np.asarray(source.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0


def load_group(path: Path):
    with np.load(path) as record:
        dists = record["dists"].astype(np.float32)
        meta = json.loads(str(record["meta_json"]))
    return dists, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=Path(__file__).resolve().parents[1] / "harvest")
    parser.add_argument("--kind", default="dino")
    parser.add_argument("--layer", type=int, default=None,
                        help="dino layer; derived from --kind when omitted (ignored for clipfs)")
    parser.add_argument("--pixel", action="store_true")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--category", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    kinds = args.kind.split(",")
    # KINDS fixes the layer per kind; --layer is optional but must agree when given.
    layer_of = {"dino": 12, "dino6": 6, "dino9": 9}
    for kind in kinds:
        expected_layer = layer_of.get(kind)
        if expected_layer is not None:
            if args.layer is None:
                args.layer = expected_layer
            elif args.layer != expected_layer:
                raise SystemExit(f"--layer {args.layer} conflicts with --kind {kind} (layer {expected_layer}); "
                                 f"use --kind {('dino' if args.layer == 12 else 'dino' + str(args.layer))}")
    categories = [args.category] if args.category else CATEGORIES
    seeds = {int(s) for s in args.seeds.split(",")}
    rows = []
    for kind in kinds:
        root = args.harvest / KINDS[kind]
        for category in categories:
            groups = defaultdict(dict)
            for path in sorted(root.rglob(f"{category}/seed_*/shot_*/*.npz")):
                seed = int(path.parent.parent.name.split("_")[1])
                shot = int(path.parent.name.split("_")[1])
                if seed not in seeds:
                    continue
                groups[(seed, shot)][path.stem] = path
            if not groups:
                print("missing", kind, category, flush=True)
                continue
            for (seed, shot), files in sorted(groups.items()):
                if "validation" not in files or "test" not in files:
                    continue
                dists_val, meta_val = load_group(files["validation"])
                dists_test, meta_test = load_group(files["test"])
                expected_layer = {"dino": 12, "dino6": 6, "dino9": 9}.get(kind, int(meta_val.get("layer", 0)))
                if int(meta_val.get("layer", expected_layer)) != expected_layer:
                    continue
                maps_val = [to_map(d) for d in dists_val]
                maps_test = [to_map(d) for d in dists_test]
                score_val = np.array([image_score(m) for m in maps_val])
                score_test = np.array([image_score(m) for m in maps_test])
                label_val = np.array([1 if x == "anomaly" else 0 for x in meta_val["labels"]])
                label_test = np.array([1 if x == "anomaly" else 0 for x in meta_test["labels"]])
                threshold = float(np.quantile(score_val, 0.95, method="higher"))
                row = {"kind": kind, "category": category, "seed": seed, "shot": shot,
                       "layer": int(meta_val.get("layer", 0)),
                       "image_auroc": auroc(label_test, score_test),
                       "image_ap": average_precision(label_test, score_test),
                       "image_threshold": threshold,
                       "validation_fpr": float((score_val > threshold).mean()),
                       "test_fpr": float((score_test[label_test == 0] > threshold).mean()),
                       "images": int(label_test.size)}
                if args.pixel:
                    pixel_threshold = float(np.quantile(np.concatenate([m.ravel() for m in maps_val]), 0.99, method="higher"))
                    pixel_scores, pixel_truth = [], []
                    for anomaly_map, label, relative in zip(maps_test, label_test, meta_test["rel_paths"]):
                        mask = mask_for(relative) if label == 1 else np.zeros((448, 448), dtype=bool)
                        pixel_scores.append(anomaly_map.ravel())
                        pixel_truth.append(mask.ravel().astype(np.uint8))
                    pixel_scores = np.concatenate(pixel_scores)
                    pixel_truth = np.concatenate(pixel_truth)
                    row["pixel_auroc"] = auroc(pixel_truth, pixel_scores)
                    row["pixel_ap"] = average_precision(pixel_truth, pixel_scores)
                    row["pixel_threshold"] = pixel_threshold
                    row["pixel_recall"] = float((pixel_scores[pixel_truth == 1] > pixel_threshold).mean())
                rows.append(row)
                print(json.dumps(row), flush=True)
    if not rows:
        print("no rows")
        return
    target = args.out or (Path(__file__).resolve().parent / f"few_shot_{args.kind}.csv")
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("write", target, len(rows))
    macro = defaultdict(list)
    for row in rows:
        macro[(row["kind"], row["shot"])].append(row["image_auroc"])
    for key, values in sorted(macro.items()):
        print(key, round(float(np.mean(values)), 4))


if __name__ == "__main__":
    main()
