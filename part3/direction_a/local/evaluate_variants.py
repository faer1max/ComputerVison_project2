"""Evaluate Direction A / D variants from the harvest cube, on the CPU.

Every row is a pre-registered fusion rule; nothing is selected on test data. The
threshold always comes from the normal validation split of the same variant, with
the project's protocol (95% quantile, method='higher', strict greater-than), and
the pixel threshold from normal-validation map pixels (99% quantile).

Variants are named in VARIANT_TABLE; each one is a (scale, layers, fusion, space)
tuple. The zero-shot reconstruction is identical to the published Part 2 path, so
gate G1 doubles as the unit test for this file.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]

VARIANT_TABLE = {
    "A0": {"scale": 448, "layers": [24], "fusion": "single", "space": "posterior"},
    "A1a": {"scale": 448, "layers": [6, 12, 18, 24], "fusion": "sum", "space": "posterior"},
    "A1b_12_18_24": {"scale": 448, "layers": [12, 18, 24], "fusion": "sum", "space": "posterior"},
    "A1b_18_24": {"scale": 448, "layers": [18, 24], "fusion": "sum", "space": "posterior"},
    "A1c_mean": {"scale": 448, "layers": [6, 12, 18, 24], "fusion": "mean", "space": "posterior"},
    "A1c_max": {"scale": 448, "layers": [6, 12, 18, 24], "fusion": "max", "space": "posterior"},
    "A2_margin": {"scale": 448, "layers": [6, 12, 18, 24], "fusion": "sum", "space": "margin"},
    "A3_scales": {"scale": "multi", "layers": [6, 12, 18, 24], "fusion": "mean", "space": "posterior"},
}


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


def field_from(cosines: np.ndarray, space: str) -> np.ndarray:
    if space == "posterior":
        logits = cosines.astype(np.float32) / 0.07
        logits = logits - logits.max(axis=-1, keepdims=True)
        exponential = np.exp(logits)
        return exponential[..., 1] / exponential.sum(axis=-1)
    if space == "margin":
        return cosines[..., 1] - cosines[..., 0]
    raise ValueError(space)


def variant_map(record: dict, spec: dict) -> np.ndarray:
    scales = [448, 518, 672] if spec["scale"] == "multi" else [spec["scale"]]
    maps = []
    for scale in scales:
        prefix = "" if scale == 448 else f"s{scale}/"
        cosines = record[prefix + "cos_vv"]
        layers = [int(x) for x in record["layers"]]
        fields = [field_from(cosines[layers.index(layer)], spec["space"]) for layer in spec["layers"]]
        grid = int(round(np.sqrt(fields[0].shape[0])))
        if spec["fusion"] == "single":
            fused = fields[0]
        elif spec["fusion"] == "sum":
            fused = np.sum(fields, axis=0)
        elif spec["fusion"] == "mean":
            fused = np.mean(fields, axis=0)
        elif spec["fusion"] == "max":
            fused = np.max(fields, axis=0)
        else:
            raise ValueError(spec["fusion"])
        maps.append(bilinear(fused.reshape(grid, grid), 448))
    return gaussian_filter(np.mean(maps, axis=0), sigma=4)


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
    labels = labels[order]
    hits = np.cumsum(labels)
    precision = hits / (np.arange(labels.size) + 1)
    return float((precision * labels).sum() / max(1, labels.sum()))


def image_score(anomaly_map: np.ndarray, top_fraction: float = 0.01) -> float:
    values = anomaly_map.ravel()
    count = max(1, int(np.ceil(values.size * top_fraction)))
    return float(np.partition(values, values.size - count)[-count:].mean())


def calibrate(scores: np.ndarray, target_fpr: float = 0.05) -> float:
    return float(np.quantile(scores, 1 - target_fpr, method="higher"))


MASK_ROOT = ROOT / "data/VisA"


def load_split(harvest: Path, category: str, split: str, spec: dict, limit: int = 0):
    folder = harvest / "clip" / category / split
    files = sorted(folder.glob("*.npz"))
    if limit:
        files = files[:limit]
    maps, labels, metas = [], [], []
    for path in files:
        with np.load(path) as record:
            meta = json.loads(str(record["meta_json"]))
            payload = {key: record[key] for key in record.files}
        maps.append(variant_map(payload, spec))
        labels.append(1 if meta["label"] == "anomaly" else 0)
        metas.append(meta)
    return maps, np.array(labels), metas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=Path(__file__).resolve().parents[1] / "harvest")
    parser.add_argument("--variants", default=None,
                        help="comma-separated VARIANT_TABLE names; defaults reproduce the archived tables")
    parser.add_argument("--category", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pixel", action="store_true", help="also compute pixel AUROC/AP")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    categories = [args.category] if args.category else CATEGORIES
    # The archived tables were produced with these variant sets; keep the documented
    # single command sufficient to rebuild them instead of silently shrinking the set.
    image_variants = "A0,A1a,A1b_12_18_24,A1b_18_24,A1c_mean,A1c_max,A2_margin,A3_scales"
    pixel_variants = "A0,A1a,A1b_18_24,A1c_max"
    chosen = args.variants or (pixel_variants if args.pixel else image_variants)
    variants = [name for name in chosen.split(",")]
    rows = []
    for category in categories:
        records = {}
        for split in ("validation", "test"):
            folder = args.harvest / "clip" / category / split
            files = sorted(folder.glob("*.npz"))
            if args.limit:
                files = files[:args.limit]
            payloads, labels, metas = [], [], []
            for path in files:
                with np.load(path) as record:
                    payload = {key: record[key] for key in record.files}
                    metas.append(json.loads(str(record["meta_json"])))
                if "A3_scales" in variants:
                    for scale in (518, 672):
                        scaled = args.harvest / f"clip_scaled/s{scale}" / category / split / path.name
                        if scaled.exists():
                            with np.load(scaled) as record:
                                payload.update({key: record[key] for key in record.files})
                payloads.append(payload)
                labels.append(1 if metas[-1]["label"] == "anomaly" else 0)
            records[split] = (payloads, np.array(labels), metas)
        for name in variants:
            spec = VARIANT_TABLE[name]
            payloads_val, label_val, _ = records["validation"]
            payloads_test, label_test, test_meta = records["test"]
            if not payloads_val or not payloads_test:
                print("missing", name, category, flush=True)
                continue
            maps_val = [variant_map(payload, spec) for payload in payloads_val]
            maps_test = [variant_map(payload, spec) for payload in payloads_test]
            score_val = np.array([image_score(m) for m in maps_val])
            score_test = np.array([image_score(m) for m in maps_test])
            threshold = calibrate(score_val)
            row = {"variant": name, "category": category,
                   "image_auroc": auroc(label_test, score_test),
                   "image_ap": average_precision(label_test, score_test),
                   "image_threshold": threshold,
                   "validation_fpr": float((score_val > threshold).mean()),
                   "test_fpr": float((score_test[label_test == 0] > threshold).mean()),
                   "images": int(label_test.size)}
            if args.pixel:
                from PIL import Image

                pixel_threshold = float(np.quantile(np.concatenate([m.ravel() for m in maps_val]), 0.99, method="higher"))
                scores, truth = [], []
                for anomaly_map, label, path in zip(maps_test, label_test, test_meta):
                    if label == 1:
                        mask_path = MASK_ROOT / path["rel_path"].replace("/Images/", "/Masks/").replace("/Normal/", "/Anomaly/")
                        mask_path = mask_path.with_suffix(".png")
                        with Image.open(mask_path) as source:
                            mask = np.asarray(source.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
                    else:
                        mask = np.zeros((448, 448), dtype=bool)
                    scores.append(anomaly_map.ravel())
                    truth.append(mask.ravel().astype(np.uint8))
                scores = np.concatenate(scores)
                truth = np.concatenate(truth)
                row["pixel_auroc"] = auroc(truth, scores)
                row["pixel_ap"] = average_precision(truth, scores)
                row["pixel_threshold"] = pixel_threshold
                row["pixel_recall"] = float((scores[truth == 1] > pixel_threshold).mean())
                row["pixel_fp_normal"] = float("nan")
            rows.append(row)
            print(json.dumps(row), flush=True)

    default_name = "variant_metrics_pixel.csv" if args.pixel else "variant_metrics_image.csv"
    target = args.out or (Path(__file__).resolve().parent / default_name)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("write", target)


if __name__ == "__main__":
    main()
