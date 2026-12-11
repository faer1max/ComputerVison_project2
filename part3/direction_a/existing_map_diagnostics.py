"""Read-only diagnostics over already-saved course448 anomaly maps.

Motivation: Part 3 Direction A asks whether finer multi-layer / multi-scale
evidence improves tiny-defect localisation. Before spending GPU time, measure
what the *saved* maps already do and do not contain:

  1. response extent relative to the annotated defect (half-maximum area vs GT)
  2. response purity (how much of the half-maximum area lies inside the mask)
  3. defect-size stratified recall at each signal's own normal-validation
     calibration threshold, so map evidence and native image evidence are
     compared on equal footing
  4. how much information the native image score adds to / duplicates the map
     score (rank correlation, decision disagreement, fixed 1:1 rank fusion)

Only outputs/course448 is read; no map, threshold, label or CSV is modified.
The fusion number is a diagnostic with a priori equal weights, not a tuned or
claimed method.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "course448" / "part2" / "full"
DATA = ROOT / "data" / "VisA"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SIZE = (448, 448)


def load_mask(relative: str) -> np.ndarray:
    with Image.open(DATA / relative) as mask:
        mask = mask.convert("L").resize(SIZE, Image.Resampling.NEAREST)
        return (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    inverse = np.empty(values.size, dtype=int)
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
    ranks = rankdata(np.asarray(scores, dtype=float))
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(np.asarray(a, float)), rankdata(np.asarray(b, float))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denominator = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum() / denominator) if denominator else float("nan")


def read_split(directory: Path) -> list[dict]:
    with open(directory / "predictions.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def calibrate(rows: list[dict], column: str, target_fpr: float = 0.05) -> float:
    values = np.array([float(row[column]) for row in rows if row["label"] == "normal"])
    if values.size == 0:
        raise ValueError("normal validation rows required")
    return float(np.quantile(values, 1 - target_fpr, method="higher"))


def analyse(method: str, category: str) -> dict:
    group = OUT / "dino" / "seed_42" / "shot_1" / category if method == "dino" else OUT / "clip" / category
    directory = group / "test"
    metrics = json.loads((group / "metrics.json").read_text(encoding="utf-8"))
    rows = read_split(directory)
    validation = read_split(group / "validation")
    thresholds = {"map_score": calibrate(validation, "score"), "native_score": calibrate(validation, "native_score")}
    records = []
    for index, row in enumerate(rows):
        amap = np.load(directory / "maps" / f"{index:04d}.npy").astype(np.float32)
        if amap.shape != (448, 448):
            raise ValueError(f"unexpected map shape {amap.shape}")
        peak = float(amap.max())
        label = 1 if row["label"] == "anomaly" else 0
        gt = load_mask(row["mask"]) if (label and row.get("mask")) else np.zeros((448, 448), dtype=np.uint8)
        gt_area = int(gt.sum())
        half = amap >= 0.5 * peak if peak > 0 else np.zeros_like(gt, dtype=bool)
        half_area = int(half.sum())
        overlap = int((half & (gt == 1)).sum()) if gt_area else 0
        grad = float(np.abs(np.diff(amap, axis=0)).mean() + np.abs(np.diff(amap, axis=1)).mean())
        pixel_mask = amap >= metrics["pixel_threshold"]
        records.append({
            "category": category,
            "label": label,
            "gt_area": gt_area,
            "gt_frac": gt_area / amap.size,
            "peak": peak,
            "half_area_frac": half_area / amap.size,
            "overshoot": (half_area / gt_area) if gt_area else float("nan"),
            "half_purity": (overlap / half_area) if (gt_area and half_area) else float("nan"),
            "half_recall": (overlap / gt_area) if gt_area else float("nan"),
            "grad_rel": grad / peak if peak > 0 else float("nan"),
            "map_score": float(row["score"]),
            "native_score": float(row["native_score"]),
            "pixel_recall": (float((pixel_mask & (gt == 1)).sum()) / gt_area) if gt_area else float("nan"),
            "pixel_fp_rate": float(pixel_mask.mean()) if not label else float("nan"),
        })
    labels = np.array([r["label"] for r in records])
    map_scores = np.array([r["map_score"] for r in records])
    native_scores = np.array([r["native_score"] for r in records])
    rank_average = (rankdata(map_scores) + rankdata(native_scores)) / 2.0
    anomalies, normals = labels == 1, labels == 0
    hits = {name: values > thresholds[name] for name, values in (("map_score", map_scores), ("native_score", native_scores))}
    anomaly_records = [r for r in records if r["label"] == 1]
    normal_records = [r for r in records if r["label"] == 0]
    summary = {
        "method": method,
        "category": category,
        "images": int(labels.size),
        "anomalies": int(anomalies.sum()),
        "threshold_map_score": thresholds["map_score"],
        "threshold_native_score": thresholds["native_score"],
        "auroc_map_score": auroc(labels, map_scores),
        "auroc_native_score": auroc(labels, native_scores),
        "auroc_rank_average": auroc(labels, rank_average),
        "spearman_all": spearman(native_scores, map_scores),
        "spearman_anomalies": spearman(native_scores[anomalies], map_scores[anomalies]),
        "spearman_normals": spearman(native_scores[normals], map_scores[normals]),
        "recall_map": float(hits["map_score"][anomalies].mean()),
        "recall_native": float(hits["native_score"][anomalies].mean()),
        "fpr_map": float(hits["map_score"][normals].mean()),
        "fpr_native": float(hits["native_score"][normals].mean()),
        "decision_disagreement": float((hits["map_score"] != hits["native_score"]).mean()),
        "anomaly_map_miss_native_hit": int((~hits["map_score"] & hits["native_score"] & anomalies).sum()),
        "anomaly_map_hit_native_miss": int((hits["map_score"] & ~hits["native_score"] & anomalies).sum()),
        "median_overshoot": float(np.nanmedian([r["overshoot"] for r in anomaly_records])),
        "median_half_purity": float(np.nanmedian([r["half_purity"] for r in anomaly_records])),
        "median_half_recall": float(np.nanmedian([r["half_recall"] for r in anomaly_records])),
        "median_half_area_frac": float(np.nanmedian([r["half_area_frac"] for r in records])),
        "median_grad_rel": float(np.nanmedian([r["grad_rel"] for r in records])),
        "median_pixel_recall": float(np.nanmedian([r["pixel_recall"] for r in anomaly_records])),
        "median_pixel_fp_normal": float(np.nanmedian([r["pixel_fp_rate"] for r in normal_records])),
        "median_gt_frac": float(np.nanmedian([r["gt_frac"] for r in anomaly_records])),
    }
    return {"summary": summary, "records": records}


def bin_name(value: float) -> str:
    edges = [0.0, 0.002, 0.005, 0.01, 0.02, 1.0]
    for low, high in zip(edges[:-1], edges[1:]):
        if low <= value < high:
            return f"{low:.3f}-{high:.3f}"
    return f">={edges[-1]:.3f}"


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("existing_map_diagnostics.json")
    results = {}
    for method in ["clip", "dino"]:
        for category in CATEGORIES:
            key = f"{method}/{category}"
            results[key] = analyse(method, category)
            print("done", key, flush=True)
    target.write_text(json.dumps(results, indent=1), encoding="utf-8")

    short = [("imAUROC", "auroc_map_score"), ("naAUROC", "auroc_native_score"), ("fuseAUROC", "auroc_rank_average"),
             ("rho", "spearman_all"), ("recMap", "recall_map"), ("recNat", "recall_native"),
             ("fprMap", "fpr_map"), ("fprNat", "fpr_native"), ("over", "median_overshoot"),
             ("pur", "median_half_purity"), ("pxRec", "median_pixel_recall"), ("pxFP", "median_pixel_fp_normal"),
             ("gtFrac", "median_gt_frac")]
    print("\n== per category ==")
    print("%-20s" % "method/category" + "".join("%10s" % s for s, _ in short))
    for key, payload in results.items():
        print("%-20s" % key + "".join("%10.4f" % payload["summary"][c] for _, c in short))

    print("\n== macro over six categories ==")
    for method in ["clip", "dino"]:
        keys = [f"{method}/{c}" for c in CATEGORIES]
        for _, column in short + [("disagree", "decision_disagreement"), ("rhoAnom", "spearman_anomalies"),
                                  ("rhoNorm", "spearman_normals")]:
            values = [results[k]["summary"][column] for k in keys]
            print("%-6s %-24s %8.4f" % (method, column, float(np.nanmean(values))))

    print("\n== recall at each signal's own calibration threshold, by defect area ==")
    for method in ["clip", "dino"]:
        table = {}
        for key in [f"{method}/{c}" for c in CATEGORIES]:
            threshold_map = results[key]["summary"]["threshold_map_score"]
            threshold_native = results[key]["summary"]["threshold_native_score"]
            for record in results[key]["records"]:
                if record["label"] != 1 or not record["gt_area"]:
                    continue
                entry = table.setdefault(bin_name(record["gt_frac"]), {"n": 0, "map": 0, "native": 0})
                entry["n"] += 1
                entry["map"] += int(record["map_score"] > threshold_map)
                entry["native"] += int(record["native_score"] > threshold_native)
        print(method)
        for name in sorted(table, key=lambda s: float(s.split("-")[0].strip(">="))):
            entry = table[name]
            print("   area %-12s n=%4d  map_recall=%.3f  native_recall=%.3f" % (
                name, entry["n"], entry["map"] / entry["n"], entry["native"] / entry["n"]))


if __name__ == "__main__":
    main()
