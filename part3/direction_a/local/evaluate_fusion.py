"""Fuse two evidence streams on the CPU with pre-registered rules only.

Streams:
  text     CLIP zero-shot map from the layer-24 tokens (the published path, A0)
  memory   CLIP-space nearest-reference distance (clipfs), the M2 branch
  dino     DINOv2 layer-12 nearest-reference distance, the k-shot baseline

For a pair of streams and one fixed rule the script writes per (category, seed,
shot) image metrics, and optionally pixel metrics. Standardisation always uses the
normal-validation split of the same stream and group; nothing is fitted on test.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/VisA"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_few_shot import average_precision, auroc, bilinear, image_score, mask_for  # noqa: E402


def posterior(cosines: np.ndarray) -> np.ndarray:
    logits = cosines.astype(np.float32) / 0.07
    logits = logits - logits.max(axis=-1, keepdims=True)
    exponential = np.exp(logits)
    return exponential[..., 1] / exponential.sum(axis=-1)


def text_map(payload: dict, layers=(24,)) -> np.ndarray:
    cosines = payload["cos_vv"]
    order = [int(x) for x in payload["layers"]]
    fields = [posterior(cosines[order.index(layer)]) for layer in layers]
    fused = np.sum(fields, axis=0)
    grid = int(round(np.sqrt(fused.shape[0])))
    return gaussian_filter(bilinear(fused.reshape(grid, grid), 448), sigma=4)


def dist_map(dists: np.ndarray) -> np.ndarray:
    grid = int(round(np.sqrt(dists.shape[-1])))
    return gaussian_filter(bilinear(dists.reshape(grid, grid), 448), sigma=4)


def zscores(maps: list[np.ndarray], reference: list[np.ndarray]) -> list[np.ndarray]:
    pooled = np.concatenate([m.ravel() for m in reference])
    mean, std = float(pooled.mean()), float(pooled.std())
    return [(m - mean) / max(std, 1e-8) for m in maps]


RULES = {
    "mean": lambda a, b: (a + b) / 2.0,
    "max": np.maximum,
    "min": np.minimum,
    "product": lambda a, b: a * b,
    "rank": None,
}


def rank_normalise(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(values))
    return order / max(1, values.size - 1)


def fuse_scores(a: np.ndarray, b: np.ndarray, rule: str) -> np.ndarray:
    if rule == "rank":
        return (rank_normalise(a) + rank_normalise(b)) / 2.0
    return RULES[rule](a, b)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=Path(__file__).resolve().parents[1] / "harvest")
    parser.add_argument("--pairs", default="text+memory,text+dino")
    parser.add_argument("--rules", default="mean,max,min,rank")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--pixel-seed", type=int, default=0, help="0 disables pixel metrics")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    seeds = {int(s) for s in args.seeds.split(",")}
    pairs = args.pairs.split(",")
    rules = args.rules.split(",")
    rows = []
    inventory = {}
    with (args.harvest / "manifest/images.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            inventory[(row["category"], row["split"], int(row["index"]))] = row

    for category in CATEGORIES:
        # text maps
        text = {}
        for split in ("validation", "test"):
            folder = args.harvest / "clip" / category / split
            for path in sorted(folder.glob("*.npz")):
                with np.load(path) as record:
                    payload = {key: record[key] for key in record.files}
                text[(split, int(path.stem))] = text_map(payload)
        groups = defaultdict(dict)
        for kind, root in (("memory", args.harvest / "clipfs/dist"), ("dino", args.harvest / "dino/dist")):
            for path in sorted(root.rglob(f"{category}/seed_*/shot_*/*.npz")):
                seed = int(path.parent.parent.name.split("_")[1])
                shot = int(path.parent.name.split("_")[1])
                if seed not in seeds:
                    continue
                with np.load(path) as record:
                    groups[(kind, seed, shot)][path.stem] = record["dists"].astype(np.float32)
        for pair in pairs:
            left, right = pair.split("+")
            for (kind, seed, shot), splits in sorted(groups.items()):
                if kind != right or "validation" not in splits or "test" not in splits:
                    continue
                dists_val, dists_test = splits["validation"], splits["test"]
                memory_val = [dist_map(d) for d in dists_val]
                memory_test = [dist_map(d) for d in dists_test]
                keys_val = [( "validation", int(meta_index)) for meta_index in range(len(dists_val))]
                # align by inventory order: validation records are the first N of the category
                order_val = [k for k in sorted(text) if k[0] == "validation"]
                order_test = [k for k in sorted(text) if k[0] == "test"]
                text_val = [text[k] for k in order_val]
                text_test = [text[k] for k in order_test]
                if len(text_val) != len(memory_val) or len(text_test) != len(memory_test):
                    print("skip length mismatch", category, kind, seed, shot, len(text_val), len(memory_val), flush=True)
                    continue
                labels_val = [0] * len(text_val)
                labels_test = [0] * len(text_test)
                for index, key in enumerate(order_val):
                    labels_val[index] = 1 if inventory[(category, "validation", key[1])]["label"] == "anomaly" else 0
                for index, key in enumerate(order_test):
                    labels_test[index] = 1 if inventory[(category, "test", key[1])]["label"] == "anomaly" else 0
                text_val_z = zscores(text_val, text_val)
                memory_val_z = zscores(memory_val, memory_val)
                text_test_z = zscores(text_test, text_val)
                memory_test_z = zscores(memory_test, memory_val)
                score_val_text = np.array([image_score(m) for m in text_val_z])
                score_val_memory = np.array([image_score(m) for m in memory_val_z])
                score_test_text = np.array([image_score(m) for m in text_test_z])
                score_test_memory = np.array([image_score(m) for m in memory_test_z])
                labels_val = np.array(labels_val)
                labels_test = np.array(labels_test)
                for rule in rules:
                    fused_val = fuse_scores(score_val_text, score_val_memory, rule)
                    fused_test = fuse_scores(score_test_text, score_test_memory, rule)
                    threshold = float(np.quantile(fused_val, 0.95, method="higher"))
                    rows.append({"pair": pair, "rule": rule, "category": category, "seed": seed, "shot": shot,
                                 "image_auroc": auroc(labels_test, fused_test),
                                 "image_ap": average_precision(labels_test, fused_test),
                                 "image_threshold": threshold,
                                 "validation_fpr": float((fused_val > threshold).mean()),
                                 "test_fpr": float((fused_test[labels_test == 0] > threshold).mean()),
                                 "images": int(labels_test.size)})
                print("done", category, pair, seed, shot, flush=True)
    if not rows:
        print("no rows")
        return
    target = args.out or (Path(__file__).resolve().parent / "fusion_metrics.csv")
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    macro = defaultdict(list)
    for row in rows:
        macro[(row["pair"], row["rule"], row["shot"])].append(row["image_auroc"])
    print(json.dumps({f"{k[0]}|{k[1]}|k{k[2]}": round(float(np.mean(v)), 4) for k, v in sorted(macro.items())}, indent=1))


if __name__ == "__main__":
    main()
