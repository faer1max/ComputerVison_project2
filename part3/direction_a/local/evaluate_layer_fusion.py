"""DINO depth fusion: does combining layers 6/9/12 beat layer 12 alone?

Each layer's distance map is standardised with the normal-validation statistics of
that same layer and group, then the standardised maps are fused with a fixed rule.
Nothing is fitted on test data. Per-layer maps are cached so the cost is one pass
per (category, seed, shot, split, layer) rather than one per (set, rule).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_few_shot import average_precision, auroc, to_map, image_score  # noqa: E402

CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
LAYER_ROOTS = {12: "dino/dist", 9: "dino/dist_layer/9", 6: "dino/dist_layer/6"}


def load(harvest: Path, layer: int, category: str, seed: int, shot: int, split: str):
    path = harvest / LAYER_ROOTS[layer] / category / f"seed_{seed}" / f"shot_{shot}" / f"{split}.npz"
    with np.load(path) as record:
        return record["dists"].astype(np.float32), json.loads(str(record["meta_json"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=Path(__file__).resolve().parents[1] / "harvest")
    parser.add_argument("--rule", default="mean,max")
    parser.add_argument("--layers", default="12;12,9;12,9,6")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    layer_sets = [[int(x) for x in item.split(",")] for item in args.layers.split(";")]
    rules = args.rule.split(",")
    needed = sorted({layer for layer_set in layer_sets for layer in layer_set})
    rows = []
    for category in CATEGORIES:
        for seed in seeds:
            for shot in (1, 2, 4, 8):
                standardised = {}
                labels = None
                ok = True
                for split in ("validation", "test"):
                    for layer in needed:
                        try:
                            dists, meta = load(args.harvest, layer, category, seed, shot, split)
                        except FileNotFoundError:
                            ok = False
                            break
                        if split == "test":
                            labels = np.array([1 if x == "anomaly" else 0 for x in meta["labels"]])
                        standardised[(split, layer)] = [to_map(d) for d in dists]
                    if not ok:
                        break
                    reference = np.concatenate([m.ravel() for m in standardised[(split, layer)]]) if False else None
                if not ok or labels is None:
                    continue
                # z-score each layer with its own validation statistics
                for layer in needed:
                    pooled = np.concatenate([m.ravel() for m in standardised[("validation", layer)]])
                    mean, std = float(pooled.mean()), max(float(pooled.std()), 1e-8)
                    for split in ("validation", "test"):
                        standardised[(split, layer)] = [(m - mean) / std for m in standardised[(split, layer)]]
                for layer_set in layer_sets:
                    for rule in rules:
                        scores = {}
                        for split in ("validation", "test"):
                            count = len(standardised[(split, layer_set[0])])
                            fused = []
                            for index in range(count):
                                stack = np.stack([standardised[(split, layer)][index] for layer in layer_set])
                                if rule == "mean":
                                    fused.append(image_score(stack.mean(axis=0)))
                                elif rule == "max":
                                    fused.append(image_score(stack.max(axis=0)))
                                elif rule == "sum":
                                    fused.append(image_score(stack.sum(axis=0)))
                                else:
                                    raise ValueError(rule)
                            scores[split] = np.array(fused)
                        threshold = float(np.quantile(scores["validation"], 0.95, method="higher"))
                        rows.append({"layers": "+".join(str(l) for l in sorted(layer_set)), "rule": rule,
                                     "category": category, "seed": seed, "shot": shot,
                                     "image_auroc": auroc(labels, scores["test"]),
                                     "image_ap": average_precision(labels, scores["test"]),
                                     "validation_fpr": float((scores["validation"] > threshold).mean()),
                                     "test_fpr": float((scores["test"][labels == 0] > threshold).mean())})
        print("done", category, flush=True)
    target = args.out or (Path(__file__).resolve().parent / "dino_layer_fusion.csv")
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    macro = defaultdict(list)
    for row in rows:
        macro[(row["layers"], row["rule"], row["shot"])].append(row["image_auroc"])
    print(json.dumps({f"{k[0]}|{k[1]}|k{k[2]}": round(float(np.mean(v)), 4) for k, v in sorted(macro.items())}, indent=1))


if __name__ == "__main__":
    main()
