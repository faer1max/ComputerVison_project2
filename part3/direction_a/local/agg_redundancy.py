"""How many distinct image-level statistics are there? Spearman between aggregations.

The aggregation grid is wide but not necessarily independent: a geometric tail weight of
length L and a hard top-q mean with the same mass are closely related by construction.
This script measures the redundancy instead of assuming it, on one k (default 1) and both
spaces, by scoring the same images twice and correlating the two score vectors per
(category, seed).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agg_simple import SPACES, Space, bilinear, build, stats_for  # noqa: E402
from agg_simple import CATEGORIES, mask_for  # noqa: E402


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / denominator) if denominator > 0 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=HERE.parent / "harvest")
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--category", default=None)
    parser.add_argument("--out", type=Path, default=HERE / "agg_redundancy.csv")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    categories = [args.category] if args.category else CATEGORIES
    pairs = defaultdict(list)
    names_ref = None
    for category in categories:
        for seed in seeds:
            base = args.harvest / "dino" / "dist" / category / f"seed_{seed}" / f"shot_{args.shot}"
            with np.load(base / "validation.npz") as v, np.load(base / "test.npz") as t:
                dists_val, mask_val = v["dists"].astype(np.float32), v["mask"].astype(bool)
                dists_test, mask_test = t["dists"].astype(np.float32), t["mask"].astype(bool)
            for space_name in SPACES:
                grids_val, valid_val = build(space_name, dists_val, mask_val)
                grids_test, valid_test = build(space_name, dists_test, mask_test)
                flat = np.concatenate([g.ravel() for g in grids_val])
                thr95 = float(np.quantile(flat, 0.95, method="higher"))
                thr99 = float(np.quantile(flat, 0.99, method="higher"))
                space = Space(space_name, grids_val[0].size)
                test_scores = [stats_for(space, g, valid_test[i].ravel(), thr95, thr99)
                               for i, g in enumerate(grids_test)]
                names = list(test_scores[0])
                names_ref = names
                matrix = np.array([[row[n] for n in names] for row in test_scores], dtype=np.float64)
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        pairs[(space_name, names[i], names[j])].append(spearman(matrix[:, i], matrix[:, j]))
            print("done", category, seed, flush=True)
    rows = []
    for (space_name, a, b), values in sorted(pairs.items()):
        rows.append({"space": space_name, "stat_a": a, "stat_b": b,
                     "spearman_mean": float(np.mean(values)), "spearman_sd": float(np.std(values)),
                     "pairs": len(values)})
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("write", args.out, len(rows))
    for space_name in SPACES:
        table = {a: {b: 0.0 for b in names_ref} for a in names_ref}
        for row in rows:
            if row["space"] != space_name:
                continue
            table[row["stat_a"]][row["stat_b"]] = row["spearman_mean"]
            table[row["stat_b"]][row["stat_a"]] = row["spearman_mean"]
        print(f"\n== {space_name}: max correlation with any other statistic ==")
        for a in names_ref:
            others = [(v, b) for b, v in table[a].items() if b != a]
            top = max(others)
            print(f"  {a:12s} rho_max {top[0]:+.3f} with {top[1]}")


if __name__ == "__main__":
    main()
