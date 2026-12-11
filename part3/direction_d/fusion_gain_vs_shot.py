"""Does a fixed 1:1 fusion of zero-shot CLIP and k-shot DINO still pay off as k grows?

Read-only: uses only the score columns already present in the saved
predictions.csv files (no map is loaded). Two scale-free normalisations are
reported so the conclusion does not depend on one of them:

  zscore  standardise each column with mean/SD estimated on the NORMAL VALIDATION
          split of that category, average with fixed equal weights, then take the
          operating threshold at the 95th percentile of the validation fused score.
          The threshold is transferable, so FPR/recall are meaningful.
  rank    rank-normalise each column within its own split, average with fixed
          equal weights. AUROC is unaffected by any per-split monotone map, so the
          AUROC comparison is valid; the rank scale is not transferable between
          splits, so no operating point is reported for this variant.

Nothing is tuned. Weights are fixed at 1:1 a priori.

Output: fusion_gain_vs_shot.json plus a printed table.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FULL = Path(os.environ.get("CVPROJECT_PART2_OUTPUT", ROOT / "outputs" / "course448" / "part2")) / "full"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SHOTS = ["1", "2", "4", "8"]
SEEDS = ["42", "43", "44"]


def rank01(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(values.size, dtype=float)
    return ranks / max(values.size - 1, 1)


def read_rows(directory: Path) -> list[dict]:
    with open(directory / "predictions.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ordered = scores[order]
    ranks = np.empty(scores.size, dtype=float)
    start = 0
    for index in range(1, scores.size + 1):
        if index == scores.size or ordered[index] != ordered[start]:
            ranks[order[start:index]] = (start + index + 1) / 2.0
            start = index
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def labels_of(rows: list[dict]) -> np.ndarray:
    return np.array([1 if r["label"] == "anomaly" else 0 for r in rows])


def fused(dino_directory: Path, clip_directory: Path, columns: list[str], mode: str) -> dict:
    """Fuse two row-aligned prediction sets for one category."""
    dino_val, clip_val = read_rows(dino_directory / "validation"), read_rows(clip_directory / "validation")
    dino_test, clip_test = read_rows(dino_directory / "test"), read_rows(clip_directory / "test")
    for left, right in ((dino_val, clip_val), (dino_test, clip_test)):
        if [r["image"] for r in left] != [r["image"] for r in right]:
            raise ValueError("prediction sets are not row-aligned")

    weights = np.full(len(columns), 1.0 / len(columns))

    def columns_of(dino_rows: list[dict], clip_rows: list[dict]) -> list[np.ndarray]:
        parts = []
        for column in columns:
            key = column.split(":", 1)[1]
            base = dino_rows if column.startswith("dino:") else clip_rows
            parts.append(np.array([float(r[key]) for r in base]))
        return parts

    validation_parts = columns_of(dino_val, clip_val)
    test_parts = columns_of(dino_test, clip_test)
    if mode == "zscore":
        stats = [(float(p.mean()), float(p.std(ddof=1))) for p in validation_parts]
        validation_parts = [(p - mu) / sd for p, (mu, sd) in zip(validation_parts, stats)]
        test_parts = [(p - mu) / sd for p, (mu, sd) in zip(test_parts, stats)]
    elif mode == "rank":
        validation_parts = [rank01(p) for p in validation_parts]
        test_parts = [rank01(p) for p in test_parts]
    else:
        raise ValueError(f"unknown mode {mode!r}")

    validation_scores = weights @ np.stack(validation_parts, axis=0)
    test_scores = weights @ np.stack(test_parts, axis=0)
    labels = labels_of(dino_test)
    result = {"auroc": auroc(labels, test_scores)}
    if mode == "zscore":
        threshold = float(np.quantile(validation_scores, 0.95, method="higher"))
        result["test_fpr"] = float((test_scores[labels == 0] > threshold).mean())
        result["recall"] = float((test_scores[labels == 1] > threshold).mean())
        result["threshold"] = threshold
    return result


def aggregate(entries: list[dict], keys: list[str]) -> dict:
    summary = {}
    for key in keys:
        values = [entry[key] for entry in entries if key in entry]
        if not values:
            continue
        summary[key] = {"mean": st.mean(values), "sd": st.stdev(values) if len(values) > 1 else 0.0}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("fusion_gain_vs_shot.json"))
    args = parser.parse_args()
    if not FULL.is_dir():
        raise SystemExit(f"Part 2 predictions not found at {FULL}. Run both Part 2 full benchmarks first, "
                         f"or set CVPROJECT_PART2_OUTPUT to the directory that contains full/.")
    inputs = {"part2_full": str(FULL)}
    stamp = FULL / "source.json"
    if stamp.is_file():
        inputs["part2_source_sha256"] = hashlib.sha256(stamp.read_bytes()).hexdigest()
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    clip_alone = {}
    for category in CATEGORIES:
        directory = FULL / "clip" / category
        for column in ("score", "native_score"):
            clip_alone.setdefault(column, []).append(fused(directory, directory, [f"clip:{column}"], "zscore")["auroc"])
    clip_macro = {column: float(np.mean(values)) for column, values in clip_alone.items()}

    table = {"zscore": {}, "rank": {}}
    for mode in ("zscore", "rank"):
        for shot in SHOTS:
            per_seed = []
            for seed in SEEDS:
                entries = []
                for category in CATEGORIES:
                    dino_directory = FULL / "dino" / f"seed_{seed}" / f"shot_{shot}" / category
                    clip_directory = FULL / "clip" / category
                    entry = {"dino": fused(dino_directory, clip_directory, ["dino:score"], mode)}
                    entry["fused_map"] = fused(dino_directory, clip_directory, ["dino:score", "clip:score"], mode)
                    entry["fused_native"] = fused(dino_directory, clip_directory, ["dino:score", "clip:native_score"], mode)
                    entries.append(entry)
                per_seed.append({key: {name: float(np.mean([e[key][name] for e in entries])) for name in entries[0][key]}
                                 for key in entries[0]})
            table[mode][shot] = {
                key: aggregate([seed_entry[key] for seed_entry in per_seed], list(per_seed[0][key]))
                for key in per_seed[0]
            }
            print("done", mode, shot, flush=True)

    output.write_text(json.dumps({"inputs": inputs, "clip_alone_macro": clip_macro, "by_shot": table}, indent=1), encoding="utf-8")

    for mode in ("zscore", "rank"):
        print("\n== %s normalisation ==" % mode)
        header = ("k", "DINO", "fused(map)", "fused(native)", "gain(map)", "gain(native)")
        print("%-4s %10s %12s %14s %11s %12s" % header)
        for shot in SHOTS:
            block = table[mode][shot]
            print("%-4s %10.4f %12.4f %14.4f %+11.4f %+12.4f" % (
                shot, block["dino"]["auroc"]["mean"], block["fused_map"]["auroc"]["mean"],
                block["fused_native"]["auroc"]["mean"],
                block["fused_map"]["auroc"]["mean"] - block["dino"]["auroc"]["mean"],
                block["fused_native"]["auroc"]["mean"] - block["dino"]["auroc"]["mean"]))
    print("\nrecall at the fused validation threshold (zscore):")
    for shot in SHOTS:
        block = table["zscore"][shot]
        print("  k=%s  DINO %.4f -> fused %.4f   FPR %.4f -> %.4f" % (
            shot, block["dino"]["recall"]["mean"], block["fused_map"]["recall"]["mean"],
            block["dino"]["test_fpr"]["mean"], block["fused_map"]["test_fpr"]["mean"]))
    print("\nCLIP alone (zero-shot): map %.4f  native %.4f" % (clip_macro["score"], clip_macro["native_score"]))
    print("wrote", output)


if __name__ == "__main__":
    main()
