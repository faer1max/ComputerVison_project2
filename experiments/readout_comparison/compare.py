#!/usr/bin/env python3
"""Compare image readouts on fixed frozen AnomalyDINO patch grids.

The experiment reads the caches written by ``course_v2/forward.py``. It does
not extract features, train parameters, or change pixel maps. The same patch
grids, references, calibration images, test images, and seeds are reused for
every readout. The optional fusion setting replaces only the image-level DINO
score with each readout before fusing against the fixed CLIP image score.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

EXPERIMENT = Path(__file__).resolve().parent
REPO = EXPERIMENT.parents[1]
sys.path[:0] = [str(EXPERIMENT), str(REPO / "course_v2"),
                str(REPO / "part1"), str(REPO / "part2")]

from evaluate import check_queries, fusion_scores, search  # noqa: E402
from forward import common  # noqa: E402
from protocol import CALIBRATION_COUNT, SEEDS, SHOTS, split_references  # noqa: E402
from readouts import (  # noqa: E402
    local_2x2_score,
    tail_mean,
    top_fraction_on_448_map,
)


READOUT_DESCRIPTIONS = {
    "top1": "mean of the largest floor(1024 * 0.01) = 10 raw patch distances (official AnomalyDINO)",
    "top1_sq": "the same top-1% mean after squaring every raw distance",
    "top03": "mean of the largest floor(1024 * 0.003) = 3 raw patch distances",
    "top03_sq": "the same top-0.3% mean after squaring every raw distance",
    "top03_sq_map": "square distances, resize to 448, Gaussian sigma 4, then mean of the largest "
                    "ceil(448 * 448 * 0.003) = 603 map pixels",
    "local2x2": "maximum mean of a contiguous 2x2 window on the raw 32x32 patch grid",
}

# ``top03_sq`` and ``local2x2`` are the primary matched pair. ``top1`` is the
# official baseline, and the remaining entries isolate the tail and transform
# choices. ``top03_sq_map`` uses the same tail and squaring as the historical
# map readout, so it is reported as a separate protocol variant.
READOUTS = {
    "top1": partial(tail_mean, fraction=0.01, power=1),
    "top1_sq": partial(tail_mean, fraction=0.01, power=2),
    "top03": partial(tail_mean, fraction=0.003, power=1),
    "top03_sq": partial(tail_mean, fraction=0.003, power=2),
    "top03_sq_map": partial(top_fraction_on_448_map, fraction=0.003, power=2),
    "local2x2": local_2x2_score,
}
PRIMARY_PAIR = ("top03_sq", "local2x2")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize(features: np.ndarray, device: torch.device) -> torch.Tensor:
    return F.normalize(torch.as_tensor(features, device=device, dtype=torch.float32), dim=-1)


def load_split(category: str, data_root: Path, smoke: bool = False):
    calibration, banks = split_references(common.load_visa_split(category, "train", data_root))
    test = common.load_visa_split(category, "test", data_root)
    if smoke:
        normals = test[test.label == "normal"].head(2)
        anomalies = test[test.label == "anomaly"].head(2)
        test = test.loc[normals.index.union(anomalies.index)]
    paths = [*calibration.image.tolist(), *test.image.tolist()]
    references = sorted({image for bank in banks.values() for image in bank.image})
    indexes = {seed: [references.index(image) for image in bank.image]
               for seed, bank in banks.items()}
    return calibration, banks, test, paths, references, indexes


def load_dino(cache: Path, paths: list[str], references: list[str]) -> dict:
    with np.load(cache / "dino.npz", allow_pickle=False) as data:
        check_queries(data, paths)
        if data["references"].tolist() != references:
            raise ValueError("DINO cache references do not match the reference protocol")
        tokens = np.asarray(data["tokens"])
        masks = np.asarray(data["masks"], dtype=bool)
        reference_tokens = np.asarray(data["reference_tokens"])
    if tokens.shape[0] != len(paths) or tokens.shape[1] != 1024:
        raise ValueError("Expected one 32x32 DINO feature grid per query at 448 pixels")
    if masks.shape != (len(paths), 1024):
        raise ValueError("Expected one 32x32 foreground mask per query")
    if reference_tokens.shape[0] != len(references):
        raise ValueError("Reference-token count does not match the reference list")
    return {"tokens": tokens, "masks": masks, "reference_tokens": reference_tokens}


def load_clip(cache: Path, paths: list[str]) -> np.ndarray:
    with np.load(cache / "clip.npz", allow_pickle=False) as data:
        check_queries(data, paths)
        scores = np.asarray(data["scores"], dtype=np.float64)
    if scores.shape != (len(paths),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite CLIP image score per query")
    return scores


@torch.inference_mode()
def reference_distances(cache: dict, device: torch.device) -> torch.Tensor:
    queries = normalize(cache["tokens"][cache["masks"]], device)
    by_reference = [search(queries, normalize(bank, device))
                    for bank in cache["reference_tokens"]]
    return torch.stack(by_reference)


def image_metrics(scores: np.ndarray, labels: np.ndarray,
                  calibration_count: int) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size != calibration_count + labels.size:
        raise ValueError("Score and label lengths differ from the calibration count")
    if not np.isfinite(scores).all():
        raise ValueError("Image scores must be finite")
    calibration, test = scores[:calibration_count], scores[calibration_count:]
    cutoff = float(np.quantile(calibration, .95, method="linear"))
    return {
        "image_auroc": float(roc_auc_score(labels, test)),
        "image_ap": float(average_precision_score(labels, test)),
        "threshold": cutoff,
        "test_fpr": float((test[~labels] > cutoff).mean()),
        "test_recall": float((test[labels] > cutoff).mean()),
    }


def score_readout(patches: np.ndarray, readout: str) -> np.ndarray:
    function = READOUTS[readout]
    return np.asarray([function(grid) for grid in patches], dtype=np.float64)


def mean_sd(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), (float(array.std(ddof=1)) if array.size > 1 else float("nan"))


def macro_rows(rows: list[dict], settings: list[str], seeds: list[int],
               shots: list[int], categories: list[str]) -> list[dict]:
    output = []
    for setting in settings:
        for shot in shots:
            for readout in READOUTS:
                seed_auc, seed_ap = [], []
                baseline_auc, baseline_ap = [], []
                for seed in seeds:
                    values = [row for row in rows if row["setting"] == setting
                              and row["shot"] == shot and row["seed"] == seed
                              and row["readout"] == readout]
                    baseline = [row for row in rows if row["setting"] == setting
                                and row["shot"] == shot and row["seed"] == seed
                                and row["readout"] == "top1"]
                    if len(values) != len(categories) or len(baseline) != len(categories):
                        raise ValueError("Incomplete category coverage for the macro table")
                    seed_auc.append(float(np.mean([row["image_auroc"] for row in values])))
                    seed_ap.append(float(np.mean([row["image_ap"] for row in values])))
                    baseline_auc.append(float(np.mean([row["image_auroc"] for row in baseline])))
                    baseline_ap.append(float(np.mean([row["image_ap"] for row in baseline])))
                auc_mean, auc_sd = mean_sd(seed_auc)
                ap_mean, ap_sd = mean_sd(seed_ap)
                delta_auc_mean, delta_auc_sd = mean_sd(
                    [a - b for a, b in zip(seed_auc, baseline_auc)])
                delta_ap_mean, delta_ap_sd = mean_sd(
                    [a - b for a, b in zip(seed_ap, baseline_ap)])
                output.append({
                    "setting": setting,
                    "shot": shot,
                    "readout": readout,
                    "n_seeds": len(seeds),
                    "n_categories": len(categories),
                    "image_auroc_mean": auc_mean,
                    "image_auroc_sd": auc_sd,
                    "image_ap_mean": ap_mean,
                    "image_ap_sd": ap_sd,
                    "delta_auroc_vs_top1_mean": delta_auc_mean,
                    "delta_auroc_vs_top1_sd": delta_auc_sd,
                    "delta_ap_vs_top1_mean": delta_ap_mean,
                    "delta_ap_vs_top1_sd": delta_ap_sd,
                })
    return output


def pairwise_rows(rows: list[dict], settings: list[str], seeds: list[int],
                  shots: list[int], categories: list[str], repeats: int,
                  bootstrap_seed: int) -> list[dict]:
    units = [(category, seed) for category in categories for seed in seeds]
    lookup = {(row["category"], row["seed"], row["shot"], row["setting"], row["readout"]): row
              for row in rows}
    rng = np.random.default_rng(bootstrap_seed)
    output = []
    for setting in settings:
        for shot in shots:
            for readout_a, readout_b in combinations(READOUTS, 2):
                for metric in ("image_auroc", "image_ap"):
                    differences = np.asarray([
                        lookup[(category, seed, shot, setting, readout_a)][metric]
                        - lookup[(category, seed, shot, setting, readout_b)][metric]
                        for category, seed in units
                    ], dtype=np.float64)
                    if repeats:
                        sampled = rng.integers(0, differences.size, (repeats, differences.size))
                        draws = differences[sampled].mean(axis=1)
                        low, high = np.quantile(draws, [.025, .975])
                    else:
                        low = high = ""
                    epsilon = 1e-12
                    output.append({
                        "setting": setting,
                        "shot": shot,
                        "metric": metric,
                        "readout_a": readout_a,
                        "readout_b": readout_b,
                        "mean_delta": float(differences.mean()),
                        "ci95_low": float(low) if repeats else "",
                        "ci95_high": float(high) if repeats else "",
                        "wins": int((differences > epsilon).sum()),
                        "ties": int((np.abs(differences) <= epsilon).sum()),
                        "losses": int((differences < -epsilon).sum()),
                        "n_units": int(differences.size),
                    })
    return output


def verify_reference(rows: list[dict], path: Path) -> dict:
    import pandas as pd

    expected = pd.read_csv(path)
    required = {"category", "seed", "shot", "method", "image_auroc", "image_q95",
                "test_fpr", "test_recall"}
    if missing := required - set(expected.columns):
        raise ValueError(f"Reference CSV is missing columns: {sorted(missing)}")
    tolerances = {"image_auroc": 5e-5, "threshold": 5e-7,
                  "test_fpr": 5e-3, "test_recall": 5e-3}
    maximum = {key: 0.0 for key in tolerances}
    mismatches, checked = [], 0
    for row in rows:
        if row["readout"] != "top1":
            continue
        match = expected[(expected["category"] == row["category"])
                         & (expected["seed"] == row["seed"])
                         & (expected["shot"] == row["shot"])
                         & (expected["method"] == row["setting"])]
        if len(match) != 1:
            mismatches.append({"category": row["category"], "seed": row["seed"],
                               "shot": row["shot"], "setting": row["setting"],
                               "metric": "row", "reason": "missing or duplicated reference row"})
            continue
        reference = match.iloc[0]
        for key, tolerance in tolerances.items():
            expected_key = "image_q95" if key == "threshold" else key
            expected_value = float(reference[expected_key])
            actual_value = float(row[key])
            error = abs(actual_value - expected_value)
            maximum[key] = max(maximum[key], error)
            if error > tolerance:
                mismatches.append({"category": row["category"], "seed": row["seed"],
                                   "shot": row["shot"], "setting": row["setting"],
                                   "metric": key, "actual": actual_value,
                                   "expected": expected_value, "abs_error": error,
                                   "tolerance": tolerance})
        checked += 1
    return {"passed": not mismatches, "path": str(path), "rows_checked": checked,
            "max_abs_error": maximum, "tolerances": tolerances,
            "mismatch_count": len(mismatches), "mismatches": mismatches[:50]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=REPO / "outputs/course_v2/full",
                        help="Directory with <category>/dino.npz (and clip.npz for fusion)")
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("CVPROJECT_DATA_ROOT", REPO / "data/VisA")),
                        help="VisA root containing split_csv/1cls.csv")
    parser.add_argument("--output", type=Path, default=REPO / "results/readout_comparison")
    parser.add_argument("--categories", nargs="+", choices=common.REQUIRED_CATEGORIES,
                        default=list(common.REQUIRED_CATEGORIES))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--shots", nargs="+", type=int, choices=SHOTS, default=list(SHOTS))
    parser.add_argument("--settings", nargs="+", choices=("dino", "fusion"),
                        default=["dino", "fusion"])
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device")
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=2618)
    parser.add_argument("--reference-csv", type=Path,
                        help="Optional results/course_v2/per_seed_category.csv for a top-1%% check")
    parser.add_argument("--fail-on-reference-mismatch", action="store_true",
                        help="Exit nonzero when the optional top-1%% check differs")
    parser.add_argument("--smoke", action="store_true",
                        help="Use the same four test queries as forward.py --smoke")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scores").mkdir(parents=True, exist_ok=True)

    rows, categories, test_image_counts, start = [], [], {}, time.time()
    for category in args.categories:
        calibration, banks, test, paths, references, indexes = load_split(
            category, args.data_root, args.smoke)
        if len(calibration) != CALIBRATION_COUNT:
            raise ValueError("Calibration count differs from the course protocol")
        dino = load_dino(args.cache / category, paths, references)
        clip = load_clip(args.cache / category, paths) if "fusion" in args.settings else None
        labels = test.label.eq("anomaly").to_numpy()
        calibration_count = len(calibration)
        by_reference = reference_distances(dino, device)
        arrays = {setting: np.empty((len(args.seeds), len(args.shots), len(READOUTS),
                                     len(test)), dtype=np.float64)
                  for setting in args.settings}
        print(f"{category}: {len(test)} test images, {len(references)} references, "
              f"device={device}", flush=True)
        for seed_index, seed in enumerate(args.seeds):
            for shot_index, shot in enumerate(args.shots):
                patch = np.zeros(dino["masks"].shape, dtype=np.float32)
                patch[dino["masks"]] = by_reference[indexes[seed][:shot]].amin(dim=0).cpu().numpy()
                grids = patch.reshape(len(paths), 32, 32)
                for readout_index, readout in enumerate(READOUTS):
                    scores = score_readout(grids, readout)
                    for setting in args.settings:
                        full = scores if setting == "dino" else fusion_scores(
                            scores, clip, calibration_count)
                        metrics = image_metrics(full, labels, calibration_count)
                        rows.append({
                            "category": category,
                            "seed": seed,
                            "shot": shot,
                            "setting": setting,
                            "readout": readout,
                            **metrics,
                        })
                        arrays[setting][seed_index, shot_index, readout_index] = full[calibration_count:]
        categories.append(category)
        test_image_counts[category] = len(test)
        np.savez_compressed(
            args.output / "scores" / f"{category}.npz",
            images=test.image.to_numpy(dtype=str),
            labels=labels.astype(np.int8),
            seeds=np.asarray(args.seeds, dtype=np.int16),
            shots=np.asarray(args.shots, dtype=np.int16),
            readouts=np.asarray(list(READOUTS), dtype=str),
            **{f"{setting}_scores": arrays[setting] for setting in args.settings},
        )
        print(f"{category}: done at {time.time() - start:.1f}s", flush=True)

    write_csv(args.output / "per_category.csv", rows)
    macro = macro_rows(rows, args.settings, args.seeds, args.shots, categories)
    write_csv(args.output / "macro.csv", macro)
    pairwise = pairwise_rows(rows, args.settings, args.seeds, args.shots, categories,
                             args.bootstrap_repeats, args.bootstrap_seed)
    write_csv(args.output / "pairwise.csv", pairwise)
    verification = verify_reference(rows, args.reference_csv) if args.reference_csv else None
    summary = {
        "protocol": {
            "cache": str(args.cache),
            "data_root": str(args.data_root),
            "categories": categories,
            "seeds": args.seeds,
            "shots": args.shots,
            "calibration_count": CALIBRATION_COUNT,
            "settings": args.settings,
            "smoke": args.smoke,
            "primary_pair": list(PRIMARY_PAIR),
            "readouts": READOUT_DESCRIPTIONS,
            "images": int(sum(test_image_counts.values())),
            "test_images_by_category": test_image_counts,
            "no_training": True,
            "pixel_maps_unchanged": True,
            "model": "frozen DINOv2 ViT-S/14 plus frozen AnomalyCLIP (fusion setting only)",
            "readout_selection": "fixed before evaluation; no test-label selection",
            "fusion": "z-normalize the DINO readout and the fixed CLIP image score on the 20 "
                      "normal calibration images, average at fixed 1:1 weight, then apply a "
                      "linear Q95 calibration threshold",
            "bootstrap": {
                "unit": "category x reference-seed",
                "repeats": args.bootstrap_repeats,
                "seed": args.bootstrap_seed,
                "note": "exploratory cluster bootstrap; the reported seed SD is the primary "
                        "spread measure",
            },
        },
        "readout_definitions": READOUT_DESCRIPTIONS,
        "reference_check": verification,
        "elapsed_seconds": time.time() - start,
    }
    write_json(args.output / "summary.json", summary)
    print(f"Wrote {args.output} ({len(rows)} metric rows)", flush=True)
    if verification:
        print(json.dumps(verification, indent=2), flush=True)
        if not verification["passed"]:
            message = f"Reference check found {verification['mismatch_count']} mismatches"
            if args.fail_on_reference_mismatch:
                raise SystemExit(message)
            print(f"{message}; continuing because --fail-on-reference-mismatch is not set",
                  flush=True)


if __name__ == "__main__":
    main()
