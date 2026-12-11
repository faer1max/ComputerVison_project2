"""Rebuild anomaly maps and image scores from the harvest cube, on the CPU.

This is the local half of the harvest contract. It never touches the GPU and never
re-derives data the cube already holds. Two jobs:

  verify  - fidelity gates G1 (maps), G2 (scores) and G8 (tokens -> cosines) against
            the published Part 2 artefacts;
  build   - produce a map for any (layer set, scale, stream, fusion, map space)
            variant, so Direction A and D rows are all CPU work.

Interpolation and smoothing are reimplemented to match the GPU path exactly:
bilinear with align_corners=False, then scipy gaussian_filter(sigma=4, mode
reflect). The verification mode proves that equivalence against real Part 2 maps.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
# Honour the documented Part 2 output root instead of a hard-coded path; a missing
# directory must fail loudly (the verify gate must never pass with zero comparisons).
PART2_ROOT = Path(os.environ.get("CVPROJECT_PART2_OUTPUT", ROOT / "outputs/course448/part2")).resolve()
PART2_MAPS = PART2_ROOT / "full/clip"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


def bilinear(grid: np.ndarray, out: int) -> np.ndarray:
    """Match torch.nn.functional.interpolate(mode='bilinear', align_corners=False)."""
    source = np.asarray(grid, dtype=np.float32)
    side = source.shape[0]
    scale = side / out
    coords = (np.arange(out, dtype=np.float32) + 0.5) * scale - 0.5
    coords = np.clip(coords, 0.0, side - 1)
    low = np.floor(coords).astype(np.int64)
    high = np.minimum(low + 1, side - 1)
    weight = (coords - low).astype(np.float32)
    rows = source[low] * (1 - weight)[:, None] + source[high] * weight[:, None]
    result = rows[:, low] * (1 - weight)[None, :] + rows[:, high] * weight[None, :]
    return result


def posterior(cosines: np.ndarray) -> np.ndarray:
    """2-class softmax at temperature 0.07; returns p_abnormal."""
    logits = cosines.astype(np.float32) / 0.07
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential[..., 1] / exponential.sum(axis=-1)


def rebuild(record_path: Path, scale: int = 448, layer: int = 24, stream: str = "vv",
            fusion: str = "single", map_space: str = "posterior", sigma: float = 4.0) -> np.ndarray:
    with np.load(record_path) as record:
        layers = [int(x) for x in record["layers"]]
        prefix = "" if scale == 448 else f"s{scale}/"
        cosines = record[prefix + f"cos_{stream}"]
    grid = int(round(np.sqrt(cosines.shape[1])))
    index = layers.index(layer)
    if map_space == "posterior":
        field = posterior(cosines[index])
    elif map_space == "margin":
        field = cosines[index][..., 1] - cosines[index][..., 0]
    else:
        raise ValueError(map_space)
    grid_map = field.reshape(grid, grid)
    upsampled = bilinear(grid_map, 448)
    return gaussian_filter(upsampled, sigma=sigma)


def image_score(anomaly_map: np.ndarray, top_fraction: float = 0.01) -> float:
    values = np.asarray(anomaly_map, dtype=np.float32).ravel()
    count = max(1, int(np.ceil(values.size * top_fraction)))
    return float(np.partition(values, values.size - count)[-count:].mean())


def load_inventory(harvest: Path) -> list[dict]:
    path = harvest / "manifest/images.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


G1_TOLERANCE = 1e-4   # cross-device float32 noise between the Part 2 GPU and the harvest GPU
G2_TOLERANCE = 1e-5   # softmax at temperature 0.07 amplifies cross-device float32 noise
G8_TOLERANCE = 1e-3   # tok24 is stored as float16, so the recomputed cosine cannot be exact


def verify(harvest: Path, categories: list[str], max_items: int = 0) -> dict:
    report = {"categories": {}, "max_map_error": 0.0, "max_score_error": 0.0, "compared": 0,
              "missing": 0, "g1_tolerance": G1_TOLERANCE, "g2_tolerance": G2_TOLERANCE}
    with np.load(harvest / "manifest/text_anchors.npz") as anchors:
        text = anchors["text"].astype(np.float32)
    if not PART2_MAPS.is_dir():
        raise SystemExit(f"Part 2 CLIP maps not found at {PART2_MAPS}; run the Part 2 full benchmark first or set CVPROJECT_PART2_OUTPUT")
    for category in categories:
        predictions = PART2_MAPS / category / "test/predictions.csv"
        if not predictions.exists():
            raise SystemExit(f"missing Part 2 predictions for {category}: {predictions}")
        with predictions.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        record_dir = harvest / "clip" / category / "test"
        files = sorted(record_dir.glob("*.npz"))
        if max_items:
            files = files[:max_items]
        map_errors, score_errors = [], []
        for path in files:
            index = int(path.stem)
            with np.load(path) as record:
                meta = json.loads(str(record["meta_json"]))
                cls = record["cls"]
            reference = np.load(PART2_MAPS / category / "test/maps" / f"{index:04d}.npy")
            rebuilt = rebuild(path)
            map_errors.append(float(np.abs(rebuilt - reference).max()))
            logits = (cls.astype(np.float32) @ text.T) / 0.07
            shifted = np.exp(logits - logits.max())
            probability = float(shifted[1] / shifted.sum())
            native = float(rows[index]["native_score"]) if index < len(rows) else float("nan")
            score_errors.append(abs(probability - native))
            if meta.get("label") != rows[index]["label"]:
                raise SystemExit(f"label mismatch at {index}: {meta.get('label')} vs {rows[index]['label']}")
            if meta.get("rel_path") and Path(meta["rel_path"]).as_posix() != rows[index]["image"].replace("\\", "/"):
                raise SystemExit(f"path mismatch at {index}: {meta['rel_path']} vs {rows[index]['image']}")
        report["categories"][category] = {
            "records": len(files),
            "max_map_error": float(np.max(map_errors)) if map_errors else None,
            "median_map_error": float(np.median(map_errors)) if map_errors else None,
            "p95_map_error": float(np.percentile(map_errors, 95)) if map_errors else None,
            "max_score_error": float(np.max(score_errors)) if score_errors else None,
            "g1_pass": bool(map_errors) and float(np.max(map_errors)) <= G1_TOLERANCE,
            "g2_pass": bool(score_errors) and float(np.max(score_errors)) <= G2_TOLERANCE,
        }
        g8_errors = []
        for path in files:
            with np.load(path) as record:
                cosines = record["cos_vv"][-1]
                tokens = record["tok24"].astype(np.float32)
            norms = np.linalg.norm(tokens, axis=-1, keepdims=True)
            recomputed = (tokens / np.clip(norms, 1e-8, None)) @ text.T
            g8_errors.append(float(np.abs(recomputed - cosines).max()))
        if g8_errors:
            report["categories"][category]["max_token_cosine_error"] = float(np.max(g8_errors))
            report["categories"][category]["g8_pass"] = float(np.max(g8_errors)) <= G8_TOLERANCE
            report["max_token_cosine_error"] = max(report.get("max_token_cosine_error", 0.0), float(np.max(g8_errors)))
        report["compared"] += len(files)
        if map_errors:
            report["max_map_error"] = max(report["max_map_error"], float(np.max(map_errors)))
        if score_errors:
            report["max_score_error"] = max(report["max_score_error"], float(np.max(score_errors)))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=Path(__file__).resolve().parents[1] / "harvest")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--category", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    categories = [args.category] if args.category else CATEGORIES
    if args.verify:
        report = verify(args.harvest, categories, args.max_items)
        target = args.out or (Path(__file__).resolve().parent / "fidelity_report.json")
        target.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1))
        # A gate with zero compared records is not a pass.
        if report["compared"] == 0:
            raise SystemExit("fidelity verification compared 0 records; nothing was verified")
        failed = [name for name, item in report["categories"].items()
                  if not (item.get("g1_pass") and item.get("g2_pass") and item.get("g8_pass"))]
        if failed:
            raise SystemExit(f"fidelity gates failed for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
