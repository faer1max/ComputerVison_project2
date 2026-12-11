"""CPU evaluator for the few-shot CLIP study (M0/M1/M2/M3).

Reads the harvested CLIP cube and never touches the GPU. Every map is rebuilt
from stored cosines or stored patch tokens with the exact geometry of the shared
course448 protocol: 448 input, 32x32 patch grid, bilinear upsampling with
align_corners=False, gaussian sigma 4, masks nearest + >0.

Gate order matters: --gate-only rebuilds A0 and diffs it against the published
Part 2 maps (<=1e-6) before any new method is scored.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.metrics import auc, average_precision_score, roc_auc_score
from skimage.measure import label as connected_components

PROJECT = Path(__file__).resolve().parents[2]
SIZE, GRID, SIGMA, TEMP = 448, 32, 4.0, 0.07
LAYERS = [3, 6, 9, 12, 15, 18, 21, 24]
L24 = LAYERS.index(24)
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]


# ---------------------------------------------------------------- geometry

def _axis_weights(n_in: int, n_out: int):
    scale = n_in / n_out
    dst = np.arange(n_out, dtype=np.float64)
    src = (dst + 0.5) * scale - 0.5
    src = np.clip(src, 0.0, n_in - 1)
    lo = np.floor(src).astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    return lo, hi, (src - lo)


def bilinear(image: np.ndarray, out_hw=(SIZE, SIZE)) -> np.ndarray:
    """Bilinear resample matching torch.nn.functional.interpolate(align_corners=False)."""
    if image.ndim == 2:
        image = image[..., None]
        squeeze = True
    else:
        squeeze = False
    h_in, w_in, channels = image.shape
    y_lo, y_hi, wy = _axis_weights(h_in, out_hw[0])
    x_lo, x_hi, wx = _axis_weights(w_in, out_hw[1])
    top = image[y_lo][:, x_lo] * (1 - wx)[None, :, None] + image[y_lo][:, x_hi] * wx[None, :, None]
    bottom = image[y_hi][:, x_lo] * (1 - wx)[None, :, None] + image[y_hi][:, x_hi] * wx[None, :, None]
    out = top * (1 - wy)[:, None, None] + bottom * wy[:, None, None]
    return out[..., 0] if squeeze else out


def two_class_probabilities(cosines: np.ndarray, temperature: float = TEMP) -> np.ndarray:
    logits = cosines / temperature
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


def dense_map(values: np.ndarray) -> np.ndarray:
    """32x32 (or gxg) score grid -> smoothed 448x448 map, the shared pipeline."""
    side = int(round(values.shape[0] ** 0.5))
    upsampled = bilinear(values.reshape(side, side), (SIZE, SIZE))
    return gaussian_filter(upsampled.astype(np.float32), sigma=SIGMA)


def image_score(anomaly_map: np.ndarray, fraction: float = 0.01) -> float:
    values = np.sort(np.asarray(anomaly_map, dtype=np.float32).ravel())[::-1]
    count = max(1, int(np.ceil(values.size * fraction)))
    return float(values[:count].mean())


def sharpen(values: np.ndarray) -> np.ndarray:
    z = np.asarray(values, dtype=np.float64)
    spread = z.std()
    return (z - z.mean()) / spread if spread > 0 else z * 0.0


# ---------------------------------------------------------------- metrics

def aupro(masks: list[np.ndarray], maps: list[np.ndarray], max_fpr: float = 0.30,
          num_thresholds: int = 200) -> dict:
    """Mirror of part1/03_evaluate.py:evaluate_aupro working on arrays."""
    background, region_scores = [], []
    minimum, maximum = np.inf, -np.inf
    for score_map, true_mask in zip(maps, masks):
        score_map = np.asarray(score_map, dtype=np.float32)
        minimum = min(minimum, float(score_map.min()))
        maximum = max(maximum, float(score_map.max()))
        background.append(score_map[true_mask == 0])
        labels = connected_components(true_mask.astype(bool), connectivity=2)
        for component in range(1, int(labels.max()) + 1):
            region_scores.append(score_map[labels == component])
    if not region_scores:
        raise ValueError("AUPRO requires at least one annotated region")
    background = np.sort(np.concatenate(background))
    region_scores = [np.sort(values) for values in region_scores]
    thresholds = np.concatenate(([np.inf], np.linspace(maximum, minimum, num_thresholds)))
    fpr_points, pro_points = [], []
    for threshold in thresholds:
        fpr = (background.size - np.searchsorted(background, threshold, side="left")) / background.size
        pro = float(np.mean([(values.size - np.searchsorted(values, threshold, side="left")) / values.size
                             for values in region_scores]))
        fpr_points.append(float(fpr))
        pro_points.append(pro)
    fpr_points = np.asarray(fpr_points, dtype=np.float64)
    pro_points = np.asarray(pro_points, dtype=np.float64)
    unique = np.unique(fpr_points)
    best = np.asarray([pro_points[fpr_points == value].max() for value in unique])
    inside = unique < max_fpr
    curve_fpr = np.concatenate((unique[inside], [max_fpr]))
    curve_pro = np.concatenate((best[inside], [float(np.interp(max_fpr, unique, best))]))
    return {"aupro": float(auc(curve_fpr, curve_pro) / max_fpr), "regions": int(len(region_scores))}


def evaluate(labels: np.ndarray, scores: np.ndarray, masks: list[np.ndarray], maps: list[np.ndarray],
             validation_scores: np.ndarray, validation_maps: list[np.ndarray]) -> dict:
    image_threshold = float(np.quantile(validation_scores, 0.95, method="higher"))
    normal_pixels = np.concatenate([m.ravel() for m in validation_maps]) if validation_maps else np.zeros(1)
    pixel_threshold = float(np.quantile(normal_pixels, 0.99, method="higher"))
    flat_masks = np.concatenate([m.ravel() for m in masks]).astype(bool)
    flat_maps = np.concatenate([m.ravel() for m in maps])
    normal = labels == 0
    return {
        "image_auroc": float(roc_auc_score(labels, scores)),
        "image_ap": float(average_precision_score(labels, scores)),
        "image_threshold": image_threshold,
        "validation_fpr": float((validation_scores > image_threshold).mean()),
        "test_fpr": float((scores[normal] > image_threshold).mean()),
        "recall": float((scores[~normal] > image_threshold).mean()),
        "pixel_auc_roc": float(roc_auc_score(flat_masks, flat_maps)),
        "pixel_ap": float(average_precision_score(flat_masks, flat_maps)),
        "pixel_threshold": pixel_threshold,
        "test_pixel_fpr": float((flat_maps[~flat_masks] > pixel_threshold).mean()),
        "pixel_recall": float((flat_maps[flat_masks] > pixel_threshold).mean()),
        **aupro(masks, maps),
    }


# ---------------------------------------------------------------- cube access

class Cube:
    def __init__(self, root: Path):
        self.root = root
        self.text = np.load(root / "manifest/text_anchors.npz")["text"].astype(np.float32)
        self.references = json.loads((root / "manifest/references.json").read_text(encoding="utf-8"))
        self._tokens = {}

    def record(self, category: str, split: str, stem: str) -> dict:
        return np.load(self.root / "clip" / category / split / f"{stem}.npz")

    def tokens(self, category: str, split: str, stem: str) -> np.ndarray:
        key = (category, split, stem)
        if key not in self._tokens:
            tokens = self.record(category, split, stem)["tok24"].astype(np.float32)
            self._tokens[key] = tokens / np.maximum(np.linalg.norm(tokens, axis=-1, keepdims=True), 1e-8)
        return self._tokens[key]

    def clear_token_cache(self) -> None:
        self._tokens.clear()

    def reference_tokens(self, category: str, images: list[str]) -> np.ndarray:
        rows = []
        for relative in images:
            stored = np.load(self.root / "ref" / category / f"{Path(relative).stem}.npz")["tok24"].astype(np.float32)
            rows.append(stored / np.maximum(np.linalg.norm(stored, axis=-1, keepdims=True), 1e-8))
        return np.concatenate(rows, axis=0)


def a0_grid(record, layer: int = L24) -> np.ndarray:
    """32x32 abnormal-class probability grid, exactly as part2/benchmark.py builds it."""
    cosines = record["cos_vv"][layer][1:, :].astype(np.float32)      # drop the CLS row
    probability = two_class_probabilities(cosines)[:, 1]
    return probability.reshape(GRID, GRID)


def margin_grid(record, layer: int = L24) -> np.ndarray:
    cosines = record["cos_vv"][layer][1:, :].astype(np.float32)
    return (cosines[:, 1] - cosines[:, 0]).reshape(GRID, GRID)


def pooled_moments(grids: list[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate([grid.ravel() for grid in grids])
    return float(values.mean()), float(values.std() or 1.0)


def fuse_grids(margin: np.ndarray, distance: np.ndarray, rule: str,
               mu_m: float, sd_m: float, mu_d: float, sd_d: float) -> np.ndarray:
    zm = (margin - mu_m) / sd_m
    zd = (distance - mu_d) / sd_d
    if rule == "z":
        return (0.5 * zm + 0.5 * zd).astype(np.float32)
    if rule == "min":
        return np.minimum(zm, zd).astype(np.float32)
    rank_m = pd.Series(margin.ravel()).rank(pct=True).to_numpy().reshape(margin.shape)
    rank_d = pd.Series(distance.ravel()).rank(pct=True).to_numpy().reshape(distance.shape)
    return (0.5 * rank_m + 0.5 * rank_d).astype(np.float32)


def distance_grid(query_tokens: np.ndarray, bank: np.ndarray) -> np.ndarray:
    similarity = np.clip(query_tokens @ bank.T, -1.0, 1.0)
    return (1.0 - similarity.max(axis=1)).reshape(GRID, GRID)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=PROJECT / "part3/direction_d/harvest")
    parser.add_argument("--part2", type=Path, default=PROJECT / "outputs/course448/part2/full/clip")
    parser.add_argument("--out", type=Path, default=PROJECT / "results/part3_few_shot_clip")
    parser.add_argument("--category", default=None)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--selections", type=Path, default=PROJECT / "part2/reference_selections.csv")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--shots", default="1")
    args = parser.parse_args()

    sys.path.insert(0, str(PROJECT / "part1"))
    import common

    cube = Cube(args.harvest)
    selections = pd.read_csv(args.selections, dtype={"seed": int, "shot": int})
    categories = [args.category] if args.category else CATEGORIES
    rows, gate = [], {}

    for category in categories:
        fit, validation = common.split_normal_train(common.load_visa_split(category, "train"))
        test = common.load_visa_split(category, "test")
        val_rows = list(validation.itertuples())
        test_rows = list(test.itertuples())
        masks_val = [common.load_mask(None) for _ in val_rows]
        masks_test = [common.load_mask(r.mask) for r in test_rows]
        labels = np.array([1 if r.label == "anomaly" else 0 for r in test_rows])

        val_maps, test_maps = [], []
        for row in val_rows:
            record = cube.record(category, "validation", Path(row.image).stem)
            val_maps.append(dense_map(a0_grid(record)))
        for row in test_rows:
            record = cube.record(category, "test", Path(row.image).stem)
            test_maps.append(dense_map(a0_grid(record)))

        if args.gate_only:
            published = args.part2 / category / "test" / "maps"
            differences = []
            for index, anomaly_map in enumerate(test_maps):
                path = published / f"{index:04d}.npy"
                if not path.exists():
                    continue
                reference = np.load(path).astype(np.float32)
                differences.append(float(np.abs(reference - anomaly_map).max()))
            gate[category] = {"images": len(differences),
                              "max_abs_diff": max(differences) if differences else None}
            print(category, gate[category], flush=True)
            continue

        baseline = evaluate(labels, np.array([image_score(m) for m in test_maps]), masks_test, test_maps,
                            np.array([image_score(m) for m in val_maps]), val_maps)
        rows.append({"method": "M0_zero_shot", "k": 0, "seed": 0, "category": category, **baseline})
        print("M0", category, baseline["image_auroc"], flush=True)

        for seed in [int(value) for value in args.seeds.split(",")]:
            for shot in [int(value) for value in args.shots.split(",")]:
                chosen = selections.query("category == @category and seed == @seed and shot == @shot").image.tolist()
                if len(chosen) != shot:
                    raise ValueError(f"expected {shot} references, found {len(chosen)}")
                bank = cube.reference_tokens(category, chosen)

                reference_scores = []
                for relative in chosen:
                    record = np.load(cube.root / "ref" / category / f"{Path(relative).stem}.npz")
                    reference_scores.append(image_score(dense_map(a0_grid(record))))
                reference_scores = np.array(reference_scores)

                # M1: reference-standardised score, validation-calibrated threshold
                mean_reference, std_reference = float(reference_scores.mean()), float(reference_scores.std(ddof=1) or 1.0)
                m1_test = (np.array([image_score(m) for m in test_maps]) - mean_reference) / std_reference
                m1_val = (np.array([image_score(m) for m in val_maps]) - mean_reference) / std_reference
                m1 = evaluate(labels, m1_test, masks_test, test_maps, m1_val, val_maps)
                rows.append({"method": "M1a_reference_scaled", "k": shot, "seed": seed, "category": category, **m1})

                # M1b: threshold taken from the references instead of the validation split
                threshold = float(reference_scores.max())
                scores_m0 = np.array([image_score(m) for m in test_maps])
                rows.append({"method": "M1b_reference_threshold", "k": shot, "seed": seed, "category": category,
                             "image_threshold": threshold,
                             "validation_fpr": float((np.array([image_score(m) for m in val_maps]) > threshold).mean()),
                             "test_fpr": float((scores_m0[labels == 0] > threshold).mean()),
                             "recall": float((scores_m0[labels == 1] > threshold).mean()),
                             "image_auroc": m1["image_auroc"], "image_ap": m1["image_ap"]})

                # grids first, one smoothing pass after fusion (Section 3 of the run plan)
                val_margin = [margin_grid(cube.record(category, "validation", Path(r.image).stem)) for r in val_rows]
                test_margin = [margin_grid(cube.record(category, "test", Path(r.image).stem)) for r in test_rows]
                val_distance = [distance_grid(cube.tokens(category, "validation", Path(r.image).stem), bank) for r in val_rows]
                test_distance = [distance_grid(cube.tokens(category, "test", Path(r.image).stem), bank) for r in test_rows]

                m2_val = [dense_map(grid) for grid in val_distance]
                m2_test = [dense_map(grid) for grid in test_distance]
                m2 = evaluate(labels, np.array([image_score(m) for m in m2_test]), masks_test, m2_test,
                              np.array([image_score(m) for m in m2_val]), m2_val)
                rows.append({"method": "M2_clip_memory", "k": shot, "seed": seed, "category": category, **m2})

                mu_m, sd_m = pooled_moments(val_margin)
                mu_d, sd_d = pooled_moments(val_distance)
                for name, rule in (("M3_z_mean", "z"), ("M3_min", "min"), ("M3_rank_mean", "rank")):
                    fused_val = [dense_map(fuse_grids(m, d, rule, mu_m, sd_m, mu_d, sd_d))
                                 for m, d in zip(val_margin, val_distance)]
                    fused_test = [dense_map(fuse_grids(m, d, rule, mu_m, sd_m, mu_d, sd_d))
                                  for m, d in zip(test_margin, test_distance)]
                    result = evaluate(labels, np.array([image_score(m) for m in fused_test]), masks_test, fused_test,
                                      np.array([image_score(m) for m in fused_val]), fused_val)
                    rows.append({"method": name, "k": shot, "seed": seed, "category": category, **result})
                cube.clear_token_cache()
                print("k", shot, "seed", seed, category, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.gate_only:
        (args.out / "gate_a0.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
        return
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "metrics.csv", index=False)
    summary = table.groupby(["method", "k"]).agg({"image_auroc": ["mean", "std"], "image_ap": ["mean", "std"],
                                                  "pixel_auc_roc": ["mean", "std"], "pixel_ap": ["mean", "std"],
                                                  "aupro": ["mean", "std"], "test_fpr": ["mean", "std"]})
    summary.to_csv(args.out / "stability.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
