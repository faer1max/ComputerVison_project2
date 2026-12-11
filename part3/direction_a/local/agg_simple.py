"""Compare image-level aggregations of the DINOv2 k-shot distance field, one threshold each.

Scope is deliberately narrow: only the function that turns the 32x32 grid of distances to
the k normal references into a single image score varies. Stream, references, split,
calibration rule and metric code are frozen.

  stream      DINOv2 ViT-S/14 layer 12, squared L2 to the nearest reference patch / 2,
              zero outside that image's PCA foreground mask (the Part 2 pipeline)
  spaces      p32   the raw 32x32 grid (1024 values)
              m448  bilinear to 448x448 then gaussian sigma=4 (the released space)
  threshold   one rule for every statistic: tau = quantile_0.95 of the same statistic on
              the normal validation split of the same (category, seed, shot), method
              "higher", decision score > tau

The tail-family weights are parametrised by the decay length L = f * n in rank units and
not by t, because the two spaces have n = 1024 and n = 200704: the same t is a different
statistic in each, and t <= 0.9 collapses to max in m448 (weights die within ten pixels).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label as nd_label

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/VisA"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SPACES = ("p32", "m448")
SIZE, GRID, SIGMA = 448, 32, 4.0

TOPK_Q = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.10)
GEO_F = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.10)
PCT_P = (99.9, 99.0, 95.0)
AREA_F = (0.99, 0.95)
BINS = ((0.0, 0.002), (0.002, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 1.01))
BIN_NAMES = ["<0.2%", "0.2-0.5%", "0.5-1%", "1-2%", ">=2%"]
BASELINE = ("m448", "topk1%")


def tag(value: float) -> str:
    return f"{value * 100:g}%"


def bilinear(grid: np.ndarray, out: int) -> np.ndarray:
    """torch.nn.functional.interpolate(mode='bilinear', align_corners=False).

    Accepts a single (side, side) grid or a stack (count, side, side).
    """
    source = np.asarray(grid, dtype=np.float32)
    batch = source.ndim == 3
    if not batch:
        source = source[None]
    side = source.shape[-1]
    coords = (np.arange(out, dtype=np.float64) + 0.5) * (side / out) - 0.5
    coords = np.clip(coords, 0.0, side - 1)
    low = np.floor(coords).astype(np.int64)
    high = np.minimum(low + 1, side - 1)
    weight = (coords - low).astype(np.float32)
    rows = source[:, low, :] * (1 - weight)[None, :, None] + source[:, high, :] * weight[None, :, None]
    result = rows[:, :, low] * (1 - weight)[None, None, :] + rows[:, :, high] * weight[None, None, :]
    return result if batch else result[0]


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


def wilson(hits: float, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    p = hits / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mask_for(relative: str) -> np.ndarray:
    path = DATA / relative.replace("/Images/", "/Masks/").replace("/Normal/", "/Anomaly/")
    path = path.with_suffix(".png")
    if not path.exists():
        return np.zeros((SIZE, SIZE), dtype=bool)
    with Image.open(path) as source:
        return np.asarray(source.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0


class Space:
    """Precomputed constants that depend only on (space, n)."""

    def __init__(self, name: str, n: int):
        self.name = name
        self.n = n
        self.counts = [max(1, int(math.ceil(q * n))) for q in TOPK_Q]
        self.geo_names, self.geo_weights = [], []
        for f in GEO_F:
            length = f * n
            if length <= 1.0:
                weights = np.ones(1, dtype=np.float32)
            else:
                t = 1.0 - 1.0 / length
                m = int(min(n, 30.0 * length + 16.0))
                weights = np.exp(np.arange(m, dtype=np.float64) * math.log(t))
                weights = (weights / weights.sum()).astype(np.float32)
            self.geo_names.append(f"geo{tag(f)}")
            self.geo_weights.append((f, weights, length))
        self.pct_idx = [int(round((1.0 - p / 100.0) * (n - 1))) for p in PCT_P]
        self.i999, self.i99, self.i50 = [
            int(round((1.0 - p / 100.0) * (n - 1))) for p in (99.9, 99.0, 50.0)]


def stats_for(space: Space, field2d: np.ndarray, valid: np.ndarray, thr95: float, thr99: float) -> dict:
    flat = field2d.ravel()
    desc = np.sort(flat)[::-1]
    out = {}
    out["max"] = float(desc[0])
    for q, count in zip(TOPK_Q, space.counts):
        out[f"topk{tag(q)}"] = float(desc[:count].mean())
    for name, (f, weights, length) in zip(space.geo_names, space.geo_weights):
        if length <= 1.0:
            out[name] = float(desc[0])
        else:
            out[name] = float(desc[:weights.size] @ weights)
    for p, index in zip(PCT_P, space.pct_idx):
        out[f"pct{p:g}"] = float(desc[index])
    mean_all = float(flat.mean())
    std_all = float(flat.std())
    out["mean_all"] = mean_all
    out["meanstd1"] = mean_all + std_all
    out["meanstd2"] = mean_all + 2.0 * std_all
    out["mean_valid"] = float(flat[valid].mean()) if valid.any() else mean_all
    spread = float(desc[space.i99] - desc[space.i50])
    out["tailratio"] = float((desc[space.i999] - desc[space.i99]) / spread) if spread > 1e-12 else 0.0
    total = float(flat.sum())
    if total > 0:
        p = flat / total
        nz = p > 0
        out["entropy"] = float(-(p[nz] * np.log(p[nz])).sum())
    else:
        out["entropy"] = 0.0
    out["area99"] = float(np.count_nonzero(flat > thr99) / flat.size)
    out["area95"] = float(np.count_nonzero(flat > thr95) / flat.size)
    thresholded = field2d > thr99
    if thresholded.any():
        labels, count = nd_label(thresholded, structure=np.ones((3, 3), dtype=np.int8))
        out["blob99"] = float(np.bincount(labels.ravel())[1:].max()) if count else 0.0
    else:
        out["blob99"] = 0.0
    side = field2d.shape[0]
    top = max(1, int(math.ceil(0.01 * side * side)))
    pick = np.argpartition(flat, flat.size - top)[flat.size - top:]
    rows, cols = np.divmod(pick, side)
    low, high = int(0.2 * side), side - int(0.2 * side)
    inside = (rows >= low) & (rows < high) & (cols >= low) & (cols < high)
    out["centre"] = float(inside.mean())
    return out


def build(space_name: str, dists: np.ndarray, valid: np.ndarray):
    if space_name == "p32":
        return [dists[i].reshape(GRID, GRID) for i in range(dists.shape[0])], valid
    grids = [gaussian_filter(bilinear(dists[i].reshape(GRID, GRID), SIZE), sigma=SIGMA)
             for i in range(dists.shape[0])]
    mask_up = bilinear(valid.astype(np.float32).reshape(-1, GRID, GRID), SIZE).reshape(valid.shape[0], -1) > 0.5
    return grids, mask_up


def process_category(job) -> dict:
    harvest, category, seeds, shots, report = job
    root = harvest / "dino" / "dist"
    rows, blocks, gate_native = [], {}, 0.0
    for seed in seeds:
        for shot in shots:
            base = root / category / f"seed_{seed}" / f"shot_{shot}"
            with np.load(base / "validation.npz") as v, np.load(base / "test.npz") as t:
                dists_val, mask_val = v["dists"].astype(np.float32), v["mask"].astype(bool)
                dists_test, mask_test = t["dists"].astype(np.float32), t["mask"].astype(bool)
                native_test = t["native"].astype(np.float32)
                meta_val = json.loads(str(v["meta_json"]))
                meta_test = json.loads(str(t["meta_json"]))
            if report:
                print(f"  {category} s{seed} k{shot}: val {dists_val.shape[0]} test {dists_test.shape[0]}", flush=True)
            label_val = np.array([1 if x == "anomaly" else 0 for x in meta_val["labels"]])
            assert label_val.sum() == 0, "validation split must be normal only"
            label_test = np.array([1 if x == "anomaly" else 0 for x in meta_test["labels"]])
            gate_native = max(gate_native, float(np.abs(np.sort(dists_test, axis=1)[:, ::-1][:, :10].mean(axis=1) - native_test).max()))
            areas = np.zeros(len(label_test), dtype=np.float32)
            for index, (label, relative) in enumerate(zip(label_test, meta_test["rel_paths"])):
                if label == 1:
                    areas[index] = mask_for(relative).mean()
            for space_name in SPACES:
                grids_val, valid_val = build(space_name, dists_val, mask_val)
                grids_test, valid_test = build(space_name, dists_test, mask_test)
                flat_val = np.concatenate([g.ravel() for g in grids_val])
                thr95 = float(np.quantile(flat_val, 0.95, method="higher"))
                thr99 = float(np.quantile(flat_val, 0.99, method="higher"))
                del flat_val
                space = Space(space_name, grids_val[0].size)
                scores_val = [stats_for(space, g, valid_val[i].ravel(), thr95, thr99)
                              for i, g in enumerate(grids_val)]
                scores_test = [stats_for(space, g, valid_test[i].ravel(), thr95, thr99)
                               for i, g in enumerate(grids_test)]
                names = list(scores_val[0])
                matrix_val = np.array([[row[n] for n in names] for row in scores_val], dtype=np.float64)
                matrix_test = np.array([[row[n] for n in names] for row in scores_test], dtype=np.float64)
                blocks[(seed, shot, space_name)] = (category, names, label_test, areas, matrix_test)
                for column, name in enumerate(names):
                    vals = matrix_val[:, column]
                    tests = matrix_test[:, column]
                    tau = float(np.quantile(vals, 0.95, method="higher"))
                    hit_anomaly = tests[label_test == 1] > tau
                    hit_normal = tests[label_test == 0] > tau
                    row = {"space": space_name, "stat": name, "category": category, "seed": seed,
                           "shot": shot, "auroc": auroc(label_test, tests),
                           "ap": average_precision(label_test, tests), "tau": tau,
                           "recall": float(hit_anomaly.mean()) if hit_anomaly.size else float("nan"),
                           "fpr": float(hit_normal.mean()) if hit_normal.size else float("nan"),
                           "n_anomaly": int(label_test.sum()), "n_normal": int(label_test.size - label_test.sum())}
                    lo, hi = wilson(float(hit_anomaly.sum()), int(hit_anomaly.size))
                    row["ci_recall_lo"], row["ci_recall_hi"] = lo, hi
                    lo, hi = wilson(float(hit_normal.sum()), int(hit_normal.size))
                    row["ci_fpr_lo"], row["ci_fpr_hi"] = lo, hi
                    for name_bin, (low, high) in zip(BIN_NAMES, BINS):
                        selected = (label_test == 1) & (areas >= low) & (areas < high)
                        row[f"rec_{name_bin}"] = float((tests[selected] > tau).mean()) if selected.any() else float("nan")
                        row[f"n_{name_bin}"] = int(selected.sum())
                    rows.append(row)
    return {"rows": rows, "blocks": blocks, "gate_native": gate_native}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harvest", type=Path, default=Path(__file__).resolve().parents[1] / "harvest")
    parser.add_argument("--category", default=None)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--shots", default="1,2,4,8")
    parser.add_argument("--workers", type=int, default=1, help="1 = sequential; >1 needs permission to open pipes")
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    shots = [int(s) for s in args.shots.split(",")]
    categories = [args.category] if args.category else CATEGORIES
    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.harvest, c, seeds, shots, False) for c in categories]
    results = []
    if args.workers <= 1:
        # The file sandbox on this host denies named pipes, so multiprocessing is not
        # available here; the sequential path is the default for that reason.
        for job in jobs:
            result = process_category(job)
            results.append(result)
            print("done", job[1], flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(categories))) as pool:
            for result in pool.map(process_category, jobs):
                results.append(result)
                print("done", result["rows"][0]["category"] if result["rows"] else "?", flush=True)

    rows = [row for result in results for row in result["rows"]]
    native_gate = max(result["gate_native"] for result in results)
    blocks = {}
    for result in results:
        for key, value in result["blocks"].items():
            blocks.setdefault(key, []).append(value)

    fields = list(rows[0])
    target = args.out_dir / "agg_simple_image.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("write", target, len(rows), "rows")

    # paired bootstrap of macro AUROC against the released statistic
    rng = np.random.default_rng(0)
    boot_rows = []
    by_config = {}
    for row in rows:
        by_config.setdefault((row["space"], row["seed"], row["shot"]), {}).setdefault(row["stat"], []).append(row)
    for (space_name, seed, shot), per_stat in sorted(by_config.items()):
        stats_names = sorted(per_stat)
        deltas = {name: [] for name in stats_names}
        for _ in range(args.boot):
            macro = {name: 0.0 for name in stats_names}
            count = 0
            for category, names, label_test, areas, matrix_test in blocks[(seed, shot, space_name)]:
                size = label_test.size
                index = rng.integers(0, size, size)
                # images are rows of matrix_test and share the file order with label_test
                labels = label_test[index]
                if labels.sum() == 0 or labels.sum() == size:
                    continue
                for name in stats_names:
                    column = names.index(name)
                    macro[name] += auroc(labels, matrix_test[index, column])
                count += 1
            if count == 0:
                continue
            base = macro[BASELINE[1]] / count
            for name in stats_names:
                deltas[name].append(macro[name] / count - base)
        for name in stats_names:
            values = np.array(deltas[name])
            row = {k: v for k, v in per_stat[name][0].items() if k in ("space", "stat", "seed", "shot")}
            row["d_auroc"] = float(np.mean([r["auroc"] for r in per_stat[name]]) - np.mean([r["auroc"] for r in per_stat[BASELINE[1]]]))
            row["ci_lo"], row["ci_hi"] = float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
            boot_rows.append(row)
    target = args.out_dir / "agg_simple_boot.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(boot_rows[0]))
        writer.writeheader()
        writer.writerows(boot_rows)
    print("write", target, len(boot_rows), "rows")

    summary = {"rows": len(rows), "categories": categories, "seeds": seeds, "shots": shots,
               "native_gate_max_abs": native_gate, "boot_reps": args.boot,
               "seconds": round(time.perf_counter() - started, 1)}
    (args.out_dir / "agg_simple_meta.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
