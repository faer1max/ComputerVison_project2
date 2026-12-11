"""Prepare independent image and pixel review queues from immutable Part 2 maps."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/VisA"
FULL = ROOT / "outputs/course448/part2/full"
OUT = HERE / "results"
sys.path.insert(0, str(ROOT / "part1"))
from common import image_score

CATEGORIES = ("capsules", "pipe_fryum")
SEEDS = (42, 43, 44)
SIZE, CROP, CELL = 448, 112, 28


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def quant(values, levels):
    return np.quantile(values, levels, method="higher")


def heatmap(path):
    field = np.load(ROOT / path, allow_pickle=False)
    if field.dtype != np.float32 or field.shape != (SIZE, SIZE) or not np.isfinite(field).all():
        raise ValueError(f"Invalid archived map: {path}")
    return field


def candidate(field, low, high):
    # 28-pixel stride; ties resolve in row-major order.
    band = (field >= low) & (field <= high)
    counts = band.reshape(16, CELL, 16, CELL).sum(axis=(1, 3))
    windows = np.lib.stride_tricks.sliding_window_view(counts, (4, 4)).sum(axis=(-1, -2))
    y, x = np.unravel_index(windows.argmax(), windows.shape)
    return int(x * CELL), int(y * CELL), int(windows[y, x])


def prepare(category, seed):
    dino = FULL / "dino" / f"seed_{seed}/shot_2" / category
    clip = FULL / "clip" / category
    refs = json.loads((dino / "run.json").read_text())["references"]
    official = sorted((r for r in rows(ROOT / "part2/reference_selections.csv")
                       if (r["category"], r["seed"], r["shot"]) == (category, str(seed), "2")),
                      key=lambda r: int(r["rank"]))
    normal_fit = {r["image"] for r in rows(DATA / "split_csv/1cls.csv")
                  if r["split"] == "train" and r["label"] == "normal"}
    if refs != [r["image"] for r in official] or len(set(refs)) != 2 or not set(refs) <= normal_fit:
        raise ValueError("Invalid normal reference pair")
    items, scores, val_fields = [], [], []
    seen = set(refs)
    max_error = 0.
    for split in ("validation", "test"):
        dr = rows(dino / split / "predictions.csv")
        cr = rows(clip / split / "predictions.csv")
        for i, (d, c) in enumerate(zip(dr, cr, strict=True)):
            if (any(d[k] != c[k] for k in ("image", "label", "mask", "object", "split"))
                    or d["object"] != category or d["split"] != ("train" if split == "validation" else "test")
                    or d["image"] in seen
                    or split == "validation" and d["image"] not in normal_fit):
                raise ValueError("Paired row, reference or split mismatch")
            seen.add(d["image"])
            paths = [(branch / split / "maps" / f"{i:04d}.npy").relative_to(ROOT).as_posix()
                     for branch in (dino, clip)]
            if any(Path(r["map_path"]).name != Path(p).name for r,p in zip((d,c),paths)):
                raise ValueError("Archived map index mismatch")
            fields = [heatmap(p) for p in paths]
            # Compare the same smoothed-map top 1% mean for BOTH models.
            pair = [image_score(f, 0.01) for f in fields]
            max_error = max(max_error, *(abs(v - float(r["score"])) for v, r in zip(pair, (d, c))))
            if max_error > 1e-6:
                raise ValueError(f"Part 2 score mismatch: {max_error}")
            scores.append(pair)
            if split == "validation":
                val_fields.append(fields[0])
            items.append(dict(id=f"{split}_{i:04d}", split=split, image=d["image"], mask=d["mask"],
                              label=int(d["label_id"]), dino_map=paths[0]))
    n = len(val_fields)
    a = np.array(scores)
    mu, sd = a[:n].mean(axis=0), a[:n].std(axis=0, ddof=1)
    if not np.all(sd > 0):
        raise ValueError("Degenerate validation scores")
    s = ((a - mu) / sd).mean(axis=1)
    lo, tau, hi = quant(s[:n], [.90, .95, .975])
    if not lo < tau < hi:
        raise ValueError("Insufficient distinct calibration scores")
    pl, pt, ph = quant(np.stack(val_fields), [.985, .99, .995]).astype(float)
    gate = int(quant([candidate(f, pl, ph)[2] for f in val_fields], .95))
    for i, (item, score) in enumerate(zip(items, s)):
        f = val_fields[i] if i < n else heatmap(item["dino_map"])
        x, y, count = candidate(f, pl, ph)
        image_gate, pixel_gate = bool(lo <= score <= hi), count > gate
        # For image-only review, center the crop on the detector peak.
        if image_gate and not pixel_gate:
            py, px = np.unravel_index(f.argmax(), f.shape)
            x, y = (int(np.clip(v-CROP//2, 0, SIZE-CROP)) for v in (px, py))
        item.update(score=float(score), base=int(score > tau), x=x, y=y, gray_count=count,
                    review_image=image_gate, review_pixel=pixel_gate)
    return dict(category=category, seed=seed, references=refs, mean=mu.tolist(), sd=sd.tolist(),
                image_thresholds=[lo,tau,hi], pixel_thresholds=[pl,pt,ph], pixel_gate=gate,
                max_archive_error=max_error, items=items)


def groups():
    for category in CATEGORIES:
        for seed in SEEDS:
            yield OUT / f"{category}_{seed}"


if __name__ == "__main__":
    for directory in groups():
        cat, seed = directory.name.rsplit("_", 1)
        group = prepare(cat, int(seed))
        save(directory / "queue.json", group)
        print(directory.name, sum(r["review_image"] or r["review_pixel"] for r in group["items"]), flush=True)
