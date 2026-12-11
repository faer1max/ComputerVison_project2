"""CPU-side CLIP-space few-shot distances (family F) from the layer-24 tokens.

No GPU and no model: the tokens stored by the CLIP harvest are enough. For every
(category, seed, shot) configuration this rebuilds the normal patch bank from the
k reference images and stores, per query image, the cosine distance to the nearest
reference patch. This is the memory term d(x) of the few-shot CLIP rows (M2, M3).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GRID = 32
PATCHES = GRID * GRID
CHUNK = 4


def load_tokens(path: Path) -> np.ndarray:
    with np.load(path) as record:
        tokens = record["tok24"].astype(np.float32)
    norms = np.linalg.norm(tokens, axis=-1, keepdims=True)
    return tokens / np.clip(norms, 1e-8, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path.home() / "cv/src")
    parser.add_argument("--out", type=Path, default=Path.home() / "cv/harvest")
    parser.add_argument("--category", default=None)
    args = parser.parse_args()

    out = args.out
    selections = list(csv.DictReader((args.src / "part2/reference_selections.csv").open(encoding="utf-8")))
    inventory = list(csv.DictReader((args.src / "part3/direction_a/harvest_inventory.csv").open(encoding="utf-8")))
    if args.category:
        selections = [r for r in selections if r["category"] == args.category]
        inventory = [r for r in inventory if r["category"] == args.category]

    picks = defaultdict(list)
    for row in selections:
        picks[(row["category"], int(row["seed"]), int(row["shot"]))].append(row["image"])
    # Query records are named by inventory index (stems are not unique: 47 pairs
    # share a stem across the Normal and Anomaly folders of the same split).
    index_of = {(row["category"], row["split"], row["rel_path"]): int(row["index"]) for row in inventory}

    by_category = defaultdict(list)
    for row in inventory:
        by_category[row["category"]].append(row)

    reference_cache: dict[str, np.ndarray] = {}
    for category in sorted(by_category):
        for (cat, seed, shot), images in sorted(picks.items()):
            if cat != category:
                continue
            bank_parts = []
            for relative in images:
                key = f"{category}/{relative}"
                if key not in reference_cache:
                    reference_cache[key] = load_tokens(out / "ref" / category / f"{Path(relative).stem}.npz")
                bank_parts.append(reference_cache[key])
            bank = np.concatenate(bank_parts, axis=0)
            for split in ("validation", "test"):
                rows = [r for r in by_category[category] if r["split"] == split]
                if not rows:
                    continue
                target = out / "clipfs/dist" / category / f"seed_{seed}" / f"shot_{shot}"
                target.mkdir(parents=True, exist_ok=True)
                dists = np.zeros((len(rows), PATCHES), dtype=np.float32)
                masks = np.zeros((len(rows), PATCHES), dtype=np.uint8)
                for start in range(0, len(rows), CHUNK):
                    block = rows[start:start + CHUNK]
                    queries = np.concatenate([
                        load_tokens(out / "clip" / category / split / f"{index_of[(category, split, r['rel_path'])]:04d}.npz")
                        for r in block], axis=0)
                    similarity = queries @ bank.T                      # (CHUNK*patches, bank rows)
                    best = similarity.reshape(len(block), PATCHES, -1).max(axis=-1)
                    dists[start:start + len(block)] = (1.0 - best).astype(np.float32)
                    for offset, row in enumerate(block):
                        mask_path = out / "dino/mask" / category / "448" / f"{Path(row['rel_path']).stem}.npz"
                        if mask_path.exists():
                            with np.load(mask_path) as record:
                                masks[start + offset] = record["mask12"].astype(np.uint8)
                meta = {"category": category, "seed": seed, "shot": shot, "split": split,
                        "layer": 24, "space": "clip_vv_l24", "references": images,
                        "bank_rows": int(bank.shape[0]),
                        "dists_definition": "1 - max cosine to the nearest reference patch",
                        "rel_paths": [r["rel_path"] for r in rows],
                        "image_sha256": [r["sha256"] for r in rows],
                        "labels": [r["label"] for r in rows],
                        "mask_source": "dino/mask layer 12 PCA, for the masked ablation only"}
                np.savez(target / f"{split}.npz", dists=dists, mask=masks, meta_json=np.array(json.dumps(meta)))
                print("clipfs", category, seed, shot, split, len(rows), flush=True)
    print("CLIPFS_DONE", flush=True)


if __name__ == "__main__":
    main()
