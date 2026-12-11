"""Build the image list the GPU harvest will consume.

The list is derived from the Part 2 prediction CSVs, so the harvest order, split
membership and labels are exactly those of the published run. Each row records the
source-file SHA256 so the remote harvest cannot silently work on a different image
(plan gate G5). Nothing here reads test labels for any decision; labels are copied
for bookkeeping only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PART2 = ROOT / "outputs/course448/part2/full/clip"
DATA = ROOT / "data/VisA"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]
SPLITS = ["validation", "test"]


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("harvest_inventory.csv")
    rows = []
    for category in CATEGORIES:
        for split in SPLITS:
            source = PART2 / category / split / "predictions.csv"
            with source.open(encoding="utf-8", newline="") as handle:
                records = list(csv.DictReader(handle))
            for index, record in enumerate(records):
                relative = record["image"]
                path = DATA / relative
                with Image.open(path) as image:
                    width, height = image.size
                rows.append({
                    "index": index,
                    "category": category,
                    "split": split,
                    "label": record["label"],
                    "rel_path": relative,
                    "width": width,
                    "height": height,
                    "sha256": digest(path),
                })
            print("listed", category, split, len(records), flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {f"{c}/{s}": sum(1 for r in rows if r["category"] == c and r["split"] == s)
               for c in CATEGORIES for s in SPLITS}
    print(json.dumps({"total": len(rows), "per_group": summary}, indent=1))


if __name__ == "__main__":
    main()
