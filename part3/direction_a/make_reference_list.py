"""Build the unique reference-image list the CLIP few-shot family needs.

The 270 reference use records in part2/reference_selections.csv collapse to 143
unique images. Both the DINO bank and the CLIP memory bank are built from exactly
these images, so they are forwarded once and stored as ref/ records. The script
also asserts the rule stated in the harvest plan: every reference belongs to the
normal *fit* rows and never to validation or test.
"""
from __future__ import annotations

import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "part1"))

import common  # noqa: E402  (torch is imported only inside functions)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("harvest_reference_list.csv")
    selections = list(csv.DictReader((ROOT / "part2/reference_selections.csv").open(encoding="utf-8")))
    uses = defaultdict(list)
    for row in selections:
        uses[(row["category"], row["image"])].append((int(row["seed"]), int(row["shot"])))

    fit = {}
    validation = {}
    test = {}
    for category in common.REQUIRED_CATEGORIES:
        frame_fit, frame_val = common.split_normal_train(common.load_visa_split(category, "train"))
        fit[category] = set(frame_fit.image)
        validation[category] = set(frame_val.image)
        test[category] = set(common.load_visa_split(category, "test").image)

    rows = []
    violations = []
    for (category, relative), used in sorted(uses.items()):
        path = common.DATA_ROOT / relative
        if relative in fit[category]:
            role = "fit"
        elif relative in validation[category]:
            role = "validation"
        elif relative in test[category]:
            role = "test"
        else:
            role = "unknown"
        if role != "fit":
            violations.append((category, relative, role))
        rows.append({
            "category": category,
            "image": relative,
            "stem": Path(relative).stem,
            "sha256": digest(path),
            "role": role,
            "used_by_seed_shot": ";".join(f"{seed}/{shot}" for seed, shot in sorted(used)),
            "n_configurations": len(used),
        })

    if violations:
        raise SystemExit(f"reference outside the fit split: {violations[:5]}")

    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    per_category = defaultdict(int)
    for row in rows:
        per_category[row["category"]] += 1
    print("unique references", len(rows), dict(per_category))
    print("all references are fit rows:", not violations)
    print("write", target)


if __name__ == "__main__":
    main()
