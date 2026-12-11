"""Score the aligned banks on CPU and summarize comparisons on matching reference pools."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from run_alignment import CATEGORIES, DATA, HERE, MASKED, PREVIOUS, SEEDS, VARIANTS, output_path, protocol
from metric_eval import evaluate_maps

OUT = HERE / "results"
FOLLOWUP = "mid12_sharedmask"
MASKED_VARIANTS = (MASKED, FOLLOWUP)
ALL_VARIANTS = (*VARIANTS, *MASKED_VARIANTS)
KEYS = ["condition", "category", "seed"]
METRICS = ["image_auroc", "image_ap", "pixel_ap", "pixel_auroc", "aupro", "small_recall",
           "recall", "test_fpr", "top1_image_auroc", "top1_image_ap"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", encoding="utf8", suffix=".tmp",
                            dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


def score(variants, categories, available):
    # The evaluator is frozen across both experiments. Cache by the field bytes.
    for category in categories:
        splits, references = protocol(category)
        nval = len(splits["validation"])
        paths = [r["image"] for split in ("validation", "test") for r in splits[split]]
        for variant in variants:
            condition = "shared_mask" if variant in MASKED_VARIANTS else "native"
            for seed in SEEDS:
                field = output_path(variant, category, seed)
                if available and not field.exists():
                    continue
                target = OUT / "rows" / f"{variant}_{category}_{seed}.json"
                field_hash = digest(field)
                if target.exists() and json.loads(target.read_text(encoding="utf8"))["field_sha256"] == field_hash:
                    continue
                with np.load(field, allow_pickle=False) as archive:
                    meta = json.loads(str(archive["meta"]))
                    expected = dict(variant=variant, category=category, seed=seed, refs=references[seed],
                                    nval=nval, condition=condition)
                    if any(meta[k] != v for k, v in expected.items()) or archive["paths"].tolist() != paths:
                        raise ValueError(f"Alignment failure in {field}")
                    grids = archive["grids"]
                    if grids.shape != (len(paths), meta["grid_size"], meta["grid_size"]):
                        raise ValueError(f"Grid shape disagrees with metadata in {field}")
                row = dict(**meta, ntest=len(splits["test"]), field_sha256=field_hash,
                           **evaluate_maps(grids[:nval], grids[nval:], splits["test"], DATA))
                atomic_text(target, json.dumps(row, indent=2, allow_nan=False))
                print("Scored", variant, category, seed, flush=True)


@lru_cache(maxsize=None)
def previous_row(encoder, category, seed, condition):
    """Validate the historical row and its exact source before using it in a pair."""
    row_file = PREVIOUS / "results/rows" / f"{encoder}_{category}_{seed}_{condition}.json"
    row = json.loads(row_file.read_text(encoding="utf8"))
    if (row["encoder"], row["category"], row["seed"], row["condition"]) != (encoder, category, seed, condition):
        raise ValueError(f"Misidentified previous result {row_file}")
    field = PREVIOUS / "fields" / encoder / f"{category}_{seed}.npz"
    if digest(field) != row["field_sha256"]:
        raise ValueError(f"Previous result no longer matches {field}")
    with np.load(field, allow_pickle=False) as archive:
        return row, json.loads(str(archive["meta"]))["refs"]


def paired_records(rows):
    pairs = []
    for row in rows:
        for encoder in ("qwen", "dino"):
            old, refs = previous_row(encoder, row["category"], row["seed"], row["condition"])
            if refs != row["refs"] or old["small_count"] != row["small_count"]:
                raise ValueError("Different reference pool or small-defect denominator in baseline")
            pair = {k: row[k] for k in ("stage", "variant", *KEYS, "nval", "ntest", "small_count")}
            pair["baseline"] = encoder
            for metric in METRICS:
                current, baseline = row[metric], old[metric]
                pair["candidate_" + metric] = current
                pair["baseline_" + metric] = baseline
                pair["delta_" + metric] = current - baseline if current is not None and baseline is not None else None
            pairs.append(pair)
    return pd.DataFrame(pairs)


def macro(frame, groups, measures):
    # Average seeds within each category, then weight categories equally.
    result = []
    for key, rows in frame.groupby(groups):
        categories = rows.groupby("category")
        entry = dict(zip(groups, key))
        entry.update(n_pairs=len(rows), n_categories=categories.ngroups,
                     n_unique_val=int(categories.nval.first().sum()), n_unique_test=int(categories.ntest.first().sum()),
                     n_unique_small=int(categories.small_count.first().sum()),
                     coverage="|".join(f"{cat}:" + ",".join(map(str, sorted(group.seed))) for cat, group in categories))
        entry.update(categories[measures].mean().mean().to_dict())
        result.append(entry)
    return pd.DataFrame(result)


def summarize():
    rows = []
    for path in sorted((OUT / "rows").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf8"))
        field = output_path(row["variant"], row["category"], row["seed"])
        if digest(field) != row["field_sha256"]:
            raise ValueError(f"Stale scoring row {path}; rerun scoring")
        row["stage"] = "post_hoc" if row["variant"] == FOLLOWUP else "prespecified"
        rows.append(row)
    if not rows:
        raise ValueError("No scoring rows available yet")
    frame = pd.DataFrame(rows).sort_values(["variant", "category", "seed"])
    if frame.duplicated(["variant", *KEYS]).any():
        raise ValueError("Duplicate variant, condition, category, seed")
    by_category = frame.groupby(["stage", "variant", "condition", "category"]).agg(
        n_pairs=("seed", "size"), seed_set=("seed", lambda s: ",".join(map(str, sorted(s)))),
        n_val=("nval", "first"), n_test=("ntest", "first"), n_small=("small_count", "first"),
        **{m:(m, "mean") for m in METRICS})
    pairs = paired_records(rows)
    measures = [p + m for p in ("candidate_", "baseline_", "delta_") for m in METRICS]
    tables = {"per_seed": frame, "by_category": by_category.reset_index(),
              "macro": macro(frame, ["stage", "variant", "condition"], METRICS),
              "paired_deltas": pairs,
              "paired_macro": macro(pairs, ["stage", "variant", "condition", "baseline"], measures)}
    for name, table in tables.items():
        atomic_text(OUT / (name + ".csv"), table.to_csv(index=False))
    print("Summarized", len(frame), "observations,", len(pairs), "paired comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--available", action="store_true", help="Score only fields already present.")
    parser.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=ALL_VARIANTS)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        score(args.variants, args.categories, args.available)
