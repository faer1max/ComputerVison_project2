"""Forward-evaluate the published, source-selected cross-product checkpoints."""
import argparse
import csv
import hashlib
from pathlib import Path

from run_dino_real import (ARMS, GROUPS, REF_SEEDS, ROOT, FrozenCache, cv2, datasets,
                           final_eval, limit_data_for_smoke, new_encoder, torch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True,
                        help="The downloaded dino_real_4060 directory containing CHECKPOINTS.csv.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=["D0", *sorted(ARMS)], default=["D8"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=(101, 102, 103), default=[102])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    checkpoint_root = args.checkpoints.resolve()
    with (checkpoint_root / "CHECKPOINTS.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    archived = ROOT / "results/part3/dino_real_4060/target_per_category.csv"
    with archived.open(encoding="utf-8", newline="") as stream:
        fractions = {row["source_group"]: float(row["top_fraction"]) for row in csv.DictReader(stream)}
    checkpoints = {}
    for group in GROUPS:
        for arm in args.arms:
            if arm == "D0":
                checkpoints[group, arm, None] = None
                continue
            for seed in args.seeds:
                matches = [row for row in manifest if row["source_fold"] == group and row["arm"] == arm
                           and int(row["seed"]) == seed and row["source_selected"] == "True"]
                if len(matches) != 1:
                    raise ValueError(f"Expected one source-selected checkpoint for {group}/{arm}-{seed}")
                row = matches[0]
                checkpoint = (checkpoint_root / row["file"]).resolve()
                if not checkpoint.is_relative_to(checkpoint_root):
                    raise ValueError(f"Invalid checkpoint manifest path {checkpoint}")
                with checkpoint.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                        raise ValueError(f"Checkpoint checksum differs: {checkpoint}")
                checkpoints[group, arm, seed] = checkpoint
    data = datasets()
    output = args.output.resolve() / ("smoke" if args.smoke else "full")
    if args.smoke:
        limit_data_for_smoke(data)
    cache = FrozenCache(output / "frozen_features")
    teacher = new_encoder()
    for sets in data.values():
        cache.fill(teacher, [*sets["test"].image, *sets["calibration"].image])
        seeds = REF_SEEDS[:1] if args.smoke else REF_SEEDS
        cache.fill(teacher, [image for seed in seeds for image in sets["refs"][seed]], rotations=True)
    del teacher
    for (group, arm, seed), checkpoint in checkpoints.items():
        final_eval(cache, data, group, arm, seed, None, output / "target", fractions[group],
                   args.smoke, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
