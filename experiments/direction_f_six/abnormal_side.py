"""Replay three image gates with a common budget on both sides of the DINO threshold."""
import hashlib

import pandas as pd

from experiment import NEW, OLD, OUT, group_dirs, read
from compare import paired_counts
from review import parse
from summarize import tables


def main():
    results, assignments = [], []
    for category, seed, directory in group_dirs(OLD + NEW):
        group = read(directory / "queue.json")
        tau = group["image_thresholds"][1]
        frame = pd.read_csv(directory / "reviewed_images.csv")
        test = frame.loc[frame.split == "test"].copy()
        gray = test.loc[test.review_image]
        selections = {"both_sides": set(), "normal_side": set(), "abnormal_side": set()}
        for _, part in gray.groupby("review_pixel"):
            ranked = part.assign(
                distance=(part.score - tau).abs(),
                tie=part.id.map(lambda value: hashlib.sha256(value.encode()).hexdigest()),
            ).sort_values(["distance", "tie"])
            lower = ranked[ranked.base == 0]
            upper = ranked[ranked.base == 1]
            assert (lower.score <= tau).all() and (upper.score > tau).all()
            k = min(len(lower), len(upper))
            for name, pool in (("normal_side", lower), ("abnormal_side", upper), ("both_sides", ranked)):
                selections[name].update(pool.id.head(k))
        for row in gray.itertuples():
            reply = read(directory / "reviews" / (row.id + ".json"))
            if parse(reply["raw"], True)["decision"] != row.decision:
                raise ValueError(f"Decision mismatch at {directory.name}/{row.id}")
            assignments.append(dict(category=category, seed=seed, id=row.id, image=row.image,
                                    score=row.score, tau=tau, base=row.base, label=row.label, decision=row.decision,
                                    **{name: row.id in ids for name, ids in selections.items()}))
        assert len({len(ids) for ids in selections.values()}) == 1
        for name, ids in {"dino": set(), **selections}.items():
            counts = paired_counts(test, ids)
            results.append(dict(category=category, seed=seed, method=name, **counts))
    pairs = pd.DataFrame(results)
    tables(pairs, "matched_sides", ["fpr","fnr","risk"],
           ["test_images","reviewed","held","fp","fn","corrected","harmed"])
    pd.DataFrame(assignments).to_csv(OUT / "matched_sides_assignments.csv", index=False)
    summary = pd.read_csv(OUT / "matched_sides_summary.csv")
    print(summary.loc[summary.cohort == "all_six"].to_string(index=False))


if __name__ == "__main__":
    main()
