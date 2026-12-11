"""Can the tail width be chosen without touching the evaluated category's labels?

Leave-one-category-out selection. For each held-out category c the tail mass f is chosen
on the other five categories only, then applied to c. The reported gain is therefore an
out-of-fold estimate and cannot be an artefact of reading the six-category macro average.

Three pre-registered selection criteria are compared, so the conclusion does not rest on
one of them:
  mean     maximise the mean AUROC over the five training categories
  maximin  maximise the worst training category's AUROC
  recall   maximise the mean recall at the validation-calibrated threshold over the five

The candidate set is restricted to the tail family in m448 (topk and geo, six masses), the
family the claim is about.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MASSES = ["0.03%", "0.1%", "0.3%", "1%", "3%", "10%"]
BASE = "topk1%"


def main() -> None:
    frame = pd.read_csv(HERE / "agg_simple_image.csv")
    frame = frame[(frame.space == "m448") & frame.stat.str.match(r"^(topk|geo)")]
    candidates = [f"{edge}{mass}" for edge in ("topk", "geo") for mass in MASSES]
    frame = frame[frame.stat.isin(candidates)]
    table = frame.pivot_table(index=["shot", "category", "seed"], columns="stat", values="auroc")
    recall = frame.pivot_table(index=["shot", "category", "seed"], columns="stat", values="recall")
    categories = sorted(frame.category.unique())

    rows = []
    for shot in sorted(frame.shot.unique()):
        for criterion in ("mean", "maximin", "recall"):
            picks, gains, oracle = [], [], []
            for held in categories:
                train = [c for c in categories if c != held]
                source = recall if criterion == "recall" else table
                scores = {}
                for name in candidates:
                    values = source.loc[(shot, train, slice(None)), name].groupby(level=1).mean()
                    scores[name] = values.min() if criterion == "maximin" else values.mean()
                chosen = max(scores, key=scores.get)
                picks.append(chosen)
                value = table.loc[(shot, held, slice(None)), chosen].mean()
                base = table.loc[(shot, held, slice(None)), BASE].mean()
                gains.append(value - base)
                best = table.loc[(shot, held, slice(None)), candidates].mean().max()
                oracle.append(best - base)
                rows.append({"shot": shot, "criterion": criterion, "held_out": held,
                             "chosen": chosen, "auroc": value, "auroc_base": base,
                             "gain": value - base, "oracle_gain": best - base})
            summary = {"shot": shot, "criterion": criterion, "held_out": "MACRO",
                       "chosen": f"{picks.count('topk0.3%') + picks.count('geo0.3%')}/6 at 0.3%",
                       "auroc": float(np.mean([r["auroc"] for r in rows[-6:]])),
                       "auroc_base": float(np.mean([r["auroc_base"] for r in rows[-6:]])),
                       "gain": float(np.mean(gains)), "oracle_gain": float(np.mean(oracle))}
            rows.append(summary)
    table_out = pd.DataFrame(rows)
    target = HERE / "agg_locv.csv"
    table_out.to_csv(target, index=False)
    for shot in sorted(table_out.shot.unique()):
        print(f"\n== k={shot} ==")
        sub = table_out[table_out.shot == shot]
        for criterion in ("mean", "maximin", "recall"):
            part = sub[sub.criterion == criterion]
            macro = part[part.held_out == "MACRO"].iloc[0]
            folds = part[part.held_out != "MACRO"]
            print(f"{criterion:8s} macro: base {macro.auroc_base:.4f} -> {macro.auroc:.4f} "
                  f"({macro.gain:+.4f}), oracle {macro.oracle_gain:+.4f}")
            print("         picks: " + ", ".join(f"{r.held_out}={r.chosen}({r.gain:+.3f})"
                                                 for r in folds.itertuples()))
    print("\nwrite", target)


if __name__ == "__main__":
    main()
