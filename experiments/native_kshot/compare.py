"""Pair official Part 2 scores with the locked D8 evaluation and draw the shot curves."""
import argparse
import json
import sys
from contextlib import nullcontext
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/cross_category_study"))
from dino_real_metrics import mask_for, ranking_metrics

OUT = ROOT / "outputs/part3/native_kshot"
HISTORY = ROOT / "outputs/course448/part2/full/dino"
CATS = ("capsules", "fryum", "pipe_fryum")
SEEDS = (42, 43, 44)
KS = (1, 2, 4, 8)
METRICS = ("image_auc", "pixel_auc", "pixel_ap", "small_image_auc", "small_pixel_ap", "small_recall", "fpr")


def originals():
    rows = []
    for cat in CATS:
        for seed in SEEDS:
            for k in KS:
                path = HISTORY / f"seed_{seed}/shot_{k}" / cat
                m = json.loads((path/"metrics.json").read_text())
                tests = pd.read_csv(path/"test/predictions.csv")
                normals = tests.label.eq("normal")
                small_ap = {}
                for i, row in tests[~normals].iterrows():
                    gt = mask_for(row["mask"])
                    if 0 < gt.mean() <= .01:
                        heat = np.load(path/"test/maps"/f"{i:04d}.npy").reshape(gt.shape)
                        small_ap[i] = ranking_metrics(heat[gt], np.sort(heat[~gt]))[1]
                subset = tests[normals | tests.index.isin(small_ap)]
                rows.append(dict(category=cat, seed=seed, k=k, method="Part 2",
                                 image_auc=m["image_auroc"], pixel_auc=m["pixel_auroc"], pixel_ap=m["pixel_ap"],
                                 small_image_auc=roc_auc_score(subset.label.eq("anomaly"), subset.score),
                                 small_recall=(tests.loc[list(small_ap), "score"] > m["image_threshold"]).mean(),
                                 small_pixel_ap=np.mean(list(small_ap.values())), fpr=m["test_fpr"]))
    pd.DataFrame(rows).to_csv(OUT/"original.csv",index=False)


def comparison():
    rows = []
    archive_path = OUT / "results.tar.gz"
    with (tarfile.open(archive_path) if archive_path.is_file() else nullcontext()) as archive:
        for cat in CATS:
            for seed in SEEDS:
                for k in KS:
                    path = HISTORY / f"seed_{seed}/shot_{k}" / cat
                    name = f"{cat}/seed-{seed}-k{k}.json"
                    if archive is None:
                        result = json.loads((OUT / name).read_text(encoding="utf-8"))
                    else:
                        result = json.load(archive.extractfile(name))
                    assert (result["category"], result["seed"], result["k"]) == (cat, seed, k)
                    assert result["references"] == json.loads((path/"run.json").read_text())["references"]
                    for part, data in (("test","images"),("validation","calibration")):
                        old = pd.read_csv(path/part/"predictions.csv")
                        new = pd.DataFrame(result[data])
                        assert new.image.is_unique and set(new.image) == set(old.image)
                        if part == "test":
                            assert new.set_index("image").label.sort_index().equals(old.set_index("image").label.sort_index())
                    rows.append(dict(category=cat, seed=seed, k=k, method="D8",
                                     **{col:result["metrics"][col] for col in METRICS}))
    details = pd.concat([pd.read_csv(OUT/"original.csv"), pd.DataFrame(rows)], ignore_index=True)
    assert len(details)==72 and not details.duplicated(["k","seed","category","method"]).any()
    details.to_csv(OUT/"per_reference.csv",index=False)
    by_cat = details.groupby(["method","k","category"])[list(METRICS)].mean()
    by_cat.to_csv(OUT/"per_category.csv")
    macro = by_cat.groupby(["method","k"]).mean()
    macro.to_csv(OUT/"macro.csv")
    return macro


def plot(macro):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    labels = {"image_auc":"Image AUROC", "pixel_auc":"Pixel AUROC",
              "pixel_ap":"Pixel AP", "small_pixel_ap":"Small-defect pixel AP"}
    for ax, (metric, label) in zip(axes.flat, labels.items()):
        for method, name, color, marker in (("Part 2","Original DINOv2 (Part 2)","#536b8a","s"),
                                            ("D8","D8, native image + squared distance","#ae4927","o")):
            y = 100*macro.loc[method,metric]
            if method == "D8" and len(y) < len(KS):
                name = "D8 (K=2 measured; other K pending)"
            ax.plot([KS.index(k) for k in y.index], y, marker=marker, color=color, linewidth=2, label=name)
        ax.set(xticks=range(4), xticklabels=KS, xlabel="Normal reference images (K)", ylabel=f"{label} (%)")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[0,0].legend(fontsize=8, frameon=False)
    fig.suptitle("DINOv2 few-shot comparison  |  3 held-out products, 3 reference seeds", fontsize=13)
    fig.savefig(OUT/"kshot_comparison.png", dpi=200)
    fig.savefig(OUT/"kshot_comparison.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--available", action="store_true")
    args = parser.parse_args()
    if args.baseline_only or not (OUT/"original.csv").exists():
        originals()
    if args.available and not (OUT/"results.tar.gz").exists():
        previous = pd.read_csv(ROOT/"outputs/part3/native_d8_continuation/target/per_reference.csv")
        current = previous[previous.arm == "A"].assign(method="D8", k=2)
        partial = pd.concat([pd.read_csv(OUT/"original.csv"), current], ignore_index=True)
        macro = partial.groupby(["method","k"])[list(METRICS)].mean()
        plot(macro)
    elif not args.baseline_only:
        result = comparison()
        plot(result)
        print((result*100).round(3).to_string())
