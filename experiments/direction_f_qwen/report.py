"""Aggregate completed paired runs and draw the first-stage risk–coverage curve."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

from prepare import CROP, DATA, OUT, SIZE, candidate, groups, heatmap, quant
from review import rgb


def illustrate_miss(group, row):
    view = rgb(row["image"])
    with Image.open(DATA/row["mask"]) as src:
        truth = np.asarray(src.convert("L").resize((SIZE,SIZE),Image.Resampling.NEAREST))>0
    x,y = row["x"],row["y"]
    fig,axes = plt.subplots(1,3,figsize=(9.5,3.6),layout="constrained")
    axes[0].imshow(view)
    axes[0].add_patch(Rectangle((x,y),CROP,CROP,fill=False,color="cyan",lw=1.4))
    axes[0].set_title("Query and suggested crop")
    axes[1].imshow(view.crop((x,y,x+CROP,y+CROP)),interpolation="nearest")
    axes[1].set_title("Crop before grid overlay")
    axes[2].imshow(view)
    if truth.any() and not truth.all():
        axes[2].contour(truth,levels=[.5],colors=["red"],linewidths=1.3)
    axes[2].set_title("Ground truth (evaluation)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{group['category']} · seed {group['seed']} · {row['id']}   |   baseline defect → Qwen normal")
    fig.savefig(OUT/"first_new_miss.png",dpi=180)
    plt.close(fig)


def pixel_curve(directory, group):
    low,tau,high = group["pixel_thresholds"]
    validation = [r["gray_count"] for r in group["items"] if r["split"]=="validation"]
    levels = [1.0,.975,.95,.90,.75,.50]
    cut = np.r_[np.inf,quant(validation,levels)]
    held = np.zeros(len(cut),dtype=np.int64)
    held_errors = held.copy()
    tested = errors = 0
    for row in group["items"]:
        if row["split"]!="test":
            continue
        f = heatmap(row["dino_map"])
        gt = np.zeros(f.shape,dtype=bool)
        if row["mask"]:
            with Image.open(DATA/row["mask"]) as src:
                gt = np.asarray(src.convert("L").resize((SIZE,SIZE),Image.Resampling.NEAREST))>0
        wrong = (f>tau)!=gt
        errors += wrong.sum()
        tested += f.size
        x,y,n = candidate(f,low,high)
        window = np.s_[y:y+CROP,x:x+CROP]
        band = (f[window]>=low)&(f[window]<=high)
        held += (n>cut)*n
        held_errors += (n>cut)*np.sum(wrong[window]&band)
    curve = pd.DataFrame(dict(window_quantile=[None]+levels,coverage=1-held/tested,
                              risk=(errors-held_errors)/(tested-held),held=held))
    curve.to_csv(directory/"pixel_risk_coverage.csv",index=False)
    return curve


def main():
    summaries = []
    curves = []
    pixel_curves = []
    plotted_miss = False
    for directory in groups():
        for name in ("offline","reviewed"):
            cfg = json.loads((directory/(name+"_metrics.json")).read_text(encoding="utf8"))
            summaries.append(dict(method=name, **pd.json_normalize(cfg).to_dict("records")[0]))
        curve = pd.read_csv(directory/"risk_coverage.csv")
        curve["category"] = cfg["category"]
        curve["width_index"] = np.arange(len(curve))
        curves.append(curve)
        # Verify the report against the per-image decisions and the saved sparse pixel edits.
        group = json.loads((directory/"queue.json").read_text(encoding="utf8"))
        pc = pixel_curve(directory,group)
        pc["category"] = cfg["category"]
        pc["width_index"] = np.arange(len(pc))
        pixel_curves.append(pc)
        offline = json.loads((directory/"offline_metrics.json").read_text(encoding="utf8"))
        assert abs(pc.loc[3,"risk"]-offline["pixel"]["accepted_pixel_risk"])<1e-10
        assert abs(pc.loc[3,"coverage"]-offline["pixel"]["pixel_coverage"])<1e-10
        frame = pd.read_csv(directory/"reviewed_images.csv").query("split == 'test'")
        tau = group["image_thresholds"][1]
        pred = frame.final_score.gt(tau)
        truth = frame.label.eq(1)
        assert int(sum(pred & ~truth)) == cfg["image"]["direct_review"]["fp"]
        assert int(sum(~pred & truth)) == cfg["image"]["direct_review"]["fn"]
        misses = frame[truth & ~pred & frame.base.eq(1) & frame.decision.eq("normal")]
        if not plotted_miss and not misses.empty:
            first = misses.iloc[0]["id"]
            illustrate_miss(group,next(row for row in group["items"] if row["id"]==first))
            plotted_miss = True
        pixel_tau = group["pixel_thresholds"][1]
        corrected = harmed = 0
        for row in group["items"]:
            if row["split"] != "test" or not row["review_pixel"]:
                continue
            path = directory/"pixel_edits"/(row["id"]+".npz")
            if not path.exists():
                continue
            with np.load(path) as edits:
                ids = edits["indices"]
                new = edits["values"] > pixel_tau
                assert str(edits["source_map"]) == row["dino_map"]
            old = heatmap(row["dino_map"]).ravel()[ids] > pixel_tau
            assert np.all(old != new)
            target = np.zeros(len(ids),bool)
            if row["mask"]:
                with Image.open(DATA/row["mask"]) as src:
                    target = np.asarray(src.convert("L").resize((448,448),Image.Resampling.NEAREST)).ravel()[ids]>0
            corrected += int(sum(new == target))
            harmed += int(sum(new != target))
        assert (corrected,harmed)==(cfg["pixel"]["pixel_corrected"],cfg["pixel"]["pixel_harmed"])
    metrics = pd.DataFrame(summaries)
    cols = ["image.retained_coverage","image.retained_risk","image.direct_review.fpr",
            "image.direct_review.fnr","image.validation_calibrated.fpr","image.validation_calibrated.fnr",
            "image.direct_review.auroc","image.direct_review.fnr_at_test_fpr_le_05",
            "pixel.pixel_ap","pixel.pixel_auroc","pixel.aupro","pixel.dice","pixel.iou","pixel.pixel_fpr",
            "pixel.pixel_fnr","pixel.pixel_coverage","pixel.accepted_pixel_risk"]
    category = metrics.groupby(["method","category"])[cols].mean()
    category.to_csv(OUT/"per_category.csv")
    category.groupby(level="method").mean().to_csv(OUT/"macro.csv")
    fig,axes = plt.subplots(1,2,figsize=(10.4,4.2),layout="constrained")
    for ax, frames, units in zip(axes,[curves,pixel_curves],["images","pixels"]):
        for cat, subset in pd.concat(frames).groupby("category"):
            means=subset.groupby("width_index")[["coverage","risk"]].mean().sort_values("coverage")
            line, = ax.plot(100*means.coverage,100*means.risk,"o-",label=cat)
            point=means.loc[3]
            ax.scatter(100*point.coverage,100*point.risk,marker="s",s=72,facecolors="none",
                       edgecolors=line.get_color())
        ax.set(xlabel=f"Test {units} decided before Qwen review (%)",
               ylabel=f"Error among decided {units} (%)",title=units.capitalize())
        ax.legend()
        ax.ticklabel_format(axis="x",style="plain",useOffset=False)
        ax.grid(alpha=.2)
    fig.savefig(OUT/"risk_coverage.png",dpi=180)
    plt.close(fig)
    print(category.round(4).to_string())


if __name__ == "__main__":
    main()
