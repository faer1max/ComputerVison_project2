"""First-stage risk versus coverage at prespecified image and pixel abstention settings."""
import numpy as np
import pandas as pd

from experiment import NEW, OLD, OUT, group_dirs, read
from report import pixel_curve
from summarize import COHORTS
import matplotlib.pyplot as plt


def main():
    frames = []
    for category, seed, directory in group_dirs(OLD + NEW):
        destination = OUT / "curves" / directory.name
        destination.mkdir(parents=True, exist_ok=True)
        group = read(directory / "queue.json")
        metrics = read(directory / "offline_metrics.json")
        pixels = pixel_curve(destination, group)
        assert np.isclose(pixels.loc[3,"risk"], metrics["pixel"]["accepted_pixel_risk"])
        images = pd.read_csv(directory / "risk_coverage.csv")
        assert np.isclose(images.loc[3,"coverage"],metrics["image"]["retained_coverage"])
        for level, data in (("image",images),("pixel",pixels)):
            frames.append(data.assign(category=category,seed=seed,level=level,setting=range(len(data))))
    full = pd.concat(frames,ignore_index=True)
    full.to_csv(OUT / "risk_coverage_per_seed.csv",index=False)
    means = full.groupby(["level","category","setting"])[["coverage","risk"]].mean().reset_index()
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for level,ax in zip(("image","pixel"),axes):
        for name,categories in COHORTS.items():
            subset=means[(means.level==level) & means.category.isin(categories)]
            points=subset.groupby("setting")[["coverage","risk"]].mean()
            line,=ax.plot(100*points.coverage,100*points.risk,"o-",label=name.replace("_"," "))
            used=points.loc[3]
            ax.scatter(100*used.coverage,100*used.risk,s=76,marker="s",facecolors="none",edgecolors=line.get_color())
        ax.set(xlabel="First-stage coverage (%)",ylabel="Error among retained predictions (%)",
               title=f"{level.capitalize()} level")
        ax.ticklabel_format(axis="x",style="plain",useOffset=False)
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(OUT / "risk_coverage.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
