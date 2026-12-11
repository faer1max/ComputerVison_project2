"""Display paired 2-shot distance maps on cases selected by GT area alone."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from metric_eval import to_map
from run_bank import DATA, HERE, field_path, protocol, shared_rgb


def main():
    cases = ("capsules","cashew","pipe_fryum")
    fig, axs = plt.subplots(len(cases),3,figsize=(8.5,8.4),layout="constrained")
    out = HERE/"results"
    examples = []
    for row, category in enumerate(cases):
        splits, _ = protocol(category)
        small = []
        for rec in splits["test"]:
            if rec["label"] != "anomaly":
                continue
            with Image.open(DATA/rec["mask"]) as im:
                mask = np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST)) > 0
            area = mask.mean()
            if 0 < area < 0.002:
                small.append((area,rec["image"],mask))
        area, path, mask = sorted(small,key=lambda v: (v[0],v[1]))[len(small)//2]
        examples.append(dict(category=category,image=path,defect_fraction=float(area),seed=42))
        axs[row,0].imshow(shared_rgb(DATA/path))
        axs[row,0].contour(mask.astype(float),levels=[0.5],colors=["#00ffb6"],linewidths=1.0)
        axs[row,0].set_ylabel(category,fontsize=11)
        for col,name in enumerate(("dino","qwen"),1):
            with np.load(field_path(name,category,42)) as z:
                grid = z["grids"][z["paths"].tolist().index(path)]
            record = json.loads((out/"rows"/f"{name}_{category}_42_native.json").read_text(encoding="utf8"))
            field = to_map(grid,grid=grid.shape[0])
            heat = axs[row,col].imshow(field/record["image_threshold"],cmap="magma",vmin=0,vmax=2)
        for ax in axs[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,label in zip(axs[0],("Image + defect outline","DINOv2","Qwen vision tower")):
        ax.set_title(label)
    fig.colorbar(heat,ax=axs[:,1:].ravel().tolist(),orientation="horizontal",shrink=.8,
                 label="Local anomaly score / normal-validation image threshold")
    fig.savefig(out/"small_defects.png",dpi=145)
    plt.close(fig)
    (out/"example_images.json").write_text(json.dumps(examples,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
