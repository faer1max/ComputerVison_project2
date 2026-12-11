"""Plot the three preselected 2-shot cases on a validation-calibrated color scale."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "qwen_spatial_bank"
ROOT = HERE.parents[1]
DATA = ROOT / "data/VisA"
sys.path.insert(0, str(OLD))
from metric_eval import image_score, to_map

VARIANTS = (
    ("DINOv2", OLD / "fields/dino"),
    ("Qwen 合并层", OLD / "fields/qwen"),
    ("Qwen 第 12 层", HERE / "fields/mid12"),
    ("第 12 层 · 库通道标准化", HERE / "fields/mid12_zscore"),
)
MARKER = "#4ef0e4"


def bracket(ax, mask):
    rows, cols = np.nonzero(mask)
    xlo, xhi = cols.min()-11, cols.max()+11
    ylo, yhi = rows.min()-11, rows.max()+11
    for x, dx in ((xlo, 1), (xhi, -1)):
        for y, dy in ((ylo, 1), (yhi, -1)):
            ax.plot([x+dx*8, x, x], [y, y, y+dy*8], color=MARKER, lw=0.84)


def calibrated_map(folder, sample, official):
    c, s, img = sample["category"], sample["seed"], sample["image"]
    with np.load(folder / f"{c}_{s}.npz", allow_pickle=False) as z:
        paths = z["paths"].tolist()
        grids = z["grids"]
        meta = json.loads(str(z["meta"]))
    nval = meta["nval"]
    assert all(official[p]["split"] == "train" and official[p]["label"] == "normal" for p in paths[:nval])
    where = paths.index(img)
    assert where >= nval and official[img]["label"] == "anomaly"
    v = [image_score(to_map(g, grid=g.shape[0]), 0.003) for g in grids[:nval]]
    tau = float(np.quantile(v, 0.95, method="higher"))
    field = to_map(grids[where], grid=grids.shape[1])
    ratio = image_score(field, 0.003)/tau
    if folder.parent.parent == OLD:
        source = OLD / "results/rows" / f"{folder.name}_{c}_{s}_native.json"
        recorded_tau = json.loads(source.read_text(encoding="utf8"))["image_threshold"]
        np.testing.assert_allclose(tau, recorded_tau, rtol=0, atol=1e-7)
    return field/tau, ratio, tau


def main():
    with (DATA / "split_csv/1cls.csv").open(encoding="utf-8-sig", newline="") as source:
        official = {r["image"]: r for r in csv.DictReader(source)}
    examples = json.loads((OLD / "results/example_images.json").read_text(encoding="utf8"))
    chinese_font = Path("C:/Windows/Fonts/msyh.ttc")
    if chinese_font.exists():
        font_manager.fontManager.addfont(str(chinese_font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=chinese_font).get_name()
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(3, 5, figsize=(13.8, 9.8))
    fig.subplots_adjust(left=.09, right=.99, top=.862, bottom=.112, wspace=.045, hspace=.19)
    fig.text(.09, .963, "同一小缺陷在四种特征库中的响应", fontsize=22, va="center", weight="bold")
    fig.text(.09, .918, "2-shot，种子 42，原生网格，无前景掩码。青色角标指向标注缺陷。整图分数取最高 0.3% 像素均值，阈值取正常验证分数的 95% 分位。",
             fontsize=11, va="center")
    labels = ["原图与缺陷轮廓"] + [v[0] for v in VARIANTS]
    for ax, label in zip(axs[0], labels):
        ax.set_title(label, fontsize=12, pad=7)

    norm = Normalize(vmin=0, vmax=2, clip=True)
    rows = []
    for row, sample in enumerate(examples):
        path = sample["image"]
        with Image.open(DATA / path) as src:
            image = src.convert("RGB").resize((448,448), Image.Resampling.BILINEAR)
        with Image.open(DATA / official[path]["mask"]) as src:
            mask = np.asarray(src.convert("L").resize((448,448), Image.Resampling.NEAREST)) > 0
        np.testing.assert_allclose(mask.mean(), sample["defect_fraction"], rtol=0, atol=1e-12)
        axs[row,0].imshow(image)
        axs[row,0].contour(mask, levels=[.5], colors=[MARKER], linewidths=.58)
        axs[row,0].set_ylabel(sample["category"], fontsize=12, labelpad=5)
        axs[row,0].set_xlabel(f"缺陷面积 {mask.mean():.3%}", fontsize=9)
        for col, (label, folder) in enumerate(VARIANTS, 1):
            field, ratio, tau = calibrated_map(folder, sample, official)
            ax = axs[row,col]
            ax.imshow(field, norm=norm, cmap="magma", interpolation="nearest")
            ax.set_xlabel(f"{ratio:.3f} × 阈值", fontsize=9)
            rows.append(dict(image=path, seed=sample["seed"], variant=folder.name,
                             image_threshold=tau, image_score_ratio=ratio))
        for ax in axs[row]:
            bracket(ax, mask)
            ax.set_xlim(-.5,447.5)
            ax.set_ylim(447.5,-.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    cax = fig.add_axes([.325,.064,.45,.014])
    bar = fig.colorbar(ScalarMappable(norm=norm,cmap="magma"), cax=cax,
                       orientation="horizontal", ticks=[0,.5,1,1.5,2], extend="max")
    bar.ax.tick_params(length=3, labelsize=8)
    bar.set_label("局部异常分数 ÷ 正常验证集的图像阈值", fontsize=10, labelpad=2)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "small_defect_heatmaps.png", dpi=165, facecolor="white")
    plt.close(fig)
    with (out / "heatmap_scores.csv").open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
