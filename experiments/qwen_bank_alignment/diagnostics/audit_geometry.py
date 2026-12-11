"""Post-hoc geometry checks on frozen distance fields. Requires NumPy, OpenCV and the existing metrics."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "experiments/qwen_spatial_bank"
DATA = ROOT / "data/VisA"
MASKS = ROOT / "part3/direction_a/harvest/dino/dist"
sys.path.insert(0, str(SOURCE))
from metric_eval import evaluate_maps


def to_14(grids):
    return np.stack([cv2.resize(g.astype(np.float32), (14, 14), interpolation=cv2.INTER_AREA) for g in grids])


def mask_fractions(rows):
    """Fraction of each 32x32-pixel cell covered by the nearest-resized official defect mask."""
    result = np.zeros((len(rows), 14, 14), dtype=np.float32)
    for i, row in enumerate(rows):
        if row["label"] == "anomaly":
            with Image.open(DATA / row["mask"]) as original:
                mask = np.asarray(original.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
            result[i] = mask.reshape(14, 32, 14, 32).mean(axis=(1, 3))
    return result


def constant_cell_ap(scores, fractions):
    """Exact pixel AP if each 14-grid score is constant across its 32x32 cell."""
    scores = scores.ravel()
    order = np.argsort(scores, kind="stable")[::-1]
    sorted_scores = scores[order]
    true_positive = np.cumsum(fractions.ravel()[order], dtype=np.float64)
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(order) - 1]
    true_positive = true_positive[ends]
    precision = true_positive / (ends + 1)
    return float(np.sum(np.diff(np.r_[0, true_positive]) * precision) / true_positive[-1])


def transforms(grids):
    yield "identity", grids
    yield "vertical", grids[:, ::-1, :]
    yield "horizontal", grids[:, :, ::-1]
    yield "rot180", grids[:, ::-1, ::-1]
    yield "transpose", grids.transpose(0, 2, 1)
    yield "rot90", np.rot90(grids, 1, axes=(1, 2))
    yield "rot270", np.rot90(grids, 3, axes=(1, 2))
    yield "anti_transpose", grids[:, ::-1, ::-1].transpose(0, 2, 1)


def foreground_rates(grids, masks, subset):
    peak = grids[subset].reshape(-1, 196).argmax(axis=1)
    foreground = masks[subset].reshape(-1, 196)
    inside = foreground[np.arange(len(peak)), peak]
    border = np.isin(peak // 14, (0, 13)) | np.isin(peak % 14, (0, 13))
    return dict(n=len(peak), peak_inside_fg=inside.mean(), peak_border=border.mean(),
                fg_share=foreground.mean())


def main():
    visa = pd.read_csv(DATA / "split_csv/1cls.csv").fillna("").set_index("image", drop=False)
    geometry, peaks, resolution = [], [], []
    for q_path in sorted((SOURCE / "fields/qwen").glob("*.npz")):
        with np.load(q_path) as q, np.load(SOURCE / "fields/dino" / q_path.name) as d:
            assert np.array_equal(d["paths"], q["paths"])
            meta = json.loads(str(q["meta"]))
            nval, seed, cat = meta["nval"], meta["seed"], meta["category"]
            rows = visa.loc[q["paths"][nval:]].to_dict("records")
            anomaly = np.array([r["label"] == "anomaly" for r in rows])
            fractions = mask_fractions(rows)
            fields = {"qwen": q["grids"], "dino": to_14(d["grids"])}
            split_masks = []
            for split in ("validation", "test"):
                with np.load(MASKS / cat / f"seed_{seed}/shot_2" / f"{split}.npz") as archive:
                    split_masks.append(to_14(archive["mask"].reshape(-1, 32, 32)) >= 0.5)
            masks = np.concatenate(split_masks)
            for model, grids in fields.items():
                test = grids[nval:]
                for name, transformed in transforms(test):
                    geometry.append(dict(category=cat, seed=seed, model=model, transform=name,
                                         cell_pixel_ap=constant_cell_ap(transformed, fractions)))
                for name, subset in (("valnorm", np.arange(nval)), ("norm", nval + np.flatnonzero(~anomaly)),
                                     ("defect", nval + np.flatnonzero(anomaly))):
                    peaks.append(dict(category=cat, seed=seed, model=model, subset=name,
                                      **foreground_rates(grids, masks, subset)))
            # Apply only post-retrieval downsampling; all DINO descriptors and neighbours stay fixed.
            values = evaluate_maps(fields["dino"][:nval], fields["dino"][nval:], rows, DATA)
            resolution.append(dict(category=cat, seed=seed, model="dino_downsampled_distance", **values))
            print(cat, seed, flush=True)
    assert len(resolution) == 18
    compounds = pd.DataFrame(resolution)
    base = pd.read_csv(SOURCE / "results/per_seed.csv").query('condition=="native"')
    cols = ["category", "seed", "model", "image_auroc", "image_ap", "test_fpr", "recall",
            "small_recall", "pixel_auroc", "pixel_ap", "aupro"]
    all_models = pd.concat([compounds[cols], base.rename(columns={"encoder": "model"})[cols]], ignore_index=True)
    geom_df, peak_df = pd.DataFrame(geometry), pd.DataFrame(peaks)
    geom_df.to_csv(HERE / "orientation.csv", index=False)
    peak_df.to_csv(HERE / "peaks.csv", index=False)
    all_models.to_csv(HERE / "resolution.csv", index=False)
    geom_df.groupby(["model", "transform"]).cell_pixel_ap.mean().to_csv(HERE / "orientation_macro.csv")
    peak_df.groupby(["model", "subset"])[["peak_inside_fg", "peak_border", "fg_share"]].mean().to_csv(HERE / "peaks_macro.csv")
    all_models.groupby("model")[cols[3:]].mean().to_csv(HERE / "resolution_macro.csv")


if __name__ == "__main__":
    main()
