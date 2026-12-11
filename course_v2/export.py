"""Verify the complete course grid and export compact results and visuals."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

from evaluate import check_queries, write_csv
from forward import common, evaluation_rows
from protocol import SEEDS, SHOTS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def small_defect_rows(folder, test, category, seed, shot, method, metrics, small):
    with (folder / f"{method}_{seed}_{shot}_scores.csv").open(encoding="utf-8", newline="") as stream:
        queries = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    if [row["image"] for row in queries] != test.image.tolist():
        raise ValueError("Test scores have different filenames/order")
    normal = test.label.eq("normal").to_numpy()
    subset = normal | small
    for row in metrics:
        scores = np.array([float(query[row["method"]]) for query in queries])
        yield {
            "category": category, "seed": seed, "shot": shot, "method": row["method"],
            "small_defect_images": int(small.sum()), "normal_images": int(normal.sum()),
            "image_auroc": roc_auc_score(small[subset], scores[subset]),
            "recall_at_q95": float((scores[small] > row["image_q95"]).mean()),
        }


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    results = []
    for identity, members in sorted(groups.items()):
        item = dict(zip(keys, identity))
        for metric in ("image_auroc", "pixel_auroc", "test_fpr", "test_recall"):
            values = [member[metric] for member in members]
            item[f"{metric}_mean"] = statistics.mean(values)
            item[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
        results.append(item)
    return results


def case_panel(inputs, destination):
    cases = [
        ("candle", "template", 1, True),
        ("capsules", "template", 1, False),
        ("chewinggum", "template", 1, True),
        ("capsules", "dino", 1, True),
        ("fryum", "dino", 2, True),
    ]
    size, gap = 240, 12
    panel = Image.new("RGB", (gap + (size + gap) * len(cases), 80 + (size + gap) * 3), "#f4f5f7")
    draw = ImageDraw.Draw(panel)
    title = ImageFont.load_default(size=20)
    text = ImageFont.load_default(size=15)
    records = []
    for index, (category, method, shot, anomaly) in enumerate(cases):
        stem = f"{method}_0_{shot}"
        folder = inputs / category
        result = read(folder / f"{stem}.json")["metrics"][0]
        _, _, test = evaluation_rows(category, False)
        with np.load(folder / f"{stem}_cases.npz") as stored:
            query = int(stored["indices"][int(anomaly)])
            heatmap = stored["heatmaps"][int(anomaly)]
        row = test.iloc[query]
        with (folder / f"{stem}_scores.csv").open(encoding="utf-8") as handle:
            score = float(next(item for item in csv.DictReader(handle)
                               if item["split"] == "test" and item["image"] == row.image)[method])
        cutoff = result["image_q95"]
        decision = "NG" if score > cutoff else "OK"
        reason = {("normal", "NG"): "False alarm", ("anomaly", "OK"): "Miss"}.get(
            (row.label, decision), "Closest to threshold")
        ground_truth = common.load_mask(row.mask_path) * 255
        input_image = common.load_rgb_image(row.image_path)
        defect_area = np.argwhere(ground_truth > 0)
        focus = None
        if len(defect_area) and len(defect_area) <= ground_truth.size * .01:
            cy, cx = np.rint(defect_area.mean(axis=0)).astype(int)
            left = int(np.clip(cx - 32, 0, 384))
            top = int(np.clip(cy - 32, 0, 384))
            focus = (left, top, left + 64, top + 64)
        intensity = np.clip(heatmap / max(result["pixel_q99"] * 2, 1e-8), 0, 1)
        colors = cv2.applyColorMap((intensity * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
        records.append({
            "category": category, "method": method, "seed": 0, "shot": shot,
            "image": row.image, "label": row.label, "score": score, "image_q95": cutoff,
            "decision": decision, "case": reason,
        })
        x = gap + index * (size + gap)
        draw.text((x, 5), f"{category} | {method}", font=title, fill="#152335")
        draw.text((x, 32), f"{shot}-shot | {reason} | {Path(row.image).name}", font=text, fill="#243d5a")
        draw.text((x, 54), f"{score:.4f} vs Q95 {cutoff:.4f} | {decision}", font=text, fill="#243d5a")
        for y, array, label in zip(range(3), (input_image, ground_truth, colors),
                                   ("Input", "Ground truth", "Anomaly heatmap")):
            top = 76 + y * (size + gap)
            image = Image.fromarray(array)
            panel.paste(image.resize((size, size), Image.Resampling.NEAREST), (x, top))
            if focus is not None:
                left, start, right, bottom = [round(edge * size / 448) for edge in focus]
                draw.rectangle((x + left, top + start, x + right, top + bottom), outline="#45d9ed", width=2)
                inset_x, inset_y = x + size - 74, top + size - 74
                panel.paste(image.crop(focus).resize((70, 70), Image.Resampling.NEAREST), (inset_x, inset_y))
                draw.rectangle((inset_x, inset_y, inset_x + 69, inset_y + 69), outline="#45d9ed", width=2)
            draw.rectangle((x, top + size - 23, x + 132, top + size), fill="#111b2b")
            draw.text((x + 6, top + size - 19), label, font=text, fill="white")
    panel.save(destination / "five_difficult_cases.png")
    write_csv(destination / "five_difficult_cases.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Evaluation output root")
    parser.add_argument("--results", type=Path, required=True, help="Compact export directory")
    args = parser.parse_args()
    inputs = args.output.resolve() / "full"
    args.results.mkdir(parents=True, exist_ok=True)
    all_rows, refs, calibration_rows, encoder, retrieval, clip_only, small_defects = [], [], [], [], [], [], []
    for category in common.REQUIRED_CATEGORIES:
        folder = inputs / category
        calibration, banks, test = evaluation_rows(category, False)
        area = np.array([common.load_mask(mask).mean() for mask in test.mask_path])
        small = (area > 0) & (area <= .01)
        calibration_rows.extend({"category": category, "image": image} for image in calibration.image)
        for model in ("dino", "clip"):
            with np.load(folder / f"{model}.npz") as data:
                check_queries(data, [*calibration.image, *test.image])
                encoder.append(json.loads(str(data["timing"])))
                if model == "clip":
                    clip_only.append({
                        "category": category,
                        "test_images": len(test),
                        "image_auroc": roc_auc_score(test.label.eq("anomaly"),
                                                     data["scores"][len(calibration):]),
                    })
        retrieval.extend(read(folder / "retrieval.json"))
        for seed in SEEDS:
            for shot in SHOTS:
                chosen = banks[seed].image.iloc[:shot].tolist()
                refs.extend({"category": category, "seed": seed, "shot": shot, "rank": rank,
                             "image": image} for rank, image in enumerate(chosen, 1))
                for method in ("template", "dino"):
                    block = read(folder / f"{method}_{seed}_{shot}.json")
                    identity = (block["category"], block["seed"], block["shot"])
                    if (identity != (category, seed, shot) or block["references"] != chosen
                            or block["calibration"] != calibration.image.tolist()
                            or block["test_images"] != len(test)):
                        raise ValueError(f"Mismatched protocol for {category}, {seed}, {shot}, {method}")
                    all_rows.extend({"category": category, "seed": seed, "shot": shot, **row}
                                    for row in block["metrics"])
                    small_defects.extend(small_defect_rows(folder, test, category, seed, shot,
                                                           method, block["metrics"], small))
    if len(all_rows) != 216 or len(calibration_rows) != 120 or len(refs) != 270:
        raise ValueError("Incomplete protocol export")
    by_product = aggregate(all_rows, ("method", "shot", "category"))
    by_seed = aggregate(all_rows, ("method", "shot", "seed"))
    seed_values = [
        {key: value for key, value in row.items() if not key.endswith("_sd")}
        for row in by_seed
    ]
    macro = aggregate([{key.removesuffix("_mean"): value for key, value in row.items()}
                       for row in seed_values], ("method", "shot"))
    clip_only.append({"category": "macro", "test_images": sum(row["test_images"] for row in clip_only),
                      "image_auroc": statistics.mean(row["image_auroc"] for row in clip_only)})
    for name, rows in (("per_seed_category", all_rows), ("per_category", by_product),
                       ("macro", macro), ("reference_selections", refs), ("calibration_images", calibration_rows),
                       ("encoder_forward", encoder), ("retrieval", retrieval), ("clip_only", clip_only),
                       ("small_defects", small_defects)):
        write_csv(args.results / f"{name}.csv", rows)
    case_panel(inputs, args.results)
    print(f"Exported {len(all_rows)} metric rows and {len(refs)} reference uses to {args.results}")


if __name__ == "__main__":
    main()
