"""Evaluate a matched VisA template, AnomalyDINO and fixed score fusion."""
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from forward import ROOT, common, evaluation_rows, launch_options, working_dir
from protocol import SEEDS, SHOTS


# Image scores operate on continuous maps. Pixel masks are only for operating
# points and visualization.
def pixel_auroc(masks, maps):
    positives = maps[masks]
    negatives = np.sort(maps[~masks])
    left = np.searchsorted(negatives, positives, side="left")
    right = np.searchsorted(negatives, positives, side="right")
    return float((left.sum(dtype=np.int64) + right.sum(dtype=np.int64))
                 / (2 * len(positives) * len(negatives)))


def threshold(scores):
    return float(np.quantile(scores, .95, method="linear"))


def measurements(scores, maps, labels, masks, count, pixel_auc=None):
    test = scores[count:]
    cutoff = threshold(scores[:count])
    pixel_cutoff = float(np.quantile(maps[:count], .99))
    return {
        "image_auroc": float(roc_auc_score(labels, test)),
        "pixel_auroc": pixel_auroc(masks, maps[count:]) if pixel_auc is None else pixel_auc,
        "image_q95": cutoff,
        "pixel_q99": pixel_cutoff,
        "test_fpr": float((test[~labels] > cutoff).mean()),
        "test_recall": float((test[labels] > cutoff).mean()),
    }


def fusion_scores(dino, clip, count):
    if dino.shape != clip.shape or dino.ndim != 1 or not np.isfinite(clip).all():
        raise ValueError("Fusion requires one finite CLIP score per DINO query")
    scores = np.column_stack([dino, clip]).astype(np.float64)
    fit = scores[:count]
    scales = fit.std(axis=0, ddof=1)
    scales[scales == 0] = 1
    return ((scores - fit.mean(axis=0)) / scales).mean(axis=1)


def check_queries(archive, paths):
    if archive["paths"].tolist() != paths:
        raise ValueError("Checkpoint features and evaluation queries have different filenames/order")


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def template_maps(queries, templates, banks):
    """Find the nearest raw RGB template and smooth/open its pixel residual."""
    choices = np.empty((len(queries), len(templates)), dtype=np.float64)
    for index, query in enumerate(queries):
        for ref_index, template in enumerate(templates):
            choices[index, ref_index] = np.mean(cv2.mean(cv2.absdiff(query, template))[:3])

    kernel = np.ones((3, 3), dtype=np.uint8)
    for seed in SEEDS:
        for shot in SHOTS:
            refs = np.array(banks[seed][:shot])
            nearest = refs[choices[:, refs].argmin(axis=1)]
            maps = []
            for query, ref in zip(queries, nearest):
                delta = cv2.absdiff(query, templates[ref]).mean(axis=2, dtype=np.float32) / 255
                smoothed = cv2.GaussianBlur(delta, (5, 5), .8)
                maps.append(cv2.morphologyEx(smoothed, cv2.MORPH_OPEN, kernel))
            maps = np.stack(maps)
            yield seed, shot, np.array([common.image_score(array) for array in maps]), maps


def normalize(features):
    return torch.nn.functional.normalize(torch.as_tensor(features, device="cuda", dtype=torch.float32))


def search(queries, bank, chunk_size=4096):
    """Return exact 1-NN squared L2 / 2 for each normalized query patch."""
    bank_sq = bank.square().sum(dim=1)
    output = []
    for chunk in queries.split(chunk_size):
        distances = chunk @ bank.T
        distances.mul_(-2).add_(bank_sq).add_(chunk.square().sum(dim=1, keepdim=True))
        output.append(distances.amin(dim=1).clamp_min_(0).mul_(.5))
    return torch.cat(output)


def dino_maps(tokens, masks, reference_tokens, banks):
    from src.post_eval import mean_top1p
    from src.utils import dists2map

    queries = normalize(tokens[masks])
    by_reference = torch.stack([search(queries, normalize(bank)) for bank in reference_tokens])
    for seed in SEEDS:
        for shot in SHOTS:
            # Minimum over the separate banks equals the minimum over their union.
            patch = np.zeros(masks.shape, dtype=np.float32)
            patch[masks] = by_reference[banks[seed][:shot]].amin(dim=0).cpu().numpy()
            scores = np.array([mean_top1p(distance) for distance in patch])
            maps = np.stack([dists2map(distance.reshape(32, 32), (448, 448, 3))
                             for distance in patch])
            yield seed, shot, scores, maps


def output_block(destination, model, seed, shot, scores, maps, labels, masks,
                 calibration, test, references, clip=None):
    count = len(calibration)
    own = measurements(scores, maps, labels, masks, count)
    rows = [{"method": model, **own}]
    decisions = {model: scores}
    if clip is not None:
        fused = fusion_scores(scores, clip, count)
        rows.append({
            "method": "fusion",
            **measurements(fused, maps, labels, masks, count, pixel_auc=own["pixel_auroc"]),
        })
        decisions["fusion"] = fused

    # Keep every continuous image score. Keep two actual difficult examples
    # per group when present, with a deterministic nearest-threshold fallback.
    predictions = []
    for row, split in zip([*calibration.itertuples(), *test.itertuples()],
                          ["calibration"] * count + ["test"] * len(test)):
        index = len(predictions)
        predictions.append({
            "split": split, "image": row.image, "label": row.label,
            **{key: float(values[index]) for key, values in decisions.items()},
        })
    wrong = (scores[count:] > own["image_q95"]) != labels
    distance = np.abs(scores[count:] - own["image_q95"])
    examples = []
    for is_anomaly in (False, True):
        candidates = np.flatnonzero(labels == is_anomaly)
        ordered = candidates[np.lexsort((distance[candidates], ~wrong[candidates]))]
        examples.append(int(ordered[0]))
    stem = f"{model}_{seed}_{shot}"
    write_csv(destination / f"{stem}_scores.csv", predictions)
    np.savez_compressed(destination / f"{stem}_cases.npz", indices=examples,
                        heatmaps=maps[count + np.asarray(examples)])
    result = {
        "category": str(test.iloc[0].object),
        "seed": seed,
        "shot": shot,
        "references": references,
        "calibration": calibration.image.tolist(),
        "test_images": len(test),
        "metrics": rows,
    }
    write_json(destination / f"{stem}.json", result)
    print(f"{result['category']} seed={seed} shot={shot} {rows}", flush=True)


@torch.inference_mode()
def main():
    parser = launch_options()
    parser.add_argument("method", choices=("template", "dino"))
    options = parser.parse_args()
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assets = Path(os.environ.get("CVPROJECT_ASSETS", ROOT)).resolve()
    if options.method == "dino":
        sys.path.insert(0, str(assets / "external/AnomalyDINO"))
    for category in options.categories:
        destination = working_dir(options) / category
        destination.mkdir(parents=True, exist_ok=True)
        if all((destination / f"{options.method}_{seed}_{shot}.json").is_file()
               for seed in SEEDS for shot in SHOTS):
            continue
        calibration, banks, test = evaluation_rows(category, options.smoke)
        paths = [*calibration.image, *test.image]
        references = sorted({image for bank in banks.values() for image in bank.image})
        indexes = {seed: [references.index(image) for image in bank.image]
                   for seed, bank in banks.items()}
        masks = np.stack([common.load_mask(path) for path in test.mask_path]).astype(bool)
        labels = test.label.eq("anomaly").to_numpy()
        clip = None
        if options.method == "template":
            queries = [common.load_rgb_image(common.DATA_ROOT / image) for image in paths]
            templates = [common.load_rgb_image(common.DATA_ROOT / image) for image in references]
            groups = template_maps(queries, templates, indexes)
        else:
            with np.load(destination / "dino.npz") as data:
                check_queries(data, paths)
                if data["references"].tolist() != references:
                    raise ValueError("Checkpoint features and reference selections differ")
                groups = dino_maps(data["tokens"], data["masks"], data["reference_tokens"], indexes)
            with np.load(destination / "clip.npz") as data:
                check_queries(data, paths)
                clip = data["scores"]
        for seed, shot, scores, maps in groups:
            if not (destination / f"{options.method}_{seed}_{shot}.json").exists():
                output_block(destination, options.method, seed, shot, scores, maps, labels,
                             masks, calibration, test, banks[seed].image.iloc[:shot].tolist(), clip)


if __name__ == "__main__":
    main()
