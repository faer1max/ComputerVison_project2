"""Inspect one product image with the current protocol's frozen DINOv2 bank."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from evaluate import normalize, search, threshold, write_json
from forward import ROOT, common, model_tensor, shared_rgb
from models import foreground_masks, load_dino
from protocol import split_references


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True, choices=common.REQUIRED_CATEGORIES)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assets = Path(os.environ.get("CVPROJECT_ASSETS", ROOT)).resolve()
    model = load_dino(assets)
    from src.post_eval import mean_top1p
    from src.utils import augment_image, dists2map

    calibration, banks = split_references(common.load_visa_split(args.category, "train"))
    references = banks[0].image.iloc[:2].tolist()
    bank = normalize(np.concatenate([
        model.extract_features(model_tensor(augmented, "dino"))
        for relative in references
        for augmented in augment_image(shared_rgb(common.DATA_ROOT / relative))
    ]))
    images = [*(common.DATA_ROOT / name for name in calibration.image), args.image]
    tokens = np.stack([model.extract_features(model_tensor(path, "dino")) for path in images])
    with threadpool_limits(limits=4):
        masks = foreground_masks(model, tokens)
    patch_scores = np.zeros(masks.shape, dtype=np.float32)
    if masks.any():
        patch_scores[masks] = search(normalize(tokens[masks]), bank).cpu().numpy()
    scores = np.asarray([mean_top1p(patch) for patch in patch_scores])
    maps = [dists2map(patch.reshape(32, 32), (448, 448, 3)) for patch in patch_scores]
    score = float(scores[-1])
    cutoff = threshold(scores[:-1])
    pixel_cutoff = float(np.quantile(np.stack(maps[:-1]), .99))
    decision = "NG" if score > cutoff else "OK"
    result = {
        "model": "AnomalyDINO ViT-S/14 (agnostic)",
        "input": args.image.name,
        "category": args.category,
        "seed": 0,
        "shot": 2,
        "references": references,
        "calibration": calibration.image.tolist(),
        "score": score,
        "image_q95": cutoff,
        "pixel_q99": pixel_cutoff,
        "decision": decision,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "prediction.json", result)
    heatmap = maps[-1]
    scale = max(pixel_cutoff * 2, 1e-8)
    colors = cv2.applyColorMap((np.clip(heatmap / scale, 0, 1) * 255).astype(np.uint8),
                               cv2.COLORMAP_INFERNO)[..., ::-1]
    original = shared_rgb(args.image)
    overlay = np.round(.55 * original + .45 * colors).astype(np.uint8)
    mask = np.repeat(((heatmap > pixel_cutoff) * 255).astype(np.uint8)[..., None], 3, axis=2)
    body = np.concatenate([original, overlay, mask], axis=1)
    panel = np.full((512, body.shape[1], 3), 245, dtype=np.uint8)
    panel[64:] = body
    cv2.putText(panel, f"{args.category}    {decision}    Score {score:.6f}    Q95 {cutoff:.6f}",
                (16, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (30, 30, 30), 2, cv2.LINE_AA)
    for column, title in enumerate(("Input", "Anomaly heatmap", "Pixel mask")):
        cv2.putText(panel, title, (16 + column * 448, 55), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (30, 30, 30), 1, cv2.LINE_AA)
    Image.fromarray(panel).save(args.output / "prediction.png")
    print(f"{decision}: {score:.6f} (Q95 {cutoff:.6f})")


if __name__ == "__main__":
    main()
