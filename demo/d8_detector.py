"""Single-image inference for cross-product fine-tuned DINOv2 with two-shot patch matching."""
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from torch.nn.functional import normalize


MODEL_NAME = "Cross-product fine-tuned DINOv2 ViT-S/14 with two-shot nearest-neighbor patch matching"
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
ASSETS = BUNDLE_ROOT / "assets/d8"
CALIBRATION = json.loads((ASSETS / "calibration.json").read_text(encoding="utf8"))


@lru_cache(maxsize=5)
def network(name):
    return torch.jit.load(str(ASSETS / f"{name}.torchscript"), map_location="cpu").eval()


@lru_cache(maxsize=6)
def reference_bank(category):
    return torch.from_numpy(np.load(ASSETS / f"{category}.npy", allow_pickle=False))


def foreground(features):
    # Match AnomalyDINO's column-vector morphology, including the original geometry.
    component = PCA(n_components=1, svd_solver="randomized", random_state=42).fit_transform(features)
    mask = component > 10
    center = mask.reshape(32, 32)[6:25, 6:25]
    if center.mean() <= 0.35:
        mask = -component > 10
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.dilate(mask.astype(np.uint8), kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel).reshape(32, 32)


def save_panel(rgb, heatmap, pixel_threshold, destination):
    intensity = np.uint8(255 * np.clip(heatmap / max(float(heatmap.max()), 1e-8), 0, 1))
    colors = cv2.cvtColor(cv2.applyColorMap(intensity, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(np.asarray(rgb), 0.55, colors, 0.45, 0)
    binary = Image.fromarray(np.uint8(heatmap > pixel_threshold) * 255).convert("RGB")
    panel = Image.new("RGB", (1344, 490), "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=23)
    for i, (title, tile) in enumerate(zip(("Input", "Anomaly heatmap", "Predicted mask"),
                                           (rgb, Image.fromarray(overlay), binary))):
        draw.text((i * 448 + 8, 6), title, font=font, fill="black")
        panel.paste(tile, (i * 448, 42))
    panel.save(destination)


@torch.inference_mode()
def predict_image(category, source, out):
    config = CALIBRATION[category]
    with Image.open(source) as image:
        rgb = image.convert("RGB").resize((448, 448), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)
    tensor.sub_(tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None])
    tensor.div_(tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None])
    tokens = network("middle")(network("prefix")(tensor.unsqueeze(0)))
    mask = foreground(network("teacher")(tokens)[0].numpy())
    query = normalize(network("tail-" + config["source_group"])(tokens)[0], dim=-1)
    bank = reference_bank(category)
    nearest = (query @ bank.T).argmax(dim=1)
    distances = 1 - (query * bank[nearest]).sum(dim=1)
    patches = distances.numpy().reshape(32, 32) * mask
    heatmap = gaussian_filter(cv2.resize(patches, (448, 448), interpolation=cv2.INTER_LINEAR), sigma=4)
    count = math.ceil(heatmap.size * config["top_fraction"])
    score = float(np.partition(heatmap.ravel(), heatmap.size - count)[-count:].mean())
    threshold = config["image_threshold"]
    save_panel(rgb, heatmap, config["pixel_threshold"], out / "prediction.png")
    return dict(model=MODEL_NAME, category=category, score=score, threshold=threshold,
                decision="NG" if score > threshold else "OK", pixel_threshold=config["pixel_threshold"],
                training_seed=config["training_seed"], reference_seed=config["reference_seed"],
                source_group=config["source_group"], checkpoint_step=config["step"],
                shots=len(config["references"]), compression=config["compression"], top_fraction=config["top_fraction"])
