"""GPU-side DINO harvest: multi-layer patch features, PCA masks, exact distances.

For every image we extract DINOv2 ViT-S/14 patch tokens of layers 6, 9 and 12,
build the official PCA foreground mask from each layer's tokens, and repeat the
exact Part 2 retrieval: normal reference patch bank with the eight rotations Part 2
used, FAISS IndexFlatL2 on L2-normalised features, per-patch squared distance to
the nearest normal reference patch. Output is written per (category, seed, shot,
split, layer) so any fused row can be recomputed on a CPU without the GPU.

Thread caps matter here: the searches are small, and letting BLAS/FAISS/OpenMP
each spawn 128 threads turns a one-minute job into an hour (measured).
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, os.environ.get("DA_THREADS", "8"))

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

DINO_MEAN, DINO_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE = 448
GRID = SIZE // 14
ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
# Randomized PCA in the official foreground mask is otherwise unseeded; pin it so
# rebuilt harvests and downstream Direction A/D maps are reproducible.
PCA_SEED = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shared_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        source = source.convert("RGB")
    return np.array(source.resize((SIZE, SIZE), Image.Resampling.BILINEAR), copy=True)


def dino_tensor(rgb: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return transforms.functional.normalize(tensor, DINO_MEAN, DINO_STD)


def load_backbone(src: Path, device: torch.device):
    model = torch.hub.load(str(src / "external/dinov2"), "dinov2_vits14", source="local", pretrained=False)
    state = torch.load(src / "weights/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().to(device)


def pca_mask(features: np.ndarray, threshold: float = 10.0) -> np.ndarray:
    """AnomalyDINO/src/backbones.py:159-174, replicated without the wrapper class."""
    import cv2
    from sklearn.decomposition import PCA

    # svd_solver="randomized" depends on the RNG; fix it so a rebuild is deterministic.
    first = PCA(n_components=1, svd_solver="randomized", random_state=PCA_SEED).fit_transform(features.astype(np.float32))
    mask = first > threshold
    centre = mask.reshape(GRID, GRID)[int(GRID * 0.2):int(GRID * 0.8), int(GRID * 0.2):int(GRID * 0.8)]
    if centre.sum() <= centre.size * 0.35:
        mask = -first > threshold
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool).squeeze()


def rotate_eight(rgb: np.ndarray) -> list[np.ndarray]:
    import cv2

    centre = tuple(np.array(rgb.shape[1::-1]) / 2)
    out = []
    for angle in ANGLES:
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        out.append(cv2.warpAffine(rgb, matrix, rgb.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path.home() / "cv/src")
    parser.add_argument("--out", type=Path, default=Path.home() / "cv/harvest")
    parser.add_argument("--category", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", default="6,9,12")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    layers = [int(x) for x in args.layers.split(",")]
    blocks = [layer - 1 for layer in layers]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    free, _ = torch.cuda.mem_get_info(device)
    if free < 4 * 2**30:
        raise SystemExit(f"only {free / 2**30:.1f} GiB free on {device}; refusing")

    data_root = args.src / "data/VisA"
    out = args.out
    for sub in ("dino/dist", "dino/mask", "manifest"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for layer in layers:
        if layer != 12:
            (out / f"dino/dist_layer/{layer}").mkdir(parents=True, exist_ok=True)

    queries = list(csv.DictReader((args.src / "part3/direction_a/harvest_inventory.csv").open(encoding="utf-8")))
    references = list(csv.DictReader((args.src / "part3/direction_a/harvest_reference_list.csv").open(encoding="utf-8")))
    selections = list(csv.DictReader((args.src / "part2/reference_selections.csv").open(encoding="utf-8")))
    if args.category:
        queries = [r for r in queries if r["category"] == args.category]
        references = [r for r in references if r["category"] == args.category]
        selections = [r for r in selections if r["category"] == args.category]

    by_category = defaultdict(list)
    for row in queries:
        by_category[row["category"]].append(row)
    picks = defaultdict(list)
    for row in selections:
        picks[(row["category"], int(row["seed"]), int(row["shot"]))].append(row["image"])

    model = load_backbone(args.src, device)
    cache: dict[tuple[str, bool], list[np.ndarray]] = {}
    mask_cache: dict[str, dict[int, np.ndarray]] = {}
    timings = {"extract": 0.0, "search": 0.0, "images": 0, "pca": 0.0}

    def masks_for(relative: str, bundle_: list[np.ndarray]) -> dict[int, np.ndarray]:
        if relative in mask_cache:
            return mask_cache[relative]
        started = time.perf_counter()
        masks = {layer: pca_mask(bundle_[index]) for index, layer in enumerate(layers)}
        timings["pca"] += time.perf_counter() - started
        mask_cache[relative] = masks
        return masks

    def extract_batch(tensors: torch.Tensor) -> list[np.ndarray]:
        with torch.inference_mode():
            outputs = model.get_intermediate_layers(tensors.to(device), n=blocks, return_class_token=False, norm=True)
        return [out.float().cpu().numpy() for out in outputs]

    def bundle(relative: str, rotated: bool) -> list[np.ndarray]:
        key = (relative, rotated)
        if key in cache:
            return cache[key]
        started = time.perf_counter()
        rgb = shared_rgb(data_root / relative)
        images = rotate_eight(rgb) if rotated else [rgb]
        batch = torch.stack([dino_tensor(image) for image in images])
        outputs = extract_batch(batch)
        timings["extract"] += time.perf_counter() - started
        result = [out.reshape(-1, out.shape[-1]).astype(np.float32) for out in outputs]
        cache[key] = result
        return result

    def target_dir(layer: int) -> Path:
        return out / "dino/dist" if layer == 12 else out / f"dino/dist_layer/{layer}"

    for category in sorted(by_category):
        for (cat, seed, shot), images in sorted(picks.items()):
            if cat != category:
                continue
            targets = {layer: target_dir(layer) / category / f"seed_{seed}" / f"shot_{shot}" for layer in layers}
            pending = [split for split in ("validation", "test")
                       if any(not (targets[layer] / f"{split}.npz").exists() for layer in layers)]
            if not pending:
                print("skip", category, seed, shot, flush=True)
                continue

            banks = {}
            for layer_index, layer in enumerate(layers):
                chunks = [bundle(relative, rotated=True)[layer_index] for relative in images]
                bank = np.concatenate(chunks, axis=0).astype(np.float32)
                faiss.normalize_L2(bank)
                index = faiss.IndexFlatL2(bank.shape[1])
                index.add(bank)
                banks[layer] = (index, int(bank.shape[0]))
            print("bank", category, seed, shot, {l: banks[l][1] for l in layers}, flush=True)

            for split in pending:
                rows = [r for r in by_category[category] if r["split"] == split]
                bundles = [bundle(row["rel_path"], rotated=False) for row in rows]
                per_image_masks = [masks_for(row["rel_path"], bundle_) for row, bundle_ in zip(rows, bundles)]
                masks = {layer: [image_masks[layer] for image_masks in per_image_masks] for layer in layers}
                started = time.perf_counter()
                for layer_index, layer in enumerate(layers):
                    index, bank_rows = banks[layer]
                    stacked = np.concatenate([b[layer_index][m] for b, m in zip(bundles, masks[layer])], axis=0)
                    faiss.normalize_L2(stacked)
                    distances, _ = index.search(stacked, 1)
                    dists = np.zeros((len(rows), GRID * GRID), dtype=np.float32)
                    natives = np.zeros(len(rows), dtype=np.float32)
                    mask_out = np.zeros((len(rows), GRID * GRID), dtype=np.uint8)
                    offset = 0
                    for row_index, mask in enumerate(masks[layer]):
                        count = int(mask.sum())
                        patch = np.zeros(GRID * GRID, dtype=np.float32)
                        patch[mask] = distances[offset:offset + count, 0] / 2.0
                        offset += count
                        dists[row_index] = patch
                        natives[row_index] = float(np.sort(patch)[::-1][:10].mean())
                        mask_out[row_index] = mask.astype(np.uint8)
                    meta = {"category": category, "seed": seed, "shot": shot, "split": split,
                            "scale": SIZE, "layer": layer, "references": images, "bank_rows": bank_rows,
                            "test_masking": True, "reference_masking": False,
                            "rotation_angles": list(ANGLES), "native_floor": 10,
                            "rel_paths": [row["rel_path"] for row in rows],
                            "image_sha256": [row["sha256"] for row in rows],
                            "labels": [row["label"] for row in rows],
                            "dists_definition": "squared L2 to nearest reference patch divided by 2, 0 at masked patches"}
                    target = targets[layer]
                    target.mkdir(parents=True, exist_ok=True)
                    np.savez(target / f"{split}.npz", dists=dists, native=natives, mask=mask_out,
                             meta_json=np.array(json.dumps(meta)))
                timings["search"] += time.perf_counter() - started
                print("dist", category, seed, shot, split, flush=True)
            timings["images"] += len(rows)

        # per-image mask cache for the CLIP-side masked ablation
        rows = by_category[category]
        for row in rows:
            target = out / "dino/mask" / category / str(SIZE)
            target.mkdir(parents=True, exist_ok=True)
            path = target / f"{Path(row['rel_path']).stem}.npz"
            if path.exists():
                continue
            bundle_ = bundle(row["rel_path"], rotated=False)
            image_masks = masks_for(row["rel_path"], bundle_)
            np.savez(path, **{f"mask{layer}": image_masks[layer] for layer in layers},
                     layers=np.array(layers, dtype=np.int16),
                     meta_json=np.array(json.dumps({"rel_path": row["rel_path"], "category": category,
                                                    "split": row["split"], "image_sha256": row["sha256"]})))
        print("done category", category, flush=True)

    (out / "manifest/dino_meta.json").write_text(json.dumps({
        "stage": "dino", "host": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "numpy": np.__version__, "layers": layers, "size": SIZE, "grid": GRID,
        "threads": args.threads,
        "backbone_sha256": sha256_file(args.src / "weights/dinov2_vits14_pretrain.pth"),
        "script_sha256": sha256_file(Path(__file__)),
        "extract_seconds": timings["extract"], "search_seconds": timings["search"],
        "pca_seconds": timings["pca"],
        "query_images": timings["images"],
    }, indent=1), encoding="utf-8")
    print("DINO_HARVEST_DONE", flush=True)


if __name__ == "__main__":
    main()
