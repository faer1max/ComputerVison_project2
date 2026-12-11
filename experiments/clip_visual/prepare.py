"""Cache both frozen DPAM streams through block 20, in original FP32 precision."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "outputs/part3/dino_real_4060/manifest.json"
DATA = ROOT / "data/VisA"
SHAPE = (2, 1025, 1024)


class PrefixCache:
    def __init__(self, cache_path):
        self.root = Path(cache_path)

    def path(self, image):
        name = hashlib.sha256(str(image).encode()).hexdigest()
        return self.root / (name + ".npy")

    def get(self, paths, device):
        values = np.stack([np.load(self.path(p), allow_pickle=False) for p in paths])
        if values.shape[1:] != SHAPE or values.dtype != np.float32:
            raise ValueError("Unexpected CLIP cache format")
        return torch.from_numpy(values).to(device)

    def get_for(self, paths, device, model, depth):
        if depth == 20:
            return self.get(paths, device)
        if depth not in (22, 23):
            raise ValueError(f"Unsupported prefix depth {depth}")
        from experiments.clip_visual.vision import additional_prefix
        derived = PrefixCache(self.root / f"block_{depth}")
        derived.root.mkdir(exist_ok=True)
        missing = list(dict.fromkeys(p for p in paths if not derived.path(p).is_file()))
        if missing:
            with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, enabled=False):
                values = additional_prefix(model, self.get(missing, device), through=depth).float().cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError("Nonfinite derived CLIP prefix")
            for image, value in zip(missing, values):
                path = derived.path(image)
                tmp = path.with_suffix("." + uuid4().hex + ".pending")
                with tmp.open("wb") as stream:
                    np.save(stream, value)
                os.replace(tmp, path)
        return derived.get(paths, device)


def ordered_paths(parts):
    priority, all_images = [], []
    for group in parts.values():
        for split in ("train", "holdout", "test", "calibration"):
            rows = group[split]
            all_images.extend(r["image"] for r in rows)
            for label in ("normal", "anomaly"):
                selected = [r["image"] for r in rows if r.get("label", "normal") == label]
                priority.extend(selected[:4])
    return list(dict.fromkeys(priority + all_images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "part2"))
    from course_inputs import model_tensor
    from vision import load_frozen, prefix_features, text_digest
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cache = PrefixCache(args.cache)
    cache.root.mkdir(parents=True, exist_ok=True)
    paths = ordered_paths(json.loads(args.manifest.read_text(encoding="utf8"))["data"])
    model, text = load_frozen("cuda")
    signature = dict(format=1, shape=list(SHAPE), dtype="float32", block=20,
                     source_weights="ViT-L-14-336px.pt", text_sha256=text_digest(text))
    signature_file = cache.root / "metadata.json"
    if signature_file.exists() and json.loads(signature_file.read_text()) != signature:
        raise RuntimeError("Frozen prefix cache metadata mismatch")
    signature_file.write_text(json.dumps(signature, indent=2))
    pending = [p for p in paths if not cache.path(p).is_file()]
    print("prefix cache", len(paths), "images;", len(pending), "pending", flush=True)
    start = time.monotonic()
    with torch.no_grad():
        for offset in range(0, len(pending), args.batch_size):
            names = pending[offset:offset+args.batch_size]
            images = torch.stack([model_tensor(DATA / p, "clip") for p in names]).cuda()
            encoded = prefix_features(model, images).float().cpu().numpy()
            if encoded.shape != (len(names), *SHAPE) or not np.isfinite(encoded).all():
                raise RuntimeError(f"Invalid prefix for {names}")
            for p, value in zip(names, encoded):
                dest = cache.path(p)
                temp = dest.with_suffix("." + uuid4().hex + ".pending")
                with temp.open("wb") as stream:
                    np.save(stream, value)
                os.replace(temp, dest)
            done = offset + len(names)
            if done == len(pending) or offset % 20 == 0:
                print(f"{done}/{len(pending)} newly cached, {time.monotonic()-start:.1f}s", flush=True)
    (cache.root / "COMPLETE.json").write_text(json.dumps({"images":len(paths), **signature}))


if __name__ == "__main__":
    main()
