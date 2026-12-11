"""Cache the normalized Part 2 CLIP features for the shared two-fold manifest."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/part3/clip_prompt_study"
MANIFEST = ROOT / "outputs/part3/dino_real_4060/manifest.json"
DATA = ROOT / "data/VisA"
for folder in ("part2", "part2/.deps", "external/AnomalyCLIP"):
    sys.path.insert(0, str(ROOT / folder))
from course_inputs import model_tensor


def records():
    parts = json.loads(MANIFEST.read_text(encoding="utf8"))["data"]
    by_image = {}
    for category, splits in parts.items():
        for row in splits["test"]:
            by_image[row["image"]] = dict(row, object=category)
    return parts, by_image


def feature_path(row):
    return OUT / "features" / row["object"] / (hashlib.sha256(row["image"].encode()).hexdigest() + ".npy")


def main():
    import AnomalyCLIP_lib as lib
    torch.set_num_threads(4)
    params = dict(Prompt_length=12, learnabel_text_embedding_depth=9, learnabel_text_embedding_length=4)
    model, _ = lib.load(str(ROOT / "weights/ViT-L-14-336px.pt"), device="cpu", design_details=params)
    model.eval().cuda()
    model.visual.DAPM_replace(DPAM_layer=20)
    model.cuda()
    _, all_rows = records()
    with torch.inference_mode():
        for i,row in enumerate(all_rows.values(), 1):
            dest = feature_path(row)
            if dest.exists():
                continue
            image = model_tensor(DATA / row["image"], "clip").unsqueeze(0).cuda()
            g, p = model.encode_image(image, [24], DPAM_layer=20)
            values = torch.cat((g.reshape(1,-1), p[0][0,1:]), 0)
            values = values / values.norm(dim=-1,keepdim=True)
            assert values.shape == (1025,768) and torch.isfinite(values).all()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp,values.cpu().numpy())
            os.replace(tmp,dest)
            if i % 25 == 0:
                print("features", i, "/", len(all_rows), flush=True)


if __name__ == "__main__":
    main()
