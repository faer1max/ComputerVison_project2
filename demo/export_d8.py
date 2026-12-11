"""Export the cross-product fine-tuned DINOv2 model after completing the cross-category study."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XFORMERS_DISABLED", "1")
import numpy as np
import torch
from torch import nn


class FirstBlocks(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.embedding = model.patch_embed
        self.cls = model.cls_token
        assert model.register_tokens is None
        tokens = model.cls_token.new_zeros(1, 1025, 384)
        self.register_buffer("position", model.interpolate_pos_encoding(tokens, 448, 448))
        self.blocks = nn.Sequential(*model.blocks[:4])

    def forward(self, image):
        patches = self.embedding(image)
        return self.blocks(torch.cat((self.cls, patches), dim=1) + self.position)


class Tail(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.blocks = nn.Sequential(*model.blocks[8:])
        self.norm = model.norm

    def forward(self, tokens):
        return self.norm(self.blocks(tokens))[:, 1:]


@torch.no_grad()
def export(root, dest):
    sys.path.insert(0, str(root / "experiments/cross_category_study"))
    from run_dino_real import restore
    from dino_real_data import GROUPS, FrozenCache, datasets, kcenter_indices, new_encoder, reference_bank

    run = root / "outputs/part3/dino_real_4060"
    cache = FrozenCache(run / "frozen_features")
    data = datasets()
    dest.mkdir(parents=True, exist_ok=True)
    teacher = new_encoder()
    tokens = torch.zeros(1, 1025, 384)
    image = torch.zeros(1, 3, 448, 448)

    def save(name, module, example):
        module = module.cpu().eval()
        graph = torch.jit.trace(module, example, check_trace=False)
        graph.save(str(dest / (name + ".torchscript")))

    save("prefix", FirstBlocks(teacher), image)
    save("middle", nn.Sequential(*teacher.blocks[4:8]), tokens)
    save("teacher", Tail(teacher), tokens)
    teacher.cuda()
    manifest = {}
    for source, target in (("A", "B"), ("B", "A")):
        folder = run / source / "D8-102"
        step = json.loads((folder / "selected.json").read_text())["step"]
        model = new_encoder()
        restore(folder / f"step-{step:03d}.pt", model)
        for category in GROUPS[target]:
            refs = data[category]["refs"][42]
            cache.fill(teacher, refs, rotations=True)
            bank = reference_bank(model, 8, cache, refs)
            chosen = kcenter_indices(bank, len(bank) // 8)
            np.save(dest / f"{category}.npy", bank[chosen].cpu().numpy(), allow_pickle=False)
            metrics = json.loads((run / "target" / source / "D8-102" / category / "ref-42-x8.json").read_text())
            manifest[category] = {key: metrics[key] for key in (
                "arm", "source_group", "training_seed", "reference_seed", "compression",
                "top_fraction", "image_threshold", "pixel_threshold")}
            manifest[category].update(step=step, references=refs)
            print(category, step, flush=True)
        save("tail-" + source, Tail(model), tokens)
    (dest / "calibration.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--project", type=Path, default=here.parent)
    parser.add_argument("--output", type=Path, default=here / "assets/d8")
    args = parser.parse_args()
    export(args.project.resolve(), args.output.resolve())
