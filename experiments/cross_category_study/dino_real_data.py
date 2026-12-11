"""VisA data, AnomalyDINO features and exact nearest-neighbor scoring."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("CVPROJECT_ASSETS", ROOT)).resolve()
os.environ.setdefault("CVPROJECT_DATA_ROOT", str(ROOT / "data/VisA"))
for directory in (ROOT / "part1", ROOT / "part2", ASSETS / "external/AnomalyDINO", ASSETS / "part2/.deps"):
    sys.path.insert(0, str(directory))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

import common
from course_inputs import model_tensor, shared_mask, shared_rgb
from src.backbones import DINOv2Wrapper
from src.utils import augment_image, dists2map

GROUPS = {"A": ("capsules", "fryum", "pipe_fryum"), "B": ("candle", "cashew", "chewinggum")}
REF_SEEDS = (42, 43, 44)
WEIGHTS = ASSETS / "weights/dinov2_vits14_pretrain.pth"
PATCHES = 32 * 32
FRACTIONS = (0.0003, 0.001, 0.003, 0.01, 0.03)


def datasets():
    references = pd.read_csv(ROOT / "part2/reference_selections.csv")
    result = {}
    for category in (*GROUPS["A"], *GROUPS["B"]):
        test = common.load_visa_split(category, "test")
        fit, calibration = common.split_normal_train(common.load_visa_split(category, "train"))
        ref = {}
        for seed in REF_SEEDS:
            selected = references.query("category == @category and seed == @seed and shot == 2").sort_values("rank")
            ref[seed] = selected.image.tolist()
            assert len(set(ref[seed])) == 2 and set(ref[seed]) <= set(fit.image)
        rng = np.random.default_rng(42)
        train, holdout = [], []
        # Sorting and separating the two strata makes the split stable across platforms.
        for label in ("anomaly", "normal"):
            subset = test[test.label == label].sort_values("image").reset_index(drop=True)
            order = rng.permutation(len(subset))
            split = int(len(subset) * .8)
            train.append(subset.iloc[order[:split]])
            holdout.append(subset.iloc[order[split:]])
        result[category] = dict(train=pd.concat(train), holdout=pd.concat(holdout), test=test,
                                calibration=calibration, refs=ref)
    return result


def new_encoder():
    model = torch.hub.load(str(ASSETS / "external/dinov2"), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().cuda().requires_grad_(False)


class QVLoRA(nn.Module):
    def __init__(self, original, rank):
        super().__init__()
        self.original = original
        width = original.in_features
        self.down = nn.Parameter(torch.empty(2, rank, width, device=original.weight.device))
        self.up = nn.Parameter(torch.zeros(2, width, rank, device=original.weight.device))
        for weight in self.down:
            nn.init.kaiming_uniform_(weight, a=5 ** .5)

    def forward(self, x):
        q, k, v = self.original(x).chunk(3, dim=-1)
        q = q + F.linear(F.linear(x, self.down[0]), self.up[0])
        v = v + F.linear(F.linear(x, self.down[1]), self.up[1])
        return torch.cat((q, k, v), dim=-1)


def adapt(model, blocks, rank):
    for block in model.blocks[len(model.blocks) - blocks:]:
        if rank:
            block.attn.qkv = QVLoRA(block.attn.qkv, rank)
        else:
            block.requires_grad_(True)
    return len(model.blocks) - blocks


def encode_tail(model, tokens, prefix):
    for block in model.blocks[prefix:]:
        tokens = block(tokens)
    return model.norm(tokens)[:, 1:].float()


def mask_from_teacher(patches):
    # The Part 2 wrapper owns the mask geometry. Fix PCA randomness for all study arms.
    state = np.random.get_state()
    np.random.seed(42)
    try:
        return DINOv2Wrapper.compute_background_mask(None, patches, (32, 32), threshold=10, masking_type=True)
    finally:
        np.random.set_state(state)


class FrozenCache:
    """Disk cache for exact FP32 frozen prefixes and normal baseline features."""
    def __init__(self, directory):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def file(self, image, rotations):
        key = hashlib.sha256(str(image).encode()).hexdigest()[:24]
        return self.directory / f"{key}{'-rot' if rotations else ''}.npz"

    @torch.no_grad()
    def fill(self, model, images, rotations=False):
        for image in dict.fromkeys(images):
            path = self.file(image, rotations)
            if path.exists():
                continue
            rgb = shared_rgb(common.DATA_ROOT / image)
            views = augment_image(rgb) if rotations else [rgb]
            x = torch.stack([model_tensor(view, "dino") for view in views]).cuda()
            x = model.prepare_tokens_with_masks(x)
            saved = {}
            for index, block in enumerate(model.blocks, 1):
                x = block(x)
                if index in (8, 11):
                    saved[str(index)] = x.cpu().numpy()
            teacher = model.norm(x)[:, 1:].cpu().numpy()
            saved["teacher"] = teacher
            if not rotations:
                saved["foreground"] = mask_from_teacher(teacher[0])
            pending = path.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.savez(stream, **saved)
            os.replace(pending, path)

    def get(self, images, keys, rotations=False):
        data = {key: [] for key in keys}
        for image in images:
            with np.load(self.file(image, rotations), allow_pickle=False) as saved:
                for key in keys:
                    data[key].append(saved[key] if key == "foreground" else saved[key] if rotations else saved[key][0])
        return {key: torch.from_numpy(np.stack(values) if not rotations else np.concatenate(values)).cuda()
                for key, values in data.items()}


def masks(rows):
    return np.stack([shared_mask(None if row.label == "normal" else common.DATA_ROOT / row.mask)
                     for row in rows.itertuples()])


@torch.no_grad()
def reference_bank(model, prefix, cache, paths, amp=False):
    key = "teacher" if model is None else str(prefix)
    tokens = cache.get(paths, [key], rotations=True)[key]
    if model is not None:
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            tokens = torch.cat([encode_tail(model, view, prefix) for view in tokens.split(4)])
    return F.normalize(tokens.reshape(-1, tokens.shape[-1]), dim=-1)


def patch_distances(features, bank, neighbors=1):
    features = F.normalize(features.float(), dim=-1)
    patches = features.reshape(-1, features.shape[-1])
    distances = []
    # Exact GPU search with a bounded score matrix; only gather K vectors for backpropagation.
    for query in patches.split(512):
        with torch.no_grad():
            similarity = query.detach() @ bank.T
            indices = similarity.argmax(dim=1, keepdim=True) if neighbors == 1 else similarity.topk(neighbors, dim=1).indices
        values = 1 - (query[:, None, :] * bank[indices]).sum(dim=-1)
        if neighbors == 1:
            distances.append(values[:, 0])
        else:
            temperature = .02
            distances.append(-temperature * (torch.logsumexp(-values / temperature, dim=-1) - np.log(neighbors)))
    return torch.cat(distances).reshape(features.shape[:-1])


def smooth_for_training(distances, horizontal, vertical):
    # SciPy default reflect uses half-sample symmetry, including the edge pixel.
    x = F.interpolate(distances.reshape(-1, 1, 32, 32), (448, 448), mode="bilinear", align_corners=False)
    radius = 16
    x = torch.cat((x[..., :radius].flip(-1), x, x[..., -radius:].flip(-1)), dim=-1)
    x = F.conv2d(x, horizontal)
    x = torch.cat((x[..., :radius, :].flip(-2), x, x[..., -radius:, :].flip(-2)), dim=-2)
    return F.conv2d(x, vertical).flatten(1)


def score_maps(patch):
    return np.stack([dists2map(values.reshape(32, 32), (448, 448, 3)) for values in patch])


@torch.no_grad()
def kcenter_indices(bank, count):
    current = (bank @ bank.mean(0)).argmin().view(1)
    best = torch.full((len(bank),), torch.inf, device=bank.device)
    chosen = []
    for _ in range(count):
        chosen.append(current)
        best = torch.minimum(best, 1 - (bank @ bank.index_select(0, current).T).flatten())
        best.scatter_(0, current, -torch.inf)
        current = best.argmax().view(1)
    return torch.cat(chosen)
