"""Frozen AnomalyCLIP text anchors and a differentiable tail of its DPAM ViT."""
import copy
import hashlib
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.clip_prompt_study import clip_model


ARMS = {
    "C0": (),
    "C4-1": (24,),
    "C5-1": (24,),
    "C4-4": (21, 22, 23, 24),
    "C5-4": (21, 22, 23, 24),
    "C5-23": (23,),
}


@torch.no_grad()
def load_frozen(device):
    model, learner = clip_model.load_model(device)
    text = clip_model.text_features(model, learner, "P0").detach().contiguous()
    return model, text


def text_digest(text):
    if text.shape != (2, 768):
        raise ValueError(f"Expected two 768-dimensional text anchors, got {text.shape}")
    data = text.detach().float().contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


original_features = clip_model.image_features


def make_tail_template(model):
    """Copy the four frozen baseline blocks to a small CPU template for new fits."""
    tail = nn.Module()
    tail.visual = nn.Module()
    src = model.visual
    tail.visual.transformer = nn.Module()
    # Preserve original block indices in checkpoints without retaining prefix weights.
    tail.visual.transformer.resblocks = nn.ModuleList([nn.Identity() for _ in range(20)])
    for index in range(20, 24):
        tail.visual.transformer.resblocks.append(copy.deepcopy(src.transformer.resblocks[index]).cpu())
    tail.visual.ln_post = copy.deepcopy(src.ln_post).cpu()
    tail.visual.proj = nn.Parameter(src.proj.detach().cpu().clone(), requires_grad=False)
    return tail.eval().requires_grad_(False)


def clone_tail(template, device):
    return copy.deepcopy(template).to(device)


@torch.no_grad()
def prefix_features(model, batch):
    """Return [batch, path(local, original), 1025, 1024] after the 20th block."""
    if batch.ndim != 4 or batch.shape[1:] != (3, 448, 448):
        raise ValueError(f"Expected 448px RGB inputs, got {batch.shape}")
    visual = model.visual
    x = visual.conv1(batch.to(visual.conv1.weight))
    x = x.flatten(2).transpose(1, 2)
    cls = visual.class_embedding.to(x).expand(x.shape[0], 1, -1)
    x = torch.cat((cls, x), dim=1)
    pos = visual.positional_embedding
    source_side = math.isqrt(pos.shape[0] - 1)
    if source_side != 32:
        grid = pos[1:].reshape(1, source_side, source_side, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, (32, 32), mode="bilinear", align_corners=False)
        pos = torch.cat((pos[:1], grid.flatten(2).transpose(1, 2)[0]))
    x = visual.ln_pre(x + pos.to(x)).permute(1, 0, 2)
    blocks = visual.transformer.resblocks
    for index in range(20):
        x = blocks[index](x)
    local, original = x
    return torch.stack((local.transpose(0, 1), original.transpose(0, 1)), dim=1).float()


class ValueLoRA(nn.Module):
    """Frozen joint QKV projection with a rank-8 additive update on V only."""
    def __init__(self, qkv, rank=8):
        super().__init__()
        self.base = qkv.requires_grad_(False)
        width = qkv.in_features
        self.down = nn.Linear(width, rank, bias=False).to(qkv.weight)
        self.up = nn.Linear(rank, width, bias=False).to(qkv.weight)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat((q, k, v + self.up(self.down(x))), dim=-1)


def configure_arm(model, arm):
    """Configure an independently initialized model; return optimizer parameters."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    if hasattr(model, "_visual_study_arm"):
        raise RuntimeError("Each fit needs its own baseline initialization")
    model.eval().requires_grad_(False)
    model._visual_study_arm = arm
    for number in ARMS[arm]:
        block = model.visual.transformer.resblocks[number - 1]
        if arm.startswith("C4"):
            block.attn.qkv = ValueLoRA(block.attn.qkv)
        else:
            block.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _replay_blocks(model, prefix, first, stop):
    visual = model.visual
    if prefix.ndim != 4 or prefix.shape[1:] != (2, 1025, 1024):
        raise ValueError(f"Invalid visual prefix tensor shape {prefix.shape}")
    prefix = prefix.to(visual.proj)
    local, original = prefix.unbind(dim=1)
    local = local.transpose(0, 1)
    original = original.transpose(0, 1)
    for index in range(first, stop):
        block = visual.transformer.resblocks[index]
        update, ori_update = block.attention(block.ln_1(original))
        original = original + ori_update
        original = original + block.mlp(block.ln_2(original))
        local = local + update
    return local, original


@torch.no_grad()
def additional_prefix(model, prefix20, through=23):
    """Create a shared deeper FP32 cache from unmodified baseline blocks."""
    arm = getattr(model, "_visual_study_arm", "C0")
    if through not in (22, 23) or any(n <= through for n in ARMS[arm]):
        raise ValueError(f"Cache at block {through} includes a trainable block for {arm}")
    local, original = _replay_blocks(model, prefix20, 20, through)
    return torch.stack((local.transpose(0, 1), original.transpose(0, 1)), dim=1).float()


def tail_features(model, prefix, prefix_depth=20):
    """Replay both DPAM residual paths without upstream's in-place additions."""
    arm = getattr(model, "_visual_study_arm", "C0")
    if prefix_depth not in (20, 22, 23) or any(n <= prefix_depth for n in ARMS[arm]):
        raise ValueError(f"Cache at block {prefix_depth} skips a trainable block for {arm}")
    local, original = _replay_blocks(model, prefix, prefix_depth, 24)
    visual = model.visual
    global_features = original[0] @ visual.proj
    patch_features = visual.ln_post(local[1:].transpose(0, 1)) @ visual.proj
    return F.normalize(global_features.float(), dim=-1), F.normalize(patch_features.float(), dim=-1)


def logits_and_map(global_features, patches, text):
    """Return raw image logits and pre-Gaussian two-class probabilities."""
    logits = (global_features @ text.T) / 0.07
    # Use the upstream local dot product reduction to reproduce the baseline.
    similarity = (patches.unsqueeze(-2) * text).sum(-1)
    probs = (similarity / 0.07).softmax(dim=-1)
    probs = probs.transpose(1, 2).reshape(patches.shape[0], 2, 32, 32)
    return logits, F.interpolate(probs, (448, 448), mode="bilinear", align_corners=False)
