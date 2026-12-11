"""Differentiable whole-image D8 scoring for the two continuation arms."""
from __future__ import annotations

import copy
import math
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cross_category_study"))
from run_dino_real import adapt, new_encoder, restore
from dino_real_data import ROOT, FrozenCache, augment_image, common, mask_from_teacher, model_tensor, patch_distances
from compare_d8_resolution import native_rgb, tensor


TOP_COUNT = math.ceil(448 * 448 * .003)
PATCH = 14
PREFIX = 8


def make_models(checkpoint_path):
    """Apply the saved trainable tail to a fresh immutable pretrained backbone."""
    teacher = new_encoder()
    student = copy.deepcopy(teacher)
    assert len(student.blocks) == 12 and adapt(student, 4, 0) == PREFIX
    state = restore(Path(checkpoint_path), student)
    expected = {name for name, parameter in student.named_parameters() if parameter.requires_grad}
    if set(state["params"]) != expected:
        raise ValueError("Checkpoint does not contain exactly the last four DINOv2 blocks")
    return student.eval(), teacher.eval()


def gaussian_kernels(device):
    x = torch.arange(-16, 17, device=device, dtype=torch.float64)
    density = torch.exp(-.5 * (x / 4).square())
    kernel = (density / density.sum()).float()
    return kernel.reshape(1, 1, 1, 33), kernel.reshape(1, 1, 33, 1)


def project_foreground(foreground32, grid_shape, original_hw):
    gh, gw = grid_shape
    h, w = original_hw
    iy = ((torch.arange(gh, device=foreground32.device) + .5) * PATCH * 32 / h).long().clamp(max=31)
    ix = ((torch.arange(gw, device=foreground32.device) + .5) * PATCH * 32 / w).long().clamp(max=31)
    return foreground32[iy[:, None], ix[None, :]]


def differentiable_map(patch_values, foreground, original_hw, kernels):
    """The same unpadded coordinates and half-sample symmetric smoothing as native_map."""
    h, w = original_hw
    gh, gw = patch_values.shape
    coord = (torch.arange(448, device=patch_values.device) + .5) * 2 / 448
    y, x = torch.meshgrid(coord * (h / (PATCH * gh)) - 1,
                          coord * (w / (PATCH * gw)) - 1, indexing="ij")
    raster = F.grid_sample((patch_values * foreground)[None, None],
                           torch.stack((x, y), -1)[None], align_corners=False, padding_mode="border")
    # scipy.ndimage.gaussian_filter uses 'reflect' including the edge sample.
    # Do the vertical pass first, as SciPy processes axes in ascending order.
    raster = torch.cat([raster[..., :16, :].flip(-2), raster, raster[..., -16:, :].flip(-2)], -2)
    raster = F.conv2d(raster, kernels[1])
    raster = torch.cat([raster[..., :16].flip(-1), raster, raster[..., -16:].flip(-1)], -1)
    return F.conv2d(raster, kernels[0])[0, 0]


def image_score(heatmap, power):
    strongest = heatmap.flatten().topk(TOP_COUNT, sorted=False).values.mean()
    if power == 1:
        return strongest
    # Match zero forward score and choose a finite subgradient on an empty foreground.
    return torch.where(strongest > 0, strongest.clamp_min(torch.finfo(strongest.dtype).tiny).sqrt(),
                       torch.zeros_like(strongest))


def mask_coverage(row, original_hw, grid_shape, device):
    if row.label == "normal":
        return torch.zeros(grid_shape, device=device)
    with Image.open(common.DATA_ROOT / row.mask) as mask:
        pixels = np.asarray(mask.convert("L")) > 0
    if pixels.shape != original_hw:
        raise ValueError(f"Mask size {pixels.shape} differs from image {original_hw}: {row.image}")
    # Only real image pixels contribute coverage at right/bottom partial patches.
    truth = torch.from_numpy(pixels).to(device=device, dtype=torch.float32)
    return F.avg_pool2d(truth[None, None], PATCH, stride=PATCH, ceil_mode=True, count_include_pad=False)[0, 0]


@dataclass
class Query:
    distances: torch.Tensor
    foreground: torch.Tensor
    heatmap: torch.Tensor
    score: torch.Tensor
    coverage: torch.Tensor | None
    preserve: torch.Tensor | None


class NativeOps:
    def __init__(self, student, teacher, foreground_cache=None):
        self.student = student
        self.teacher = teacher
        existing = ROOT / "outputs/part3/dino_real_4060/frozen_features"
        if foreground_cache is None and existing.is_dir():
            foreground_cache = FrozenCache(existing)
        self.foreground_cache = foreground_cache
        self.device = next(student.parameters()).device
        self.kernels = gaussian_kernels(self.device)
        self._foreground_masks = {}
        # Normal reference prefixes are independent of optimizer updates. Keep the most recent
        # 48 rotations on host (three products x two references x eight rotations).
        self._reference_prefixes = OrderedDict()

    @torch.no_grad()
    def foreground32(self, row):
        key = row.image
        if key not in self._foreground_masks:
            if self.foreground_cache is not None:
                fg = self.foreground_cache.get([key], ["foreground"])["foreground"].reshape(32, 32).cpu()
            else:
                x = model_tensor(common.DATA_ROOT / key, "dino")[None].to(self.device)
                feat = self.teacher.get_intermediate_layers(x)[0][0].cpu().numpy()
                fg = torch.from_numpy(mask_from_teacher(feat).reshape(32, 32))
            self._foreground_masks[key] = fg.bool()
        return self._foreground_masks[key].to(self.device)

    @torch.no_grad()
    def _prefix(self, rgb):
        h, w = rgb.shape[:2]
        padded = np.pad(rgb, ((0, -h % PATCH), (0, -w % PATCH), (0, 0)), mode="reflect")
        x = self.student.prepare_tokens_with_masks(tensor(padded)[None].to(self.device))
        for block in self.student.blocks[:PREFIX]:
            x = block(x)
        return x

    def _tail(self, model, x):
        for block in model.blocks[PREFIX:]:
            if torch.is_grad_enabled() and model is self.student and next(block.parameters()).requires_grad:
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = block(x)
        return model.norm(x)[0, 1 + model.num_register_tokens:].float()

    @torch.no_grad()
    def bank(self, ref_paths):
        if len(ref_paths) != 2 or len(set(ref_paths)) != 2:
            raise ValueError("The native continuation requires two distinct normal references")
        vectors = []
        for path in ref_paths:
            missing = [i for i in range(8) if (path, i) not in self._reference_prefixes]
            views = augment_image(native_rgb(path)) if missing else None
            for i in range(8):
                key = (path, i)
                if key not in self._reference_prefixes:
                    self._reference_prefixes[key] = self._prefix(views[i]).cpu()
                    if len(self._reference_prefixes) > 48:
                        self._reference_prefixes.popitem(last=False)
                self._reference_prefixes.move_to_end(key)
                x = self._reference_prefixes[key].to(self.device)
                vectors.append(self._tail(self.student, x))
        return F.normalize(torch.cat(vectors), dim=-1).detach()

    def query(self, row, bank, power, *, supervision=False):
        if power not in (1, 2):
            raise ValueError("Expected power one or two")
        rgb = native_rgb(row.image)
        h, w = rgb.shape[:2]
        grid = (math.ceil(h / PATCH), math.ceil(w / PATCH))
        prefix = self._prefix(rgb)
        features = self._tail(self.student, prefix)
        foreground = project_foreground(self.foreground32(row), grid, (h, w))
        distances = patch_distances(features[None], bank).reshape(grid)
        values = distances if power == 1 else distances.clamp_min(0).square()
        heatmap = differentiable_map(values, foreground, (h, w), self.kernels)
        coverage = preserve = None
        if supervision:
            coverage = mask_coverage(row, (h, w), grid, self.device)
            if row.label == "normal":
                with torch.no_grad():
                    teacher_features = self._tail(self.teacher, prefix)
                drift = (1 - F.cosine_similarity(features, teacher_features, dim=-1)).reshape(grid)
                preserve = (drift * foreground).sum() / foreground.sum().clamp_min(1)
        return Query(distances, foreground, heatmap, image_score(heatmap, power), coverage, preserve)

    def pair_loss(self, normal, anomaly, bank, midpoint, power):
        good = self.query(normal, bank, power, supervision=True)
        bad = self.query(anomaly, bank, power, supervision=True)
        image = F.softplus((good.score - bad.score) / .05)
        # Real-mask BCE uses raw cosine distance in both arms, as in the original D8.
        neg_losses = []
        for item in (good, bad):
            neg = (1 - item.coverage) * item.foreground
            logits = (item.distances - midpoint) / .05
            neg_losses.append((F.softplus(logits) * neg).sum() / neg.sum().clamp_min(1e-6))
        pos = bad.coverage * bad.foreground
        pos_loss = (F.softplus(-(bad.distances - midpoint) / .05) * pos).sum() / pos.sum().clamp_min(1e-6)
        mask_loss = .5 * (pos_loss + torch.stack(neg_losses).mean())
        return image, mask_loss, good.preserve
