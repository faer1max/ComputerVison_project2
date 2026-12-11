"""Fit controlled AnomalyCLIP prompt and free-prototype arms."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
from uuid import uuid4

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .clip_model import text_features
else:
    from clip_model import text_features


CHECKPOINTS = (0, 30, 60, 120, 180)
LEARNING_RATE = 1e-4
BETAS = (0.5, 0.999)
PAIRS_PER_BATCH = 4
TEMPERATURE = 0.07
LOCAL_WEIGHT = 4.0
FORMAT_VERSION = 1
PARAMETER_COUNTS = {"soft": (18_432, 24_576), "free": (2 * 768,)}


def _training_batches(rows, seed, steps):
    groups = defaultdict(lambda: {"normal": [], "anomaly": []})
    for row in rows:
        groups[row["object"]][row["label"]].append(row)
    if not groups or any(not all(classes.values()) for classes in groups.values()):
        raise ValueError("Every source product must have normal and anomalous training images")

    rng = random.Random(seed)
    batches = []
    while len(batches) < steps:
        epoch = []
        for product, classes in sorted(groups.items()):
            anomaly = sorted(classes["anomaly"], key=lambda row: str(row["image"]))
            normal = sorted(classes["normal"], key=lambda row: str(row["image"]))
            rng.shuffle(anomaly)
            count = math.ceil(len(anomaly) / PAIRS_PER_BATCH) * PAIRS_PER_BATCH
            normals = []
            while len(normals) < count:
                rng.shuffle(normal)
                normals.extend(normal)
            for offset in range(0, count, PAIRS_PER_BATCH):
                positives = [anomaly[i % len(anomaly)] for i in range(offset, offset + PAIRS_PER_BATCH)]
                negatives = normals[offset:offset + PAIRS_PER_BATCH]
                epoch.append((product, negatives + positives))
        rng.shuffle(epoch)
        batches.extend(epoch)
    return batches[:steps]


def _parameters(arm, learner, initial):
    learner.requires_grad_(False)
    if arm == "free":
        parameters = {"prototypes": nn.Parameter(initial.detach().clone())}
        counts = (parameters["prototypes"].numel(),)
    else:
        parameters = {"ctx_pos": learner.ctx_pos, "ctx_neg": learner.ctx_neg}
        deep = {f"compound_prompts_text.{i}": prompt for i, prompt in enumerate(learner.compound_prompts_text)}
        counts = (sum(p.numel() for p in parameters.values()), sum(p.numel() for p in deep.values()))
        parameters.update(deep)
        for parameter in parameters.values():
            parameter.requires_grad_(True)
    if counts != PARAMETER_COUNTS[arm]:
        raise ValueError(f"{arm} parameter counts {counts} do not match {PARAMETER_COUNTS[arm]}")
    return parameters


def _loss(global_features, patch_features, labels, masks, prototypes):
    global_features = F.normalize(global_features.detach().float(), dim=-1)
    patch_features = F.normalize(patch_features.detach().float(), dim=-1)
    image_logits = global_features @ prototypes.T / TEMPERATURE
    image_loss = F.cross_entropy(image_logits, labels)

    batch_size, num_patches, _ = patch_features.shape
    side = math.isqrt(num_patches)
    if side * side != num_patches:
        raise ValueError(f"Expected a square patch grid, got {num_patches} patches")
    patch_logits = patch_features @ prototypes.T / TEMPERATURE
    probabilities = patch_logits.softmax(dim=-1).transpose(1, 2).reshape(batch_size, 2, side, side)
    probabilities = F.interpolate(probabilities, size=masks.shape[-2:], mode="bilinear", align_corners=False)

    mask = masks > 0.5
    targets = torch.stack((~mask, mask), dim=1).to(probabilities.dtype)
    # The upstream focal loss clips binary one-hot targets to [1e-5, 1 - 1e-5].
    epsilon = 1e-5
    true_probability = (probabilities * targets).sum(dim=1)
    pt = true_probability * (1 - 2 * epsilon) + 2 * epsilon
    focal = (-((1 - pt).square()) * pt.log()).mean()

    intersection = (probabilities * targets).sum(dim=(2, 3))
    area = probabilities.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice_bg, dice_fg = (1 - (2 * intersection + 1) / (area + 1)).mean(dim=0).unbind()
    total = image_loss + LOCAL_WEIGHT * (focal + dice_bg + dice_fg)
    return total, (image_loss, focal, dice_bg, dice_fg)


def _atomic_write(path, write):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fit(arm, seed, model, learner, train_rows, batch_fn, validation_fn, directory):
    """Train an arm and return the CPU prototypes selected on source validation.

    ``directory`` belongs to one arm, source fold and seed. The caller loads the
    same base learner for every fit and passes frozen visual features via batch_fn.
    """
    if arm not in PARAMETER_COUNTS:
        raise ValueError(f"Unknown trainable arm {arm!r}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    batches = _training_batches(train_rows, seed, CHECKPOINTS[-1])
    batch_paths = [
        (product, [(str(row["image"]), str(row.get("mask"))) for row in rows])
        for product, rows in batches
    ]
    signature = hashlib.sha256(json.dumps(batch_paths, ensure_ascii=False).encode()).hexdigest()
    configuration = {
        "version": FORMAT_VERSION,
        "arm": arm,
        "seed": seed,
        "schedule_sha256": signature,
        "checkpoints": CHECKPOINTS,
        "learning_rate": LEARNING_RATE,
        "betas": BETAS,
        "temperature": TEMPERATURE,
        "local_weight": LOCAL_WEIGHT,
    }

    def checkpoint_path(step):
        return directory / f"checkpoint_{step:03d}.pt"

    metrics = []
    history = []
    start = 0
    last = None
    for step in CHECKPOINTS:
        path = checkpoint_path(step)
        if not path.exists():
            break
        last = torch.load(path, map_location="cpu", weights_only=True)
        if last["configuration"] != configuration or last["step"] != step:
            raise ValueError(f"Checkpoint configuration does not match this fit: {path}")
        metrics.append(last["validation"])
        start = step
    if any(checkpoint_path(step).exists() for step in CHECKPOINTS[len(metrics):]):
        raise ValueError(f"Missing an earlier checkpoint in {directory}")

    # A fully fitted arm only needs the saved validation scores and prototypes.
    if start < CHECKPOINTS[-1] or last is None:
        model.requires_grad_(False).eval()
        learner.eval()
        with torch.no_grad():
            initial = text_features(model, learner, "P0").float()
        if initial.shape != (2, 768):
            raise ValueError(f"Expected two 768-dimensional P0 prototypes, got {tuple(initial.shape)}")
        parameters = _parameters(arm, learner, initial)
        optimizer = torch.optim.Adam(parameters.values(), lr=LEARNING_RATE, betas=BETAS)

        def current_prototypes():
            raw = text_features(model, learner, "P0") if arm == "soft" else parameters["prototypes"]
            return F.normalize(raw.float(), dim=-1)

        if last is not None:
            with torch.no_grad():
                for name, parameter in parameters.items():
                    parameter.copy_(last["trainable_state"][name])
            optimizer.load_state_dict(last["optimizer_state"])
            history = last["history"]
        started = time.perf_counter()

        @torch.no_grad()
        def save(step):
            prototypes = current_prototypes()
            score = float(validation_fn(prototypes))
            if not math.isfinite(score):
                raise ValueError(f"Nonfinite source validation score at {arm}/{seed} step {step}: {score}")
            validation = {"step": step, "validation_score": score}
            state = {
                "configuration": configuration,
                "step": step,
                "prototypes": prototypes.detach().cpu(),
                "validation": validation,
                "trainable_state": {name: param.detach().cpu() for name, param in parameters.items()},
                "optimizer_state": optimizer.state_dict(),
                "history": history,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _atomic_write(checkpoint_path(step), lambda path: torch.save(state, path))
            metrics.append(validation)
            print(f"{arm}/{seed} step {step}: source validation={score:.6f}", flush=True)

        if last is None:
            save(0)
        for step in range(start + 1, CHECKPOINTS[-1] + 1):
            product, rows = batches[step - 1]
            with torch.no_grad():
                batch = batch_fn(rows)
            optimizer.zero_grad(set_to_none=True)
            total, parts = _loss(*batch, current_prototypes())
            total.backward()
            if step == start + 1:
                for name, parameter in parameters.items():
                    grad = parameter.grad
                    if grad is None or not grad.isfinite().all() or not grad.any():
                        raise RuntimeError(f"Missing, zero or nonfinite gradient for {arm}/{seed}: {name}")
            values = torch.stack((total, *parts)).detach().tolist()
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError(f"Nonfinite training loss at {arm}/{seed} step {step}: {values}")
            optimizer.step()
            history.append(dict(zip(("loss", "image_ce", "focal", "dice_bg", "dice_fg"), values),
                                step=step, object=product))
            if step in CHECKPOINTS:
                save(step)

    best = max(metrics, key=lambda record: (record["validation_score"], -record["step"]))
    path = checkpoint_path(best["step"])
    selection = {"arm": arm, "seed": seed, **best, "file": path.name, "checkpoints": metrics}
    _atomic_write(directory / "best.json", lambda p: p.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8"))
    return torch.load(path, map_location="cpu", weights_only=True)["prototypes"]
