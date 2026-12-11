"""Paired native-resolution D8 continuation. Training and model selection use fold B only."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/cross_category_study"))
os.environ.setdefault("XFORMERS_DISABLED", "1")

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from PIL import Image
from sklearn.metrics import roc_auc_score

from compare_d8_resolution import native_map
from dino_real_data import GROUPS, FrozenCache, common, datasets
from dino_real_metrics import mask_for, ranking_metrics
from native_ops import NativeOps, make_models
from run_dino_real import json_write, load_json, log, restore, training_batches


BASE = ROOT / "outputs/part3/dino_real_4060/B/D8-101/step-180.pt"
DEFAULT_OUT = ROOT / "outputs/part3/native_d8_continuation"
ANCHORS = ROOT / "outputs/part3/d8_native_fryum_readout/scores"
SOURCE = GROUPS["B"]
LR = 5e-6
SEED = 101
MARKS = (0, 10, 20, 40, 60)


def atomic_csv(frame, path):
    pending = path.with_suffix(".csv.pending")
    frame.to_csv(pending, index=False)
    pending.replace(path)


@torch.no_grad()
def midpoints(teacher_ops, data, folder, smoke):
    """Use raw, frozen-teacher native distances on source training normals, once for both arms."""
    dest = folder / "native_midpoints.json"
    with FileLock(str(dest) + ".lock"):
        if dest.is_file():
            return load_json(dest)
        result = {}
        for category in SOURCE:
            item = data[category]
            bank = teacher_ops.bank(item["refs"][42])
            normal = item["train"].query("label == 'normal'")
            if smoke:
                normal = normal.head(2)
            values = []
            for row in normal.itertuples():
                query = teacher_ops.query(row, bank, 1)
                values.append(query.distances[query.foreground].cpu().numpy())
            result[category] = float(np.quantile(np.concatenate(values), .95, method="higher"))
            log(f"Raw patch midpoint {category} = {result[category]:.6f}")
        json_write(dest, result)
        return result


def source_rows(item, smoke):
    holdout = item["holdout"]
    calibration = item["calibration"]
    if smoke:
        normal = holdout.query("label == 'normal'").head(2)
        small = [r.image for r in holdout.query("label == 'anomaly'").itertuples()
                 if 0 < mask_for(r.mask).mean() <= .01][:2]
        holdout = pd.concat([normal, holdout[holdout.image.isin(small)]])
        calibration = calibration.head(2)
    assert set(calibration.image).isdisjoint(holdout.image)
    return pd.concat([calibration.assign(part="cal"), holdout.assign(part="holdout")])


@torch.no_grad()
def validate(ops, data, folder, step, smoke):
    details = []
    metrics = {}
    for category in SOURCE:
        item = data[category]
        bank = ops.bank(item["refs"][42])
        records = []
        for i, row in enumerate(source_rows(item, smoke).itertuples()):
            query = ops.query(row, bank, 2)
            heat = query.heatmap.cpu().numpy()
            score = float(query.score)
            if step == 0 and i == 0:
                with Image.open(common.DATA_ROOT / row.image) as im:
                    width, height = im.size
                fg = ops.foreground32(row).reshape(1, 1, 32, 32)
                reference = native_map(query.distances.clamp_min(0).square(), fg, height, width)
                np.testing.assert_allclose(heat, reference, atol=5e-7, rtol=3e-5)
            mask = mask_for(row.mask) if row.label == "anomaly" else None
            small = mask is not None and 0 < mask.mean() <= .01
            pixel_ap = ranking_metrics(heat[mask], np.sort(heat[~mask]))[1] if small else None
            records.append(dict(category=category, image=row.image, part=row.part, label=row.label,
                                score=score, small=small, small_pixel_ap=pixel_ap))
        frame = pd.DataFrame(records)
        category_metrics = {}
        if step == 0:
            archive = pd.read_csv(ANCHORS / f"{category}-holdout-42.csv")
            ref = archive[(archive.p == 2) & (archive.f == .003)].set_index("image").score
            reference = ref.loc[frame.image].to_numpy()
            error = np.abs(frame.score.to_numpy() - reference)
            category_metrics["archive_max_score_abs_error"] = float(error.max())
            # Absolute error accommodates GPU/attention backend roundoff at distances near zero.
            np.testing.assert_allclose(frame.score, reference, atol=3e-5, rtol=2e-3)
        threshold = float(np.quantile(frame.loc[frame.part == "cal", "score"], .95, method="higher"))
        held = frame[frame.part == "holdout"]
        normal = held.label == "normal"
        subset = held[normal | held.small]
        category_metrics.update(
            q95=threshold, small_auc=float(roc_auc_score(subset.small, subset.score)),
            image_auc=float(roc_auc_score(~normal, held.score)),
            small_pixel_ap=float(held.loc[held.small, "small_pixel_ap"].mean()),
            small_tpr=float((held.loc[held.small, "score"] > threshold).mean()),
            fpr=float((held.loc[normal, "score"] > threshold).mean()),
            normal=int(normal.sum()), small=int(held.small.sum()),
        )
        metrics[category] = category_metrics
        details.append(frame)
    atomic_csv(pd.concat(details), folder / f"source-{step:03d}.csv")
    macro = {key: float(np.mean([m[key] for m in metrics.values()]))
             for key in ("small_auc", "image_auc", "small_pixel_ap", "small_tpr", "fpr")}
    result = dict(step=step, checkpoint=f"step-{step:03d}.pt", selection=macro["small_auc"],
                  macro=macro, categories=metrics)
    json_write(folder / f"source-{step:03d}.json", result)
    log(f"Source +{step}: {macro}")
    return result


def save(path, student, optimizer, step, history, run_config):
    weights = {k: v.detach().cpu() for k, v in student.named_parameters() if v.requires_grad}
    state = dict(params=weights, optimizer=optimizer.state_dict(), step=step, history=history,
                 config=run_config, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    pending = path.with_suffix(".pt.pending")
    torch.save(state, pending)
    pending.replace(path)


def update(ops, model, optimizer, batch, refs, midpoint, power, verify_gradient, smoke):
    category, normal, anomaly = batch
    if smoke:
        normal, anomaly = normal.head(1), anomaly.head(1)
    bank = ops.bank(refs)
    assert not bank.requires_grad
    optimizer.zero_grad(set_to_none=True)
    sums = torch.zeros(3, device=bank.device)
    pair_count = len(normal)
    image_gradient = None
    for i, (good, bad) in enumerate(zip(normal.itertuples(), anomaly.itertuples())):
        image_loss, mask_loss, preserve_loss = ops.pair_loss(good, bad, bank, midpoint, power)
        if verify_gradient and i == 0:
            # This specifically tests the image readout's path through smoothing, top-k, and square root.
            last_qkv = model.blocks[-1].attn.qkv.weight
            grad, = torch.autograd.grad(image_loss, last_qkv, retain_graph=True)
            image_gradient = float(grad.norm())
            if not np.isfinite(image_gradient) or image_gradient <= 0:
                raise RuntimeError(f"Invalid image-loss gradient at last QKV: {image_gradient}")
        loss = image_loss + mask_loss + .1 * preserve_loss
        (loss / pair_count).backward()
        sums += torch.stack([image_loss, mask_loss, preserve_loss]).detach() / pair_count
    params = [p for p in model.parameters() if p.requires_grad]
    grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    image, mask, preserve = sums.cpu().tolist()
    row = dict(category=category, pairs=pair_count, image_loss=image, mask_loss=mask,
               preserve_loss=preserve, loss=image + mask + .1 * preserve, grad=float(grad))
    if image_gradient is not None:
        row["image_gradient_check"] = image_gradient
    return row


def fit(args, root, folder):
    smoke = args.smoke
    marks = (0, 1) if smoke else MARKS
    power = {"B": 1, "C": 2}[args.arm]
    config = dict(base_sha256=hashlib.sha256(args.base.read_bytes()).hexdigest(),
                  source="B", seed=SEED, arm=args.arm, train_power=power, eval_power=2,
                  lr=LR, marks=list(marks), top_fraction=.003, q=.95, ref=42, smoke=smoke)
    manifest = folder / "config.json"
    if manifest.exists() and load_json(manifest) != config:
        raise RuntimeError(f"Configuration mismatch at {manifest}")
    json_write(manifest, config)
    if (folder / "selected.json").exists():
        log(f"Already complete: {folder}")
        return
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = datasets()
    student, teacher = make_models(args.base)
    cache = FrozenCache(args.foreground_cache) if args.foreground_cache else None
    ops = NativeOps(student, teacher, cache)
    fixed_ops = NativeOps(teacher, teacher, cache)
    thresholds = midpoints(fixed_ops, data, root, smoke)
    del fixed_ops
    params = [p for p in student.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 7100928
    optimizer = torch.optim.Adam(params, lr=LR)
    existing = sorted(folder.glob("step-*.pt"))
    start = 0
    history = []
    if existing:
        state = restore(existing[-1], student)
        if state["config"] != config:
            raise ValueError("Saved checkpoint and current experiment disagree")
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, history = state["step"], state["history"]
        del state
    else:
        save(folder / "step-000.pt", student, optimizer, 0, history, config)
    if not (folder / f"source-{start:03d}.json").exists():
        validate(ops, data, folder, start, smoke)
    for step, batch in enumerate(training_batches(data, "B", SEED, smoke=False), 1):
        if step <= start:
            continue
        if step > marks[-1]:
            break
        now = time.monotonic()
        category = batch[0]
        info = update(ops, student, optimizer, batch, data[category]["refs"][42],
                      thresholds[category], power, step == 1, smoke)
        info.update(step=step, seconds=time.monotonic() - now)
        history.append(info)
        log(f"{args.arm} +{step}: loss={info['loss']:.5f}, {info['seconds']:.1f}s")
        if step in marks:
            save(folder / f"step-{step:03d}.pt", student, optimizer, step, history, config)
            atomic_csv(pd.DataFrame(history), folder / "training.csv")
            validate(ops, data, folder, step, smoke)
    records = [load_json(folder / f"source-{s:03d}.json") for s in marks]
    # Explicit tie break in favour of less additional training.
    selected = max(records, key=lambda r: (r["selection"], -r["step"]))
    atomic_csv(pd.DataFrame(history), folder / "training.csv")
    json_write(folder / "selected.json", selected)
    log(f"{args.arm} selected +{selected['step']} by source macro small-defect image AUROC")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("B", "C"), required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--foreground-cache", type=Path, help="Optional original frozen_features cache")
    parser.add_argument("--smoke", action="store_true", help="Isolated single-update smoke with a small validation subset")
    args = parser.parse_args()
    root = args.output / "smoke" if args.smoke else args.output
    folder = root / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "training.lock"), timeout=0):
        fit(args, root, folder)


if __name__ == "__main__":
    main()
