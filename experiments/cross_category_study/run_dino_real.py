"""Run the isolated, real-label DINOv2 study on one local CUDA device."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("XFORMERS_DISABLED", "1")

from dino_real_data import (FRACTIONS, GROUPS, REF_SEEDS, ROOT, WEIGHTS, FrozenCache, adapt, datasets,
                            encode_tail, kcenter_indices, new_encoder, patch_distances, reference_bank,
                            score_maps, smooth_for_training)
from dino_real_metrics import annotations, apply_calibration, evaluate, ranking_metrics, scores

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ARMS = {"D1": (1, 4, 1, .1, 1.), "D2": (1, 16, 1, .1, 1.), "D3": (4, 16, 1, .1, 1.),
        "D4": (1, 0, 1, .1, 1.), "D5": (4, 16, 1, 0., 1.), "D6": (4, 16, 4, .1, 1.),
        "D7": (4, 16, 1, .1, 0.), "D8": (4, 0, 1, .1, 1.)}
PARAMS = dict(D1=6144, D2=24576, D3=98304, D4=1775232, D5=98304, D6=98304, D7=98304, D8=7100928)
CHECKPOINTS = (0, 30, 60, 120, 180)
SEEDS = (101, 102, 103)
LR = 3e-5


def json_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(pending, path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def image_batch(rows, size=4):
    for start in range(0, len(rows), size):
        yield rows.iloc[start:start + size]


@torch.no_grad()
def extracted(model, prefix, cache, rows):
    key = "teacher" if model is None else str(prefix)
    for batch in image_batch(rows):
        values = cache.get(batch.image, [key, "foreground"])
        features = values[key] if model is None else encode_tail(model, values[key], prefix)
        yield features, values["foreground"]


@torch.no_grad()
def predictions(model, prefix, cache, rows, bank):
    return np.concatenate([(patch_distances(z, bank) * foreground).cpu().numpy()
                           for z, foreground in extracted(model, prefix, cache, rows)])


def pc_kernel():
    index = torch.arange(-16, 17, dtype=torch.float64, device="cuda")
    values = torch.exp(-.5 * (index / 4).square())
    values = (values / values.sum()).float()
    return values.view(1, 1, 1, 33), values.view(1, 1, 33, 1)


def check_implementations(teacher, cache, data):
    sample = data["candle"]["holdout"].iloc[:2]
    frozen = cache.get(sample.image, ["teacher", "8", "11"])
    with torch.no_grad():
        for prefix in (8, 11):
            torch.testing.assert_close(encode_tail(teacher, frozen[str(prefix)], prefix), frozen["teacher"],
                                       atol=1e-4, rtol=2e-4)
    rng = np.random.default_rng(101)
    patch = rng.random((2, 1024), dtype=np.float32)
    predicted = smooth_for_training(torch.from_numpy(patch).cuda(), *pc_kernel()).cpu().numpy()
    original = score_maps(patch)
    np.testing.assert_allclose(predicted, original.reshape(2, -1), rtol=1e-6, atol=2e-6)
    for fraction in FRACTIONS:
        np.testing.assert_allclose(scores(predicted.reshape(-1, 448, 448), fraction), scores(original, fraction),
                                   rtol=0, atol=2e-6)
    p, n = np.array([0., .3, .5, .5]), np.array([0., .1, .3, .6])
    observed = ranking_metrics(p, n)
    y = [1] * len(p) + [0] * len(n)
    np.testing.assert_allclose(observed, [roc_auc_score(y, np.r_[p, n]), average_precision_score(y, np.r_[p, n])])
    log("Frozen prefix, differentiable vs. Part 2 map, and tied-score metrics checks passed")


def source_lock(cache, data, group, directory):
    path = directory / "source_lock.json"
    if path.exists():
        return load_json(path)
    fraction_scores = {str(f): {} for f in FRACTIONS}
    backgrounds = {}
    for category in GROUPS[group]:
        rows = data[category]
        bank = reference_bank(None, None, cache, rows["refs"][42])
        heldout = rows["holdout"]
        maps = score_maps(predictions(None, None, cache, heldout, bank))
        y = heldout.label.eq("anomaly")
        for f in FRACTIONS:
            fraction_scores[str(f)][category] = float(roc_auc_score(y, scores(maps, f)))
        normal = rows["train"].query("label == 'normal'")
        distances = []
        for features, foreground in extracted(None, None, cache, normal):
            distances.append(patch_distances(features, bank)[foreground].cpu().numpy())
        backgrounds[category] = float(np.quantile(np.concatenate(distances), .95, method="higher"))
    fraction = max(FRACTIONS, key=lambda f: (np.mean(list(fraction_scores[str(f)].values())),
                                             -abs(math.log(f / .01))))
    result = dict(fraction=fraction, candidates=fraction_scores, pixel_logit_midpoints=backgrounds)
    json_write(path, result)
    log(f"Source {group}: G0 locked f={100*fraction:g}%")
    return result


def training_batches(data, group, seed, smoke):
    rng = np.random.default_rng(seed)
    for _ in range(1 if smoke else 3):
        schedule = []
        for category in GROUPS[group]:
            rows = data[category]["train"]
            anomaly = rows[rows.label == "anomaly"].reset_index(drop=True)
            normal = rows[rows.label == "normal"].reset_index(drop=True)
            indices = rng.permutation(len(anomaly))
            repeat = math.ceil(len(anomaly) / len(normal))
            normal_indices = np.concatenate([rng.permutation(len(normal)) for _ in range(repeat)])
            for start in range(0, len(indices), 4):
                schedule.append((category, normal.iloc[normal_indices[start:start + 4]],
                                 anomaly.iloc[indices[start:start + 4]]))
        for index in rng.permutation(len(schedule)):
            yield schedule[index]
            if smoke:
                return


def losses(features, bank, foreground, teacher, masks, kernels, n, f, midpoint, weights):
    neighbors, preserve_weight, mask_weight = weights
    distances = patch_distances(features, bank, neighbors)
    heatmap = smooth_for_training(distances * foreground, *kernels)
    count = math.ceil(f * 448 * 448)
    image = heatmap.topk(count, dim=1, sorted=False).values.mean(dim=1)
    image_loss = F.softplus((image[:n] - image[n:]) / .05).mean()
    if mask_weight:
        coverage = F.avg_pool2d(masks[:, None].float(), kernel_size=14).flatten(1)
        logits = (distances - midpoint) / .05
        pos = coverage * foreground
        neg = (1 - coverage) * foreground
        pos_loss = (F.softplus(-logits) * pos).sum(dim=1) / pos.sum(dim=1).clamp_min(1e-6)
        neg_loss = (F.softplus(logits) * neg).sum(dim=1) / neg.sum(dim=1).clamp_min(1e-6)
        mask_loss = .5 * (pos_loss[n:].mean() + neg_loss.mean())
    else:
        mask_loss = image_loss.new_zeros(())
    if preserve_weight:
        difference = 1 - F.cosine_similarity(features[:n], teacher[:n], dim=-1)
        preserve = (difference * foreground[:n]).sum() / foreground[:n].sum().clamp_min(1)
    else:
        preserve = image_loss.new_zeros(())
    return image_loss, mask_loss, preserve


def take_step(model, optimizer, prefix, cache, references, batch, lock, kernels, weights, micro):
    category, normal, anomaly = batch
    bank = reference_bank(model, prefix, cache, references[category]["refs"][42], amp=True)
    optimizer.zero_grad(set_to_none=True)
    stats = torch.zeros(3, device="cuda")
    for offset in range(0, len(normal), micro):
        clean = normal.iloc[offset:offset + micro]
        bad = anomaly.iloc[offset:offset + micro]
        rows = pd.concat((clean, bad))
        n = len(clean)
        values = cache.get(rows.image, [str(prefix), "teacher", "foreground"])
        label = torch.from_numpy(np.stack(annotations(rows))).cuda() if weights[2] else None
        with torch.autocast("cuda", torch.bfloat16):
            features = encode_tail(model, values[str(prefix)], prefix)
        image_loss, mask_loss, preserve = losses(features, bank, values["foreground"], values["teacher"], label,
                                                 kernels, n, lock["fraction"], lock["pixel_logit_midpoints"][category], weights)
        scale = n / len(normal)
        objective = image_loss + weights[2] * mask_loss + weights[1] * preserve
        (objective * scale).backward()
        stats += torch.stack((image_loss, mask_loss, preserve)).detach() * scale
    gradient = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                              error_if_nonfinite=True)
    optimizer.step()
    numbers = stats.cpu().tolist()
    return dict(image_loss=numbers[0], mask_loss=numbers[1], preserve_loss=numbers[2], gradient=float(gradient))


@torch.no_grad()
def validation(model, prefix, cache, data, group, fraction):
    result = {}
    for category in GROUPS[group]:
        rows = data[category]["holdout"]
        bank = reference_bank(model, prefix, cache, data[category]["refs"][42])
        outputs, drift = [], []
        for batch in image_batch(rows):
            z, foreground = next(extracted(model, prefix, cache, batch))
            outputs.append((patch_distances(z, bank) * foreground).cpu().numpy())
            normal = batch.label.eq("normal").to_numpy()
            if normal.any():
                teacher = cache.get(batch.image, ["teacher"])["teacher"]
                valid = foreground & torch.from_numpy(normal).cuda()[:, None]
                delta = 1 - F.cosine_similarity(z, teacher, dim=-1)
                drift.append(delta[valid].cpu().numpy())
        result[category], _ = evaluate(rows, score_maps(np.concatenate(outputs)), fraction)
        result[category]["feature_drift_p95"] = float(np.quantile(np.concatenate(drift), .95))
    selection = float(np.mean([.5 * (v["image_auroc"] + v["pixel_auroc"]) for v in result.values()]))
    return dict(selection=selection, categories=result)


def save_checkpoint(path, model, optimizer, step, arm, group, seed, history):
    pending = path.with_suffix(".pending")
    params = {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad}
    torch.save(dict(params=params, optimizer=optimizer.state_dict(), step=step, arm=arm, source=group, seed=seed,
                    config=ARMS[arm], lr=LR, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                    steps=history), pending)
    os.replace(pending, path)


def restore(path, model):
    state = torch.load(path, map_location="cpu", weights_only=True)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state["params"].items():
            parameters[name].copy_(value)
    return state


def fit(cache, data, group, seed, arm, directory, lock, smoke, micro):
    step_marks = (0, 1) if smoke else CHECKPOINTS
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / "selected.json"
    if completed.exists():
        return load_json(completed)["step"]
    torch.manual_seed(seed)
    blocks, rank, *weights = ARMS[arm]
    model = new_encoder()
    prefix = adapt(model, blocks, rank)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == PARAMS[arm]
    optimizer = torch.optim.Adam(trainable, lr=LR, fused=True)
    previous = sorted(directory.glob("step-*.pt"))
    start = 0
    history = []
    if previous:
        state = restore(previous[-1], model)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["step"]
        history = state["steps"]
    log(f"Fit {group}/{seed}/{arm} from step {start}, {PARAMS[arm]:,} parameters")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def save_and_validate(step):
        path = directory / f"step-{step:03d}.pt"
        curve = path.with_suffix(".json")
        if not path.exists():
            save_checkpoint(path, model, optimizer, step, arm, group, seed, history)
        if not curve.exists():
            value = validation(model, prefix, cache, data, group, lock["fraction"])
            value.update(step=step, elapsed_seconds=time.perf_counter()-started,
                         peak_gpu_bytes=torch.cuda.max_memory_allocated())
            json_write(curve, value)
            log(f"  checkpoint {step}: source selection={value['selection']:.6f}, "
                f"peak allocated {value['peak_gpu_bytes']/1024**3:.2f} GiB")

    save_and_validate(start)
    kernels = pc_kernel()
    for step, batch in enumerate(training_batches(data, group, seed, smoke), 1):
        if step <= start:
            continue
        numbers = take_step(model, optimizer, prefix, cache, data, batch, lock, kernels, weights, micro)
        history.append(dict(step=step, category=batch[0], **numbers))
        if step in step_marks:
            save_and_validate(step)
    metrics = [load_json(directory / f"step-{step:03d}.json") for step in step_marks]
    selected = max(metrics, key=lambda row: (row["selection"], -row["step"]))
    json_write(completed, selected)
    return selected["step"]


def final_eval(cache, data, group, arm, seed, fitting, output, fraction, smoke, checkpoint=None):
    target = "B" if group == "A" else "A"
    ref_seeds = (42,) if smoke else REF_SEEDS
    sizes = (1, 4, 8) if arm in ("D0", "D3", "D8") else (1,)
    model, prefix = None, None
    if arm != "D0":
        model = new_encoder()
        prefix = adapt(model, *ARMS[arm][:2])
        if checkpoint is None:
            step = load_json(fitting / "selected.json")["step"]
            checkpoint = fitting / f"step-{step:03d}.pt"
        restore(checkpoint, model)
    for category in GROUPS[target]:
        root = output / group / role(arm, seed) / category
        keys = [(ref, compression, root / f"ref-{ref}-x{compression}.json")
                for ref in ref_seeds for compression in sizes]
        if all(path.exists() for _, _, path in keys):
            continue
        sets = data[category]
        joined = pd.concat((sets["test"], sets["calibration"]))
        banks = {}
        bank_info = {}
        for ref in ref_seeds:
            active = [compression for seed_ref, compression, path in keys if seed_ref == ref and not path.exists()]
            if not active:
                continue
            bank = reference_bank(model, prefix, cache, sets["refs"][ref])
            order = kcenter_indices(bank, len(bank) // 4) if any(size > 1 for size in active) else None
            for compression in active:
                used = bank if compression == 1 else bank[order[:len(bank) // compression]]
                banks[ref, compression] = used
                bank_info[ref, compression] = dict(bank_bytes=used.numel() * used.element_size(), search_seconds=0.)
        patches = {key: [] for key in banks}
        for features, foreground in extracted(model, prefix, cache, joined):
            for key, bank in banks.items():
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                patch = patch_distances(features, bank) * foreground
                end.record()
                patches[key].append(patch.cpu().numpy())
                bank_info[key]["search_seconds"] += begin.elapsed_time(end) / 1000
        for ref, compression, path in keys:
            key = (ref, compression)
            if key not in patches:
                continue
            patch = np.concatenate(patches[key])
            n = len(sets["test"])
            metrics, scores_test = evaluate(sets["test"], score_maps(patch[:n]), fraction, full=True)
            metrics.update(apply_calibration(sets["test"], scores_test, patch[n:], fraction))
            metrics.update(bank_info[key], search_ms_per_image=1000*bank_info[key]["search_seconds"]/len(joined),
                           source_group=group, category=category, arm=arm, training_seed=seed,
                           reference_seed=ref, compression=compression, top_fraction=fraction)
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.savez_compressed(stream, patch=patch, images=joined.image.to_numpy(dtype=str),
                                    test_scores=scores_test, test_count=n)
            os.replace(pending, path.with_suffix(".npz"))
            json_write(path, metrics)
        log(f"Target {group}/{role(arm, seed)}/{category} scored")


def role(arm, seed):
    return arm if seed is None else f"{arm}-{seed}"


def limit_data_for_smoke(data):
    for category, split in data.items():
        for subset, count in (("train", 4), ("holdout", 2), ("test", 2)):
            split[subset] = pd.concat([split[subset][split[subset].label == label].head(count)
                                       for label in ("normal", "anomaly")])
        split["calibration"] = split["calibration"].head(2)


def setup(out, data, smoke, arms, seeds, micro):
    fields = ["image", "label", "mask"]
    with WEIGHTS.open("rb") as stream:
        weight_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(smoke=smoke, arms=list(arms), seeds=list(seeds), lr=LR, micro=micro,
                    checkpoints=[0, 1] if smoke else list(CHECKPOINTS),
                    weights_sha256=weight_hash,
                    data={k: {**{s: v[s][fields].fillna("").to_dict("records") for s in
                                 ("train", "holdout", "test", "calibration")},
                              "refs": {str(seed): ref for seed, ref in v["refs"].items()}}
                          for k, v in data.items()})
    metadata = out / "manifest.json"
    if metadata.exists() and load_json(metadata) != manifest:
        raise RuntimeError(f"Existing run manifest differs: {metadata}")
    json_write(metadata, manifest)
    cache = FrozenCache(out / "frozen_features")
    teacher = new_encoder()
    for category, split in data.items():
        cache.fill(teacher, [*split["test"].image, *split["calibration"].image, *split["train"].image,
                            *split["holdout"].image])
        cache.fill(teacher, [image for ref in (REF_SEEDS[:1] if smoke else REF_SEEDS)
                             for image in split["refs"][ref]], rotations=True)
        log(f"Frozen features ready: {category}")
    check_implementations(teacher, cache, data)
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--micro", type=int, choices=[1, 2, 4], default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "RTX 4060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("A local RTX 4060 CUDA device is required for this run")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support is required for training on this GPU")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    log(f"CUDA device {torch.cuda.get_device_name(0)}, torch={torch.__version__}, BF16 training")
    data = datasets()
    if args.smoke:
        limit_data_for_smoke(data)
    arms = ("D3", "D6", "D8") if args.smoke else ("D3", "D8", "D1", "D2", "D4", "D5", "D6", "D7")
    seeds = SEEDS[:1] if args.smoke else SEEDS
    out = args.out.resolve()
    cache = setup(out, data, args.smoke, arms, seeds, args.micro)
    locks = {group: source_lock(cache, data, group, out / group) for group in GROUPS}
    for arm in arms:
        for group in GROUPS:
            for seed in seeds:
                fit(cache, data, group, seed, arm, out / group / role(arm, seed), locks[group], args.smoke, args.micro)
    for group in GROUPS:
        for arm, seed in [("D0", None), *((arm, seed) for arm in arms for seed in seeds)]:
            final_eval(cache, data, group, arm, seed, out / group / role(arm, seed), out / "target",
                       locks[group]["fraction"], args.smoke)
    results = pd.DataFrame([load_json(path) for path in sorted((out / "target").glob("*/*/*/*.json"))])
    expected_rows = 60 if args.smoke else 702
    if len(results) != expected_rows or results.duplicated(
            ["source_group", "category", "arm", "training_seed", "reference_seed", "compression"]).any():
        raise RuntimeError(f"Expected {expected_rows} unique target rows, received {len(results)}")
    results.to_csv(out / "target_per_category.csv", index=False)
    macro = results.groupby(["arm", "compression"])[["image_auroc", "image_ap", "pixel_auroc", "pixel_ap",
                                                      "small_defect_ap", "aupro", "search_ms_per_image", "bank_bytes"]].mean()
    macro.to_csv(out / "target_macro.csv")
    comparisons = results.query("compression == 1 and arm in ['D3', 'D8']").pivot(
        index=["source_group", "category", "training_seed", "reference_seed"], columns="arm",
        values=["image_auroc", "pixel_auroc", "pixel_ap", "small_defect_ap", "aupro"])
    (comparisons.xs("D8", axis=1, level="arm") - comparisons.xs("D3", axis=1, level="arm")).to_csv(
        out / "target_D8_minus_D3.csv")
    ckpts = list(out.glob("[AB]/D*-*/step-*.pt"))
    expected_ckpts = 2 * len(arms) * len(seeds) * (2 if args.smoke else len(CHECKPOINTS))
    if len(ckpts) != expected_ckpts:
        raise RuntimeError(f"Expected {expected_ckpts} saved checkpoints, received {len(ckpts)}")
    json_write(out / "COMPLETE.json", dict(target_rows=len(results), training_fits=2*len(arms)*len(seeds),
                                          checkpoints=len(ckpts), smoke=args.smoke))
    log(f"Complete: {len(results)} target rows, {out}")


if __name__ == "__main__":
    main()
