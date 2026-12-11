"""GPU-side CLIP evidence harvest for the few-shot CLIP study.

One forward per image at 448, fp32, requesting eight layers. Writes, per image,
the cosines of both attention streams to the two text anchors, the layer norms,
both global descriptors, and the layer-24 V-V patch tokens (fp16) so that any
future text anchor can be applied later on the CPU.

Fidelity is the point: the layer-24 V-V stream is produced twice, once through
the untouched reference implementation (model.encode_image) and once through the
extended path that also returns the original-attention stream, and the two are
asserted equal on a sample. Nothing in this script writes to the model, the
checkpoint or any published result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SIZE = 448
GRID = SIZE // 14
LAYERS = [3, 6, 9, 12, 15, 18, 21, 24]
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as source:
        source = source.convert("RGB")
    return np.array(source.resize((SIZE, SIZE), Image.Resampling.BILINEAR), copy=True)


def model_tensor(path: Path) -> torch.Tensor:
    rgb = load_rgb(path)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(CLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(CLIP_STD).view(3, 1, 1)
    return (tensor - mean) / std


def build(src: Path, device: torch.device):
    sys.path.insert(0, str(src / "external/AnomalyCLIP"))
    import AnomalyCLIP_lib as lib
    from prompt_ensemble import AnomalyCLIP_PromptLearner

    params = {"Prompt_length": 12, "learnabel_text_embedding_depth": 9,
              "learnabel_text_embedding_length": 4}
    model, _ = lib.load("ViT-L/14@336px", device="cpu", design_details=params,
                        download_root=str(src / "weights"))
    learner = AnomalyCLIP_PromptLearner(model, params)
    checkpoint = src / "external/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth"
    learner.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["prompt_learner"])
    learner.to(device).eval()
    model.to(device).eval()
    model.visual.DAPM_replace(DPAM_layer=20)
    with torch.inference_mode():
        prompts, tokens, compound = learner(cls_id=None)
        text = model.encode_text_learn(prompts, tokens, compound).float()
        text = torch.stack(torch.chunk(text, 2, dim=0), dim=1)[0]      # [2, 768]
        text = text / text.norm(dim=-1, keepdim=True)
        compound_raw = torch.stack([p.detach().float().cpu() for p in compound]).numpy()  # [8, n_ctx_t, 768]
    return model, text, checkpoint, compound_raw


def encode_both(visual, images: torch.Tensor, layers=LAYERS):
    """Mirror of VisionTransformer.forward that also returns the original-attention stream."""
    x = visual.conv1(images)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    x = x.permute(0, 2, 1)
    x = torch.cat([visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1],
                                                                   dtype=x.dtype, device=x.device), x], dim=1)
    side = int((visual.positional_embedding.shape[0] - 1) ** 0.5)
    new_side = int((x.shape[1] - 1) ** 0.5)
    if side != new_side:
        new_pos = visual.positional_embedding[1:, :].reshape(-1, side, side, x.shape[-1]).permute(0, 3, 1, 2)
        new_pos = torch.nn.functional.interpolate(new_pos, (new_side, new_side), mode="bilinear")
        new_pos = new_pos.reshape(-1, x.shape[-1], new_side * new_side).transpose(1, 2)
        visual.positional_embedding.data = torch.cat([visual.positional_embedding[:1, :], new_pos[0]], 0)
    x = x + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)
    x = x.permute(1, 0, 2)

    collected = []
    step = 0
    for block in visual.transformer.resblocks:
        step += 1
        x = block(x, ffn=False)
        if step in layers:
            if isinstance(x, list):
                collected.append((x[0].clone(), x[1].clone()))
            else:
                collected.append((x.clone(), x.clone()))
    vv_final, ori_final = x
    streams = []
    for vv, ori in collected:
        vv_projected = visual.ln_post(vv.permute(1, 0, 2)) @ visual.proj
        ori_projected = visual.ln_post(ori.permute(1, 0, 2)) @ visual.proj
        streams.append((vv_projected, ori_projected))
    cls_vv = vv_final[0, :, :] @ visual.proj
    cls_ori = ori_final[0, :, :] @ visual.proj
    return cls_ori, cls_vv, streams


def cosines(tokens: torch.Tensor, text: torch.Tensor):
    """tokens [B,N,768] -> normalised cosines [B,N,2] and norms [B,N]."""
    norms = tokens.norm(dim=-1)
    normalised = tokens / norms.clamp_min(1e-8).unsqueeze(-1)
    return (normalised @ text.t()), norms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path.home() / "cv/src")
    parser.add_argument("--out", type=Path, default=Path.home() / "cv/harvest")
    parser.add_argument("--category", default=None)
    parser.add_argument("--limit", type=int, default=0, help="first N images only, for smoke")
    parser.add_argument("--sample-maps", type=int, default=8, help="images per category that also get a GPU map")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cross-check", type=int, default=8,
                        help="images that are also encoded by the untouched reference path")
    args = parser.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    free, total = torch.cuda.mem_get_info(device)
    if free < 6 * 2**30:
        raise SystemExit(f"only {free/2**30:.1f} GiB free on {device}; refusing to start")
    torch.cuda.reset_peak_memory_stats(device)

    sys.path.insert(0, str(args.src / "part1"))
    import common

    model, text, checkpoint, compound_raw = build(args.src, device)
    print("text anchors", tuple(text.shape), "compound", compound_raw.shape, flush=True)

    categories = [args.category] if args.category else list(common.REQUIRED_CATEGORIES)
    out = args.out
    (out / "manifest").mkdir(parents=True, exist_ok=True)
    np.savez(out / "manifest/text_anchors.npz", text=text.cpu().numpy(), compound=compound_raw)

    selections = list(csv.DictReader(open(args.src / "part2/reference_selections.csv", encoding="utf-8")))
    refs, timings, mismatch = {}, [], 0.0
    cross_budget = args.cross_check

    def process(relative: str, destination: Path, kind: str) -> float:
        nonlocal mismatch, cross_budget
        started = time.perf_counter()
        image = model_tensor(common.DATA_ROOT / relative).unsqueeze(0).to(device)
        with torch.inference_mode():
            cls_ori, cls_vv, streams = encode_both(model.visual, image)
            if cross_budget > 0 and kind != "reference":
                reference_global, reference_patches = model.encode_image(image, [24], DPAM_layer=20)
                difference = float((reference_patches[0].float() - streams[-1][0].float()).abs().max())
                mismatch = max(mismatch, difference)
                cross_budget -= 1
                if difference > 1e-4:
                    raise SystemExit(f"extended path disagrees with the reference path: {difference}")
            cls_ori = cls_ori.float() / cls_ori.float().norm(dim=-1, keepdim=True)
            cls_vv = cls_vv.float() / cls_vv.float().norm(dim=-1, keepdim=True)
            cos_vv, norm_vv, cos_ori, norm_ori = [], [], [], []
            for vv, ori in streams:
                c_vv, n_vv = cosines(vv.float(), text)
                c_ori, n_ori = cosines(ori.float(), text)
                cos_vv.append(c_vv[0].cpu().numpy())
                norm_vv.append(n_vv[0].cpu().numpy())
                cos_ori.append(c_ori[0].cpu().numpy())
                norm_ori.append(n_ori[0].cpu().numpy())
            tok24 = streams[-1][0][0, 1:, :].contiguous().half().cpu().numpy()
        array = {
            "cos_vv": np.stack(cos_vv).astype(np.float32),      # [L, N, 2]
            "cos_ori": np.stack(cos_ori).astype(np.float32),
            "norm_vv": np.stack(norm_vv).astype(np.float32),    # [L, N]
            "norm_ori": np.stack(norm_ori).astype(np.float32),
            "cls": cls_ori[0].cpu().numpy().astype(np.float32),
            "cls_vv": cls_vv[0].cpu().numpy().astype(np.float32),
            "tok24": tok24,
            "layers": np.array(LAYERS, dtype=np.int16),
            "meta_json": np.array(json.dumps({"rel_path": relative, "kind": kind, "size": SIZE,
                                              "layers": LAYERS, "grid": GRID})),
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez(destination, **array)
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        return elapsed

    for category in categories:
        fit, val = common.split_normal_train(common.load_visa_split(category, "train"))
        test = common.load_visa_split(category, "test")
        reference_images = sorted({row["image"] for row in selections
                                   if row["category"] == category and row["image"] in set(fit.image)})
        refs[category] = reference_images
        for relative in reference_images:
            name = Path(relative).stem
            target = out / "ref" / category / f"{name}.npz"
            if not target.exists():
                process(relative, target, "reference")
        queries = list(val.itertuples()) + list(test.itertuples())
        if args.limit:
            queries = queries[:args.limit]
        for index, row in enumerate(queries):
            split = "validation" if index < len(val) else "test"
            target = out / "clip" / category / split / f"{Path(row.image).stem}.npz"
            if target.exists():
                continue
            process(row.image, target, split)
            if index % 50 == 0:
                print(f"{category} {split} {index}/{len(queries)}", flush=True)
        print("done", category, flush=True)

    (out / "manifest/references.json").write_text(json.dumps(refs, indent=1), encoding="utf-8")

    sample_files = sorted((out / "clip").glob("*/*/*.npz"))[:args.sample_maps * len(categories)]
    (out / "manifest/run_meta.json").write_text(json.dumps({
        "host": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "layers": LAYERS, "size": SIZE, "grid": GRID, "fp32": True,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "backbone_sha256": sha256_file(args.src / "weights/ViT-L-14-336px.pt"),
        "images_processed": len(timings),
        "seconds_total": float(np.sum(timings)),
        "seconds_median": float(np.median(timings)) if timings else None,
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "sample_files": [str(p.relative_to(out)) for p in sample_files],
        "cos_reference_max_abs_diff": mismatch,
    }, indent=1), encoding="utf-8")
    print("HARVEST_DONE", len(timings), flush=True)


if __name__ == "__main__":
    main()
