"""GPU-side CLIP harvest for the joint few-shot CLIP + DINO study (Direction A + D).

One forward per image and per requested size. For every image we store what is
needed to rebuild any anomaly map and any image score on a CPU later:

  * cosines of both attention streams to the two text anchors, eight layers,
  * the projected token norms before normalisation,
  * both global descriptors (L2 normalised),
  * at 448 only: the layer-24 V-V patch tokens (fp16), so that an arbitrary - for
    example tuned - text anchor can be applied afterwards without a GPU.

Every record carries category, split, label and the source image SHA256, and the
script verifies that SHA256 against the shipped inventory before using the image
(plan gate G5). Images are never re-listed here: `harvest_inventory.csv` and
`harvest_reference_list.csv` are the single source of order.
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

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
LAYERS = [3, 6, 9, 12, 15, 18, 21, 24]
SIZES = [448, 518, 672]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rgb(path: Path, size: int) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as source:
        source = source.convert("RGB")
    return np.array(source.resize((size, size), Image.Resampling.BILINEAR), copy=True)


def clip_tensor(rgb: np.ndarray) -> torch.Tensor:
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
        text = torch.stack(torch.chunk(text, 2, dim=0), dim=1)[0]
        text = text / text.norm(dim=-1, keepdim=True)
        compound_raw = torch.stack([p.detach().float().cpu() for p in compound]).numpy()
    return model, text, compound_raw, checkpoint


def forward(visual, images: torch.Tensor, layers=LAYERS):
    """VisionTransformer.forward with both dual-path streams returned.

    Mirrors `AnomalyCLIP_lib/AnomalyCLIP.py:356-388` exactly, except that the
    original-attention stream is kept instead of discarded. The positional
    embedding is restored by the caller before every size change, because the
    upstream implementation mutates it in place.
    """
    x = visual.conv1(images)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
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
    x = visual.ln_pre(x).permute(1, 0, 2)

    collected = []
    for step, block in enumerate(visual.transformer.resblocks, start=1):
        x = block(x, ffn=False)
        if step in layers:
            if isinstance(x, list):
                collected.append((x[0].clone(), x[1].clone()))
            else:
                collected.append((x.clone(), x.clone()))
    vv_final, ori_final = x
    streams = []
    for vv, ori in collected:
        streams.append((visual.ln_post(vv.permute(1, 0, 2)) @ visual.proj,
                        visual.ln_post(ori.permute(1, 0, 2)) @ visual.proj))
    return ori_final[0, :, :] @ visual.proj, vv_final[0, :, :] @ visual.proj, streams


def cosines(tokens: torch.Tensor, text: torch.Tensor):
    norms = tokens.norm(dim=-1)
    return (tokens / norms.clamp_min(1e-8).unsqueeze(-1)) @ text.t(), norms


def zero_shot_map(cos_vv_last: np.ndarray, grid: int, out: int) -> np.ndarray:
    """M0 map: 2-class softmax then bilinear upsample and gaussian sigma=4."""
    from scipy.ndimage import gaussian_filter

    logits = torch.from_numpy(cos_vv_last.astype(np.float32)) / 0.07
    probabilities = torch.softmax(logits, dim=-1)
    posterior = ((probabilities[:, 1] + 1.0 - probabilities[:, 0]) / 2.0).numpy().reshape(1, 1, grid, grid)
    upsampled = torch.nn.functional.interpolate(torch.from_numpy(posterior), size=(out, out),
                                                mode="bilinear", align_corners=False)
    return gaussian_filter(upsampled[0, 0].numpy().astype(np.float32), sigma=4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path.home() / "cv/src")
    parser.add_argument("--out", type=Path, default=Path.home() / "cv/harvest")
    parser.add_argument("--sizes", default="448,518,672")
    parser.add_argument("--category", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-maps", type=int, default=8, help="images per category and size")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-tokens", action="store_true")
    parser.add_argument("--verify-hash", type=int, default=1)
    args = parser.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    free, _ = torch.cuda.mem_get_info(device)
    if free < 6 * 2**30:
        raise SystemExit(f"only {free / 2**30:.1f} GiB free on {device}; refusing")
    torch.cuda.reset_peak_memory_stats(device)

    sizes = [int(s) for s in args.sizes.split(",") if s]
    data_root = args.src / "data/VisA"
    out = args.out
    for sub in ("manifest", "clip", "clip_scaled", "ref", "ref_scaled", "gpu_maps"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    queries = list(csv.DictReader((args.src / "part3/direction_a/harvest_inventory.csv").open(encoding="utf-8")))
    references = list(csv.DictReader((args.src / "part3/direction_a/harvest_reference_list.csv").open(encoding="utf-8")))
    if args.category:
        queries = [r for r in queries if r["category"] == args.category]
        references = [r for r in references if r["category"] == args.category]

    model, text, compound_raw, checkpoint = build(args.src, device)
    np.savez(out / "manifest/text_anchors.npz", text=text.detach().cpu().numpy(), compound=compound_raw)
    pos_original = model.visual.positional_embedding.data.clone()

    hashes: dict[str, str] = {}
    timing = {"images": 0, "seconds": 0.0, "per_size": {str(s): 0 for s in sizes}}

    def check_hash(relative: str, expected: str) -> None:
        if not args.verify_hash:
            return
        if relative not in hashes:
            hashes[relative] = sha256_file(data_root / relative)
        if expected and hashes[relative] != expected:
            raise SystemExit(f"image hash mismatch for {relative}: {hashes[relative]} != {expected}")

    def process(relative: str, expected_sha: str, kind: str, category: str, label: str,
                targets: dict[int, Path], map_paths: dict[int, Path], record_index=(None,)) -> None:
        check_hash(relative, expected_sha)
        started = time.perf_counter()
        for size in sizes:
            if not targets[size].exists():
                model.visual.positional_embedding.data = pos_original.clone()
                image = clip_tensor(load_rgb(data_root / relative, size)).unsqueeze(0).to(device)
                with torch.inference_mode():
                    cls_ori, cls_vv, streams = forward(model.visual, image)
                grid = size // 14
                payload: dict[str, np.ndarray] = {}
                cos_vv, cos_ori, norm_vv, norm_ori = [], [], [], []
                for vv, ori in streams:
                    c_vv, n_vv = cosines(vv.float(), text)
                    c_ori, n_ori = cosines(ori.float(), text)
                    # drop the CLS row: patch rows only, row-major grid order
                    cos_vv.append(c_vv[0, 1:].cpu().numpy())
                    norm_vv.append(n_vv[0, 1:].cpu().numpy())
                    cos_ori.append(c_ori[0, 1:].cpu().numpy())
                    norm_ori.append(n_ori[0, 1:].cpu().numpy())
                cos_vv = np.stack(cos_vv).astype(np.float32)
                prefix = "" if size == 448 else f"s{size}/"
                payload[prefix + "cos_vv"] = cos_vv
                payload[prefix + "cos_ori"] = np.stack(cos_ori).astype(np.float32)
                payload[prefix + "norm_vv"] = np.stack(norm_vv).astype(np.float32)
                payload[prefix + "norm_ori"] = np.stack(norm_ori).astype(np.float32)
                meta = {"category": category, "split": kind, "label": label, "rel_path": relative,
                        "index": int(record_index[0]) if record_index[0] is not None else -1,
                        "image_sha256": hashes.get(relative, ""), "size": size, "grid": grid,
                        "layers": LAYERS, "split_group": prefix.rstrip("/") or "448"}
                if size == 448:
                    payload["cls"] = (cls_ori.float() / cls_ori.float().norm(dim=-1, keepdim=True))[0].cpu().numpy().astype(np.float32)
                    payload["cls_vv"] = (cls_vv.float() / cls_vv.float().norm(dim=-1, keepdim=True))[0].cpu().numpy().astype(np.float32)
                    if not args.no_tokens:
                        payload["tok24"] = streams[-1][0][0, 1:, :].contiguous().half().cpu().numpy()
                payload["layers"] = np.array(LAYERS, dtype=np.int16)
                payload["meta_json"] = np.array(json.dumps(meta))
                targets[size].parent.mkdir(parents=True, exist_ok=True)
                np.savez(targets[size], **payload)
                sample = map_paths.get(size)
                if sample is not None and not sample.exists():
                    sample.parent.mkdir(parents=True, exist_ok=True)
                    np.save(sample, zero_shot_map(cos_vv[-1], grid, 448))
                timing["per_size"][str(size)] += time.perf_counter() - started
            timing["images"] += 1
        timing["seconds"] += time.perf_counter() - started

    def run_group(records, kind_of, base_tag: str, map_tag: str, sample_budget: dict) -> None:
        total = len(records)
        for index, record in enumerate(records):
            category = record["category"]
            relative = record.get("rel_path") or record["image"]
            expected = record["sha256"]
            kind = kind_of(record)
            # Query records are named by their inventory index, because six categories
            # contain a Normal/x.JPG and an Anomaly/x.JPG with the same stem (47 such
            # pairs in the test split); stem naming would silently overwrite records.
            name = f"{Path(relative).stem}.npz" if base_tag == "ref" else f"{int(record['index']):04d}.npz"
            targets = {}
            for size in sizes:
                if size == 448:
                    folder = out / "ref" / category if base_tag == "ref" else out / "clip" / category / kind
                else:
                    scale_tag = f"s{size}"
                    folder = (out / "ref_scaled" / scale_tag / category if base_tag == "ref"
                              else out / "clip_scaled" / scale_tag / category / kind)
                targets[size] = folder / name
            maps = {}
            for size in sizes:
                take = sample_budget.get((category, size), 0) > 0
                maps[size] = (out / "gpu_maps" / str(size) / category / f"{Path(relative).stem}.npy") if take else None
            process(relative, expected, kind, category, record.get("label", ""), targets, maps,
                    (record.get("index"),))
            for size in sizes:
                if maps.get(size) is not None and maps[size].exists():
                    sample_budget[(category, size)] -= 1
            if index % 25 == 0:
                print(f"{kind} {category} {index}/{total}", flush=True)

    sample_budget = {(r["category"], s): args.sample_maps for r in queries + references for s in sizes}

    ref_records = references
    if args.limit:
        ref_records = references[:0] if args.limit else references
    run_group(ref_records, lambda r: "reference", "ref", "ref", sample_budget)

    query_records = queries
    if args.limit:
        query_records = queries[:args.limit]
    run_group(query_records, lambda r: r["split"], "clip", "clip", sample_budget)

    (out / "manifest/run_meta.json").write_text(json.dumps({
        "stage": "clip",
        "host": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "sizes": sizes, "layers": LAYERS,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "backbone_sha256": sha256_file(args.src / "weights/ViT-L-14-336px.pt"),
        "script_sha256": sha256_file(Path(__file__)),
        "processed": timing["images"],
        "seconds_by_size": timing["per_size"],
        "seconds_total": timing["seconds"],
        "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "tokens_dumped": not args.no_tokens,
        "sizes_written": sizes,
    }, indent=1), encoding="utf-8")
    print("CLIP_HARVEST_DONE", timing["images"], flush=True)


if __name__ == "__main__":
    main()
