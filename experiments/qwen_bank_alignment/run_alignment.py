"""Compute matched FP32 cosine distance fields. Training inputs are normal reference patches only."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "qwen_spatial_bank"
sys.path.insert(0, str(PREVIOUS))
from run_bank import CATEGORIES, DATA, HIST, SEEDS, augment_image, protocol, shared_rgb
from taps import encode_taps, load_taps

VARIANTS = ("mid12", "final24", "final24_norm", "final24_pool2", "merged_zscore", "mid12_zscore")
MASKED = "mid12_zscore_sharedmask"


def descriptors(model, taps):
    final = taps["pre_final"]
    pooled = F.avg_pool2d(final.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return dict(mid12=taps["pre_mid"], final24=final, final24_norm=model.merger.norm(final),
                final24_pool2=pooled, merged_zscore=taps["merged"], mid12_zscore=taps["pre_mid"])


def flat(array):
    return array.reshape(-1, array.shape[-1]).float()


def reference_bank(array, standardize):
    data = flat(array)
    mean = scale = None
    if standardize:
        scale, mean = torch.std_mean(data, dim=0, correction=0)
        scale = scale.clamp_min(torch.clamp_min(scale.median() * 0.001, 1e-6))
        data = (data - mean) / scale
    return F.normalize(data, dim=1).T.contiguous(), mean, scale


def distance(query, bank):
    vectors, center, scale = bank
    x = flat(query)
    if center is not None:
        x = (x-center)/scale
    x = F.normalize(x, dim=1)
    return (1.0 - (x @ vectors).amax(dim=1).clamp(-1,1)).reshape(query.shape[:3])


def build_banks(model, refs):
    banks = {}
    for seed, images in refs.items():
        slices = {v: [] for v in VARIANTS}
        merged = []
        for path in images:
            views = augment_image(shared_rgb(DATA / path))
            for i in range(0, len(views), 2):
                taps = encode_taps(model,views[i:i+2])
                for v, x in descriptors(model, taps).items():
                    slices[v].append(x)
                merged.append(taps["merged"])
        for v, parts in slices.items():
            banks[v, seed] = reference_bank(torch.cat(parts), v.endswith("_zscore"))
        banks["previous",seed] = reference_bank(torch.cat(merged), False)
    return banks


def output_path(variant, category, seed):
    return HERE / "fields" / variant / f"{category}_{seed}.npz"


def write_field(path, grids, paths, info):
    if not np.isfinite(grids).all():
        raise ValueError(f"Nonfinite descriptors or distances in {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    staging = path.with_suffix(".tmp")
    with staging.open("wb") as out:
        np.savez_compressed(out, grids=grids, paths=np.asarray(paths), meta=np.array(json.dumps(info)))
    staging.replace(path)


@torch.inference_mode()
def run(categories):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = load_taps("cuda")
    build_hash = hashlib.sha256(Path(__file__).read_bytes() + (HERE/"taps.py").read_bytes()).hexdigest()
    for category in categories:
        splits, refs = protocol(category)
        paths = [r["image"] for group in splits.values() for r in group]
        targets = [output_path(v,category,s) for v in (*VARIANTS,MASKED) for s in SEEDS]
        if all(target.exists() for target in targets):
            compatible = True
            for target in targets:
                with np.load(target) as z:
                    compatible &= json.loads(str(z["meta"]))["build_hash"] == build_hash and z["paths"].tolist()==paths
            if compatible:
                print("Resuming after",category,flush=True)
                continue
        start = time.perf_counter()
        banks = build_banks(model,refs)
        fields = {k: [] for k in banks}
        old_errors = {}
        # The original merged descriptor must reproduce the previous run's fields.
        anchors = {}
        for seed in SEEDS:
            with np.load(PREVIOUS/"fields/qwen"/f"{category}_{seed}.npz") as z:
                assert z["paths"].tolist()==paths and json.loads(str(z["meta"]))["refs"]==refs[seed]
                anchors[seed] = z["grids"].copy()
            old_errors[seed] = 0.0
        for start_idx in range(0,len(paths),2):
            images = [shared_rgb(DATA/path) for path in paths[start_idx:start_idx+2]]
            taps = encode_taps(model,images)
            desc = descriptors(model,taps)
            for seed in SEEDS:
                anchor = distance(taps["merged"],banks["previous",seed]).cpu().numpy()
                error = np.max(np.abs(anchor-anchors[seed][start_idx:start_idx+len(images)]))
                old_errors[seed] = max(old_errors[seed],float(error))
                if old_errors[seed] > 1e-4:
                    raise ValueError(f"Previous merged path mismatch {category}/{seed}: {error}")
                for v, x in desc.items():
                    fields[v,seed].append(distance(x,banks[v,seed]).cpu().numpy())
        for seed in SEEDS:
            for v in VARIANTS:
                grids = np.concatenate(fields[v,seed])
                bank = banks[v,seed][0]
                info = dict(category=category, seed=seed, refs=refs[seed], nval=len(splits["validation"]),
                            variant=v, grid_size=grids.shape[1], feature_dim=bank.shape[0],
                            bank_rows=bank.shape[1], bank_mib=bank.numel()*bank.element_size()/2**20,
                            condition="native", previous_max_abs=old_errors[seed], build_hash=build_hash)
                write_field(output_path(v,category,seed), grids, paths, info)
                if v=="mid12_zscore":
                    masks=[]
                    for split, rows in splits.items():
                        with np.load(HIST/category/f"seed_{seed}/shot_2"/(split+".npz")) as z:
                            assert json.loads(str(z["meta_json"]))["rel_paths"]==[r["image"] for r in rows]
                            masks.append(z["mask"].reshape(-1,32,32))
                    aligned = np.stack([cv2.resize(x,(32,32),interpolation=cv2.INTER_LINEAR) for x in grids])
                    write_field(output_path(MASKED,category,seed),aligned*np.concatenate(masks),paths,
                                dict(info,variant=MASKED,condition="shared_mask",grid_size=32))
        del banks, fields, anchors
        print(category, len(paths), "images,", f"{time.perf_counter()-start:.1f}s,",
              "max anchor error", max(old_errors.values()),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories",nargs="+",choices=CATEGORIES,default=CATEGORIES)
    run(parser.parse_args().categories)
