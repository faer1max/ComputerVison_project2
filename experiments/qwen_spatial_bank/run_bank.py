"""Build frozen, paired 2-shot spatial memory banks; store only native distance fields."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/VisA"
HIST = ROOT / "part3/direction_a/harvest/dino/dist"
CATEGORIES = ("capsules", "pipe_fryum", "candle", "cashew", "chewinggum", "fryum")
SEEDS = (42, 43, 44)
sys.path.insert(0, str(ROOT / "part2"))
sys.path.insert(0, str(ROOT / "external/AnomalyDINO"))
from course_inputs import model_tensor, shared_rgb
from src.utils import augment_image


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def protocol(category):
    official = {r["image"]: r for r in read_rows(DATA / "split_csv/1cls.csv") if r["object"] == category}
    splits = {}
    for split in ("validation", "test"):
        with np.load(HIST / category / "seed_42/shot_2" / (split+".npz")) as z:
            meta = json.loads(str(z["meta_json"]))
        rows = [official[p] for p in meta["rel_paths"]]
        assert [r["label"] for r in rows] == meta["labels"]
        assert all(r["split"] == ("test" if split == "test" else "train") for r in rows)
        splits[split] = rows
    assert all(r["label"] == "normal" for r in splits["validation"])
    assert {r["image"] for r in splits["test"]} == {p for p,r in official.items() if r["split"] == "test"}
    eligible = {p for p,r in official.items() if r["split"] == "train" and r["label"] == "normal"} - {r["image"] for r in splits["validation"]}
    choices = read_rows(ROOT / "part2/reference_selections.csv")
    refs = {}
    for seed in SEEDS:
        pool = [r for r in choices if r["category"] == category and int(r["seed"]) == seed and r["shot"] == "2"]
        refs[seed] = [r["image"] for r in sorted(pool, key=lambda r: int(r["rank"]))]
        assert len(set(refs[seed])) == 2 and set(refs[seed]) <= eligible
    return splits, refs


def encoder(name):
    if name == "qwen":
        from encoder.vision import load_encoder, encode_images
        return load_encoder("cuda"), encode_images
    model = torch.hub.load(str(ROOT / "external/dinov2"), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(ROOT / "weights/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True))
    def encode(model, images):
        x = torch.stack([model_tensor(im, "dino") for im in images]).cuda()
        return model.get_intermediate_layers(x, n=[11], norm=True)[0].reshape(len(images),32,32,384)
    return model.eval().cuda(), encode


def field_path(name, category, seed):
    return HERE / "fields" / name / (category + "_" + str(seed) + ".npz")


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def extract(name, categories):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model, encode = encoder(name)
    expected = (32, 32, 384) if name == "dino" else (14, 14, 2048)
    encode(model, [np.zeros((448,448,3), dtype=np.uint8)])  # exclude first-forward overhead
    for category in categories:
        splits, refs = protocol(category)
        seeds = [s for s in SEEDS if not field_path(name, category, s).exists()]
        if not seeds:
            continue
        paths = [r["image"] for rows in splits.values() for r in rows]
        torch.cuda.reset_peak_memory_stats()
        banks = {}
        for seed in seeds:
            chunks = []
            for path in refs[seed]:
                views = augment_image(shared_rgb(DATA / path))
                chunks.extend(encode(model, views[i:i+2]).reshape(-1,expected[-1]) for i in range(0,len(views),2))
            banks[seed] = F.normalize(torch.cat(chunks).float(), dim=1).T.contiguous()
            assert banks[seed].shape == (expected[-1], 16 * expected[0] * expected[1])
        del chunks
        grids = {s: [] for s in seeds}
        t_encoding = 0.0
        t_search = {s: 0.0 for s in seeds}
        for start in range(0, len(paths), 2):
            rgb = [shared_rgb(DATA / path) for path in paths[start:start+2]]
            begin = sync_time()
            feats = encode(model,rgb)
            assert tuple(feats.shape) == (len(rgb), *expected)
            q = F.normalize(feats.reshape(-1,expected[-1]).float(), dim=1)
            t_encoding += sync_time()-begin
            for seed in seeds:
                begin = sync_time()
                field = (1.0 - (q @ banks[seed]).amax(1).clamp(-1,1)).reshape(len(rgb),*expected[:2])
                t_search[seed] += sync_time()-begin
                grids[seed].append(field.cpu().numpy())
        peak = torch.cuda.max_memory_allocated()
        for seed in seeds:
            target = field_path(name, category, seed)
            target.parent.mkdir(parents=True, exist_ok=True)
            array = np.concatenate(grids[seed])
            assert np.isfinite(array).all()
            info = dict(encoder=name, category=category, seed=seed, refs=refs[seed], token_shape=expected,
                        query_count=len(paths), nval=len(splits["validation"]), bank_dtype="float32",
                        bank_bytes=banks[seed].numel()*banks[seed].element_size(),
                        query_extract_ms=1000*t_encoding/len(paths), nearest_ms=1000*t_search[seed]/len(paths),
                        run_peak_mib=peak/2**20, simultaneous_banks=len(seeds), gpu=torch.cuda.get_device_name())
            tmp = target.with_suffix(".tmp")
            with tmp.open("wb") as fp:
                np.savez_compressed(fp, grids=array, paths=np.asarray(paths), meta=np.array(json.dumps(info)))
            tmp.replace(target)
        del banks, grids
        print(name, category, "completed", len(paths), "queries", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("dino", "qwen"))
    ap.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    args = ap.parse_args()
    extract(args.model, args.categories)
