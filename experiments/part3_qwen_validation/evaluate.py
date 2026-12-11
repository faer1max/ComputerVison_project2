"""Paired, image-level reference selection pilot using the frozen Direction A detector."""
import csv
import itertools
import json
import math
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score

from select_references import CATEGORIES, DATA, HERE, ROOT, pools

sys.path.insert(0, str(ROOT / "part2"))
sys.path.insert(0, str(ROOT / "external/AnomalyDINO"))
from course_inputs import model_tensor, shared_rgb
from src.utils import augment_image

RESULTS = HERE / "results"
DIST = ROOT / "part3/direction_a/harvest/dino/dist"
TAILS = (0.003, 0.01)


def feature(model, image, rotated):
    rgb = shared_rgb(DATA / image)
    images = augment_image(rgb) if rotated else [rgb]
    batch = torch.stack([model_tensor(im, "dino") for im in images]).cuda()
    return model.get_intermediate_layers(batch, n=[11], norm=True)[0]


def query_data(category, model):
    frames, masks = [], []
    for split in ("validation", "test"):
        with np.load(DIST / category / "seed_42/shot_1" / (split + ".npz")) as archive:
            meta = json.loads(str(archive["meta_json"]))
            frames.append(pd.DataFrame(dict(image=meta["rel_paths"], label=meta["labels"], split=split)))
            masks.append(archive["mask"])
    frame = pd.concat(frames, ignore_index=True)
    assert frame.image.is_unique and frame.loc[frame.split == "validation", "label"].eq("normal").all()
    queries = torch.cat([feature(model, path, False) for path in frame.image])
    return frame, F.normalize(queries, dim=-1), torch.from_numpy(np.concatenate(masks)).cuda().bool()


def reference_fields(model, refs, queries, masks):
    # A bank union gives the pointwise minimum of its individual distance fields.
    fields, vectors = {}, {}
    for path in refs:
        tokens = feature(model, path, True)
        vectors[path] = F.normalize(tokens[0].mean(dim=0), dim=0).cpu().numpy()
        bank = F.normalize(tokens.flatten(0, 1), dim=-1).T.contiguous()
        fields[path] = torch.empty_like(masks, dtype=torch.float)
        for start in range(0, len(queries), 4):
            q = queries[start:start+4]
            # Unit-normalized squared L2 / 2 equals 1 - cosine similarity.
            distance = 1 - (q.flatten(0, 1) @ bank).amax(dim=1)
            fields[path][start:start+4] = distance.reshape(-1, 1024) * masks[start:start+4]
    return fields, vectors


def map_operator():
    # Bilinear resize and Gaussian smoothing are separable linear operators.
    coords = np.clip((np.arange(448) + 0.5) / 14 - 0.5, 0, 31)
    lo = coords.astype(int)
    w = (coords-lo)[:, None]
    eye = np.eye(32)
    weights = eye[lo] * (1-w) + eye[np.minimum(lo+1, 31)] * w
    return torch.tensor(gaussian_filter1d(weights, sigma=4, axis=0), dtype=torch.float32, device="cuda")


def score(field, op):
    parts = []
    counts = [math.ceil(448**2 * t) for t in TAILS]
    for block in field.split(16):
        maps = (op @ block.view(-1, 32, 32)) @ op.T
        high = maps.flatten(1).topk(max(counts), sorted=True).values
        parts.append(torch.stack([high[:, :n].mean(1) for n in counts], dim=1))
    return torch.cat(parts).cpu().numpy()


def dino_selection(images, vectors):
    # Image-level cosine medoid, followed by the image farthest from the medoid.
    matrix = np.stack([vectors[p] for p in images])
    dist = 1 - (matrix @ matrix.T)
    first = int(dist.mean(axis=1).argmin())
    dist[first, first] = -np.inf
    return [images[first], images[int(dist[first].argmax())]]


def write_rows(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    RESULTS.mkdir(exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    model = torch.hub.load(str(ROOT / "external/dinov2"), "dinov2_vits14", source="local", pretrained=False)
    model.load_state_dict(torch.load(ROOT / "weights/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True))
    model = model.eval().cuda()
    op = map_operator()
    groups = list(pools())
    metrics, selections, checks = [], [], []
    for category in CATEGORIES:
        subset = [(s, p) for c, s, p in groups if c == category]
        refs = sorted({p for _, images in subset for p in images})
        # Commit all Qwen choices before accessing query features or evaluation labels.
        qwen = {}
        for seed, images in subset:
            record = json.loads((HERE / "picks" / f"{category}_{seed}.json").read_text(encoding="utf8"))
            chosen = record["selected"]
            assert set(record["images"]) == set(images) and len(set(chosen)) == 2 and set(chosen) <= set(images)
            qwen[seed] = chosen
        frame, queries, masks = query_data(category, model)
        is_test = frame.split.eq("test").to_numpy()
        y = frame.label[is_test].eq("anomaly").to_numpy()
        print("Computing single-reference fields:", category, flush=True)
        fields, vectors = reference_fields(model, refs, queries, masks)
        for seed, images in subset:
            methods = dict(random=images[:2], dino=dino_selection(images, vectors), qwen=qwen[seed])
            for method, chosen in methods.items():
                selections.append(dict(category=category, seed=seed, method=method, first=chosen[0], second=chosen[1]))
            for k in (1, 2):
                # Reproduce stored random-reference patch fields as an implementation check.
                chosen = images[:k]
                baseline = fields[chosen[0]] if k == 1 else fields[chosen[0]].minimum(fields[chosen[1]])
                for split in ("validation", "test"):
                    with np.load(DIST / category / f"seed_{seed}/shot_{k}" / (split+".npz")) as arch:
                        meta = json.loads(str(arch["meta_json"]))
                        idx = frame.split.eq(split).to_numpy()
                        assert meta["references"] == chosen and meta["rel_paths"] == frame.image[idx].tolist()
                        saved = torch.from_numpy(arch["dists"]).cuda()
                        current = baseline[torch.from_numpy(idx.copy()).cuda()]
                        err = float((current-saved).abs().max())
                        raw, archived = score(current, op), score(saved, op)
                        score_err = float(np.abs(raw-archived).max())
                        auc_err = max(abs(roc_auc_score(y, raw[:, j])-roc_auc_score(y, archived[:, j]))
                                      for j in range(len(TAILS))) if split == "test" else 0.0
                        checks.append(dict(category=category, seed=seed, shot=k, split=split,
                                           max_patch_error=err, max_score_error=score_err, max_auroc_error=auc_err,
                                           historical_match=score_err <= 0.001 and auc_err <= 0.001))
                        if not checks[-1]["historical_match"]:
                            print("Historical discrepancy; use within-pilot comparisons:",
                                  category, seed, k, split, score_err, auc_err, flush=True)
                combos = list(itertools.combinations(images, k))
                scores = []
                for choice in combos:
                    field = fields[choice[0]] if k == 1 else fields[choice[0]].minimum(fields[choice[1]])
                    values = score(field, op)
                    scores.append(values)
                    for col, tail in enumerate(TAILS):
                        val, test = values[~is_test, col], values[is_test, col]
                        tau = float(np.quantile(val, 0.95, method="higher"))
                        pred = test > tau
                        row = dict(category=category, seed=seed, shot=k, tail=tail,
                                   refs="|".join(choice), auroc=roc_auc_score(y, test),
                                   ap=average_precision_score(y, test), threshold=tau,
                                   recall=pred[y].mean(), fpr=pred[~y].mean())
                        for method, chosen in methods.items():
                            row[method] = set(choice) == set(chosen[:k])
                        metrics.append(row)
                np.savez_compressed(RESULTS / f"scores_{category}_{seed}_{k}.npz",
                                    scores=np.array(scores), references=np.array(combos),
                                    images=frame.image.to_numpy(dtype=str), tails=np.array(TAILS))
            print("Scored", category, seed, flush=True)
    write_rows("all_combinations.csv", metrics)
    write_rows("selections.csv", selections)
    write_rows("fidelity.csv", checks)
    table = pd.DataFrame(metrics)
    keys = ["category", "seed", "shot", "tail"]
    values = ["auroc", "ap", "recall", "fpr"]
    paired = [table.loc[table[m], keys+values].assign(method=m) for m in ("random", "dino", "qwen")]
    paired.append(table.groupby(keys)[values].mean().reset_index().assign(method="uniform_pool"))
    paired = pd.concat(paired, ignore_index=True)
    paired.to_csv(RESULTS / "paired.csv", index=False)
    for keys in (["category", "method", "shot", "tail"], ["method", "shot", "tail"]):
        data = paired if "category" in keys else paired.groupby(["method", "shot", "tail", "seed"], as_index=False)[values].mean()
        summary = data.groupby(keys).agg(mean_auroc=("auroc","mean"), sd_auroc=("auroc","std"),
            min_auroc=("auroc","min"), mean_ap=("ap","mean"), mean_recall=("recall","mean"), mean_fpr=("fpr","mean"))
        name = "by_category" if "category" in keys else "macro"
        summary.to_csv(RESULTS / (name+".csv"))
    print("Completed. Largest baseline patch discrepancy:", max(r["max_patch_error"] for r in checks))


if __name__ == "__main__":
    main()
