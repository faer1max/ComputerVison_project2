"""Evaluate paired native-grid banks, plus the shared-mask and interpolation controls."""
import argparse
import hashlib
import json

import cv2
import numpy as np
import pandas as pd

from metric_eval import evaluate_maps
from run_bank import CATEGORIES, DATA, HERE, HIST, ROOT, SEEDS, field_path, protocol

OUT = HERE / "results"


def score_model(name, categories):
    for category in categories:
        splits, refs = protocol(category)
        paths = [r["image"] for rows in splits.values() for r in rows]
        for seed in SEEDS:
            field = field_path(name, category, seed)
            with np.load(field) as archive:
                meta = json.loads(str(archive["meta"]))
                assert archive["paths"].tolist() == paths and meta["refs"] == refs[seed]
                grids = archive["grids"]
            masks, archived = [], []
            for split, rows in splits.items():
                with np.load(HIST / category / f"seed_{seed}/shot_2" / (split+".npz")) as z:
                    old = json.loads(str(z["meta_json"]))
                    assert old["rel_paths"] == [r["image"] for r in rows] and old["references"] == refs[seed]
                    masks.append(z["mask"].reshape(-1,32,32))
                    if name == "dino":
                        archived.append(z["dists"].reshape(-1,32,32))
            common = grids if grids.shape[1:] == (32,32) else np.stack(
                [cv2.resize(x,(32,32),interpolation=cv2.INTER_LINEAR) for x in grids])
            masked = common * np.concatenate(masks)
            conditions = {"native": grids, "shared_mask": masked}
            if name == "qwen":
                conditions["unmasked_grid32"] = common
            sha = hashlib.sha256(field.read_bytes()).hexdigest()
            for method, data in conditions.items():
                target = OUT / "rows" / f"{name}_{category}_{seed}_{method}.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and json.loads(target.read_text(encoding="utf8"))["field_sha256"] == sha:
                    continue
                n = len(splits["validation"])
                values = evaluate_maps(data[:n], data[n:], splits["test"], DATA)
                row = dict(encoder=name, category=category, seed=seed, condition=method,
                           field_sha256=sha, **values)
                if name == "dino" and method == "shared_mask":
                    row["max_archived_patch_diff"] = float(np.max(np.abs(data - np.concatenate(archived))))
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, indent=2, allow_nan=False),encoding="utf8")
                tmp.replace(target)
            print("Scored", name, category, seed, flush=True)


def summarize():
    rows = pd.DataFrame([json.loads(p.read_text(encoding="utf8")) for p in sorted((OUT/"rows").glob("*.json"))])
    if len(rows) != 90 or rows.duplicated(["encoder","category","condition","seed"]).any():
        raise RuntimeError("Expected 90 unique rows (36 DINO and 54 Qwen)")
    rows.to_csv(OUT/"per_seed.csv",index=False)
    cols = ["image_auroc","image_ap","pixel_auroc","pixel_ap","aupro","test_fpr","recall","small_recall"]
    by_cat = rows.groupby(["encoder","condition","category"])[cols].mean()
    by_cat.to_csv(OUT/"by_category.csv")
    macro = by_cat.groupby(["encoder","condition"]).mean()
    macro.to_csv(OUT/"macro.csv")
    pairs = rows[rows.condition.isin(["native","shared_mask"])].pivot(
        index=["condition","category","seed"],columns="encoder",values=cols)
    (pairs.xs("qwen",axis=1,level=1)-pairs.xs("dino",axis=1,level=1)).to_csv(OUT/"paired_deltas.csv")
    history = pd.read_csv(ROOT/"part3/direction_a/local/agg_simple_image.csv")
    history = history[(history.shot == 2) & (history.space == "m448") & (history.stat == "topk0.3%")]
    dino = rows[(rows.encoder == "dino") & (rows.condition == "shared_mask")]
    check = dino[["category","seed","image_auroc","test_fpr","max_archived_patch_diff"]].merge(
        history[["category","seed","auroc","fpr"]],on=["category","seed"],validate="one_to_one")
    assert len(check) == len(CATEGORIES)*len(SEEDS)
    check["delta_auroc"] = check.image_auroc - check.auroc
    check["delta_fpr"] = check.test_fpr - check.fpr
    check.to_csv(OUT/"historical_check.csv",index=False)
    performance = []
    for p in sorted((HERE/"fields").glob("*/*.npz")):
        with np.load(p) as z:
            performance.append(json.loads(str(z["meta"])))
    pd.DataFrame(performance).to_csv(OUT/"runtime.csv",index=False)
    print(macro.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",choices=("dino","qwen","summarize"))
    ap.add_argument("--categories",nargs="+",choices=CATEGORIES,default=CATEGORIES)
    args = ap.parse_args()
    if args.model == "summarize":
        summarize()
    else:
        score_model(args.model,args.categories)
