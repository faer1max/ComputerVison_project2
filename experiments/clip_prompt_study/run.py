"""Run frozen wording, soft-prompt and free-prototype experiments on matched folds."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from cache import DATA, MANIFEST, OUT, ROOT, feature_path, records
from course_inputs import shared_mask
sys.path.insert(0, str(ROOT / "experiments/cross_category_study"))
from dino_real_metrics import ranking_metrics
from dino_real_data import FRACTIONS, GROUPS, common


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


@lru_cache(maxsize=960)
def mask(path):
    return shared_mask(DATA / path if path else None)


def features(rows):
    return torch.from_numpy(np.stack([np.load(feature_path(row)) for row in rows])).cuda()


def batch(rows):
    x = features(rows)
    y = torch.tensor([row["label"] == "anomaly" for row in rows], device="cuda", dtype=torch.long)
    masks = torch.from_numpy(np.stack([mask(row["mask"]) for row in rows])).cuda().float()
    return x[:,0], x[:,1:], y, masks


@torch.no_grad()
def maps_for(rows, proto):
    maps, native = [], []
    proto = proto.detach().float().cuda()
    for start in range(0, len(rows), 8):
        x = features(rows[start:start+8])
        scores = (x @ proto.T / .07).softmax(-1)
        native.extend(scores[:,0,1].cpu().tolist())
        grid = scores[:,1:].transpose(1,2).reshape(-1,2,32,32)
        up = F.interpolate(grid, (448,448), mode="bilinear", align_corners=False)
        heat = ((up[:,1] + 1 - up[:,0]) / 2).cpu().numpy()
        maps.extend(gaussian_filter(heat, sigma=(0,4,4)))
    return maps, native


def evaluate(rows, proto, f, full):
    maps, native = maps_for(rows, proto)
    truth = [mask(row["mask"]).astype(bool) for row in rows]
    labels = [row["label"] == "anomaly" for row in rows]
    positives = np.concatenate([m[t] for m,t in zip(maps,truth) if t.any()])
    negatives = np.concatenate([m[~t] for m,t in zip(maps,truth)])
    negatives.sort()
    auc, ap = ranking_metrics(positives, negatives)
    image_scores = [common.image_score(m,f) for m in maps]
    out = dict(image_auroc=roc_auc_score(labels,image_scores), pixel_auroc=auc, pixel_ap=ap,
               native_auroc=roc_auc_score(labels,native))
    if full:
        small = [ranking_metrics(m[t], np.sort(m[~t]))[1] for m,t in zip(maps,truth) if 0<t.mean()<=.01]
        out.update(small_defect_ap=float(np.mean(small)) if small else None, small_count=len(small))
    return out


def choose_fraction(split, categories, proto):
    aurocs = {f:[] for f in FRACTIONS}
    for cat in categories:
        rows = split[cat]["holdout"]
        maps, _ = maps_for(rows,proto)
        labels = [row["label"]=="anomaly" for row in rows]
        for f in FRACTIONS:
            aurocs[f].append(roc_auc_score(labels,[common.image_score(m,f) for m in maps]))
    means = {f:float(np.mean(v)) for f,v in aurocs.items()}
    return max(means,key=lambda f:(means[f],-abs(np.log(f/.01)))), means


def main():
    from clip_model import load_model, text_features
    from fit import fit
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    raw, lookup = records()
    split = {cat:{name:[lookup[r["image"]] for r in group[name]] for name in ("train","holdout","test")}
             for cat,group in raw.items()}
    if not all(feature_path(r).is_file() for r in lookup.values()):
        raise RuntimeError("Finish cache.py before training")
    model, learner = load_model("cuda")
    weights = {name:p.detach().clone() for name,p in learner.named_parameters()
               if name in ("ctx_pos","ctx_neg") or name.startswith("compound_prompts_text.")}
    with torch.no_grad():
        hard = {arm:text_features(model,learner,arm).detach().float().cpu() for arm in ("P0","P1","P2","P3")}
    for cat in raw:
        rows = split[cat]["test"][:1]
        maps, native = maps_for(rows,hard["P0"])
        archive = ROOT / "outputs/course448/part2/full/clip" / cat / "test"
        ref = pd.read_csv(archive/"predictions.csv")
        match = ref[ref.image.eq(rows[0]["image"])].iloc[0]
        old = np.load(archive/"maps"/Path(match.map_path).name)
        delta = float(np.abs(maps[0]-old).max())
        print("baseline check",cat,delta,flush=True)
        if delta > .003 or abs(native[0]-match.native_score)>.003:
            raise RuntimeError("Part 2 baseline mismatch")
    selections, trained = {}, {}
    for fold, cats in GROUPS.items():
        f, scores = choose_fraction(split,cats,hard["P0"])
        selections[fold] = dict(fraction=f,validation=scores)
        save(OUT/"fraction_selection.json", selections)
        print("source",fold,"f",f,flush=True)
        train_rows = [r for cat in cats for r in split[cat]["train"]]
        def validate(prototypes):
            results=[evaluate(split[cat]["holdout"],prototypes,f,False) for cat in cats]
            return float(np.mean([[a["image_auroc"],a["pixel_auroc"]] for a in results]))
        for seed in (101,102,103):
            for arm in ("free","soft"):
                with torch.no_grad():
                    for name,p in learner.named_parameters():
                        if name in weights:
                            p.copy_(weights[name])
                dest = OUT/"training"/fold/arm/str(seed)
                print("fit",fold,arm,seed,flush=True)
                trained[fold,arm,seed] = fit(arm,seed,model,learner,train_rows,batch,validate,dest).detach().cpu()
    all_results=[]
    for fold, cats in GROUPS.items():
        target = GROUPS["B" if fold=="A" else "A"]
        f=selections[fold]["fraction"]
        jobs = [(arm,0,t) for arm,t in hard.items()]
        jobs += [(arm,seed,t) for (ff,arm,seed),t in trained.items() if ff==fold]
        for arm,seed,t in jobs:
            for cat in target:
                path=OUT/"target"/fold/arm/str(seed)/(cat+".json")
                if not path.is_file():
                    result=evaluate(split[cat]["test"],t,f,True)
                    save(path,dict(fold=fold,arm=arm,seed=seed,category=cat,**result))
                all_results.append(json.loads(path.read_text(encoding="utf8")))
            print("scored",fold,arm,seed,flush=True)
    df=pd.DataFrame(all_results)
    df.to_csv(OUT/"per_category.csv",index=False)
    cols=["image_auroc","native_auroc","pixel_auroc","pixel_ap","small_defect_ap"]
    table=df.groupby(["arm","category"])[cols].mean().groupby("arm").mean()
    table.to_csv(OUT/"macro.csv")
    assert len(df)==60 and len(table)==6
    save(OUT/"COMPLETE.json",dict(manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                                  trained_runs=len(trained),test_category_evaluations=len(df)))
    print(table.to_string(),flush=True)


if __name__=="__main__":
    main()
