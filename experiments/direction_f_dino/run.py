"""Paired DINO-only experiment. Reuse frozen Direction F prompts, geometry and evaluators."""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "direction_f_qwen"
sys.path.insert(0, str(SHARED))
from prepare import (CATEGORIES, SEEDS, CROP, SIZE, DATA, FULL, ROOT, candidate, heatmap,
                     image_score, quant, rows, save)
from review import parse, request_data, run_job
from evaluate import evaluate

OUT = HERE / "results"


def directories():
    for category in CATEGORIES:
        for seed in SEEDS:
            yield category, seed, OUT / f"{category}_{seed}"


def make_group(category, seed):
    directory = FULL / "dino" / f"seed_{seed}/shot_2" / category
    refs = json.loads((directory/"run.json").read_text())["references"]
    ref_rows = [r for r in rows(ROOT/"part2/reference_selections.csv")
                if (r["category"],r["seed"],r["shot"]) == (category,str(seed),"2")]
    expected = [r["image"] for r in sorted(ref_rows,key=lambda r:int(r["rank"]))]
    official = {(r["image"],r["split"]):r["label"] for r in rows(DATA/"split_csv/1cls.csv")
                if r["object"] == category}
    if refs != expected or len(set(refs))!=2 or any(official.get((p,"train"))!="normal" for p in refs):
        raise ValueError("DINO reference pair mismatch")
    items, val_fields = [], []
    seen = set(refs)
    max_error = 0.
    for split in ("validation","test"):
        for i, r in enumerate(rows(directory/split/"predictions.csv")):
            image = r["image"]
            if (image in seen or r["object"]!=category or r["split"]!=("train" if split=="validation" else "test")
                    or official.get((image,r["split"]))!=r["label"]
                    or split=="validation" and r["label"]!="normal"):
                raise ValueError("Unexpected split or duplicate image")
            seen.add(image)
            path = (directory/split/"maps"/f"{i:04d}.npy").relative_to(ROOT).as_posix()
            if Path(r["map_path"]).name != Path(path).name:
                raise ValueError("DINO map index mismatch")
            field = heatmap(path)
            raw = image_score(field, .01)
            max_error = max(max_error,abs(raw-float(r["score"])))
            if max_error>1e-6:
                raise ValueError("DINO top-1% score differs from archive")
            if split=="validation":
                val_fields.append(field)
            items.append(dict(id=f"{split}_{i:04d}", split=split,image=image,mask=r["mask"],
                              label=int(r["label_id"]),dino_map=path,raw_score=raw))
    n = len(val_fields)
    val = np.array([r["raw_score"] for r in items[:n]])
    mu, sd = float(val.mean()), float(val.std(ddof=1))
    if sd<=0:
        raise ValueError("Degenerate validation distribution")
    lo,tau,hi = quant((val-mu)/sd,[.90,.95,.975])
    if not lo<tau<hi:
        raise ValueError("Degenerate validation quantiles")
    raw_tau = quant(val,.95)
    pl,pt,ph = quant(np.stack(val_fields),[.985,.99,.995]).astype(float)
    cutoff = int(quant([candidate(f,pl,ph)[2] for f in val_fields],.95))
    for i,row in enumerate(items):
        f = val_fields[i] if i<n else heatmap(row["dino_map"])
        score = (row["raw_score"]-mu)/sd
        x,y,count = candidate(f,pl,ph)
        whole = bool(lo<=score<=hi)
        local = count>cutoff
        if whole and not local:
            py,px=np.unravel_index(f.argmax(),f.shape)
            x,y=(int(np.clip(v-CROP//2,0,SIZE-CROP)) for v in (px,py))
        base=int(score>tau)
        if base!=int(row["raw_score"]>raw_tau):
            raise ValueError("Standardization changed the binary baseline")
        row.update(score=score,base=base,x=x,y=y,gray_count=count,review_image=whole,review_pixel=local)
    return dict(category=category,seed=seed,references=refs,image_source="Part 2 DINO",
                mean=mu,sd=sd,image_thresholds=[lo,tau,hi],pixel_thresholds=[pl,pt,ph],
                pixel_gate=cutoff,max_archive_error=max_error,items=items)


def prepare_all():
    for category,seed,directory in directories():
        g=make_group(category,seed)
        # Independently recomputed local routing must agree with the earlier DINO pixel branch.
        previous=SHARED/"results"/directory.name
        old=json.loads((previous/"queue.json").read_text(encoding="utf8"))
        if (old["references"]!=g["references"] or old["pixel_thresholds"]!=g["pixel_thresholds"]
                or old["pixel_gate"]!=g["pixel_gate"]):
            raise ValueError("Reference or pixel calibration drift")
        reused = needed = 0
        for r,prior in zip(g["items"],old["items"],strict=True):
            keys=["id","split","image","review_pixel","gray_count"]
            if r["review_pixel"]:
                keys+=["x","y"]
            if any(r[k]!=prior[k] for k in keys):
                raise ValueError("Source pairing or pixel gate drift")
            if not (r["review_image"] or r["review_pixel"]):
                continue
            needed+=1
            path=previous/"reviews"/(r["id"]+".json")
            if not path.exists():
                continue
            stored=json.loads(path.read_text(encoding="utf8"))
            identity,_=request_data(g,r)
            if stored["identity"]!=identity:
                continue
            parse(stored["raw"],r["review_image"])
            target=directory/"reviews"/path.name
            if not target.exists():
                save(target,dict(stored,reused_from=path.relative_to(ROOT).as_posix()))
            reused+=1
        save(directory/"queue.json",g)
        print(directory.name,"required",needed,"identical historical requests",reused,flush=True)


def review_missing(args):
    key = (args.key_file.read_text(encoding="utf-8-sig").strip() if args.key_file
           else os.environ["CAMPUS_LLM_KEY"])
    jobs=[]
    for _,_,directory in directories():
        g=json.loads((directory/"queue.json").read_text(encoding="utf8"))
        jobs.extend((directory,g,r) for r in g["items"]
                    if (r["review_image"] or r["review_pixel"])
                    and not (directory/"reviews"/(r["id"]+".json")).exists())
    print("Uncached requests",len(jobs),flush=True)
    failures=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(run_job,job,key):(job[0].name,job[2]["id"]) for job in jobs}
        for task in as_completed(pending):
            try:
                task.result()
            except Exception as err:
                failures.append((*pending[task],str(err) if isinstance(err,RuntimeError) else type(err).__name__))
    if failures:
        raise RuntimeError(f"Outstanding reviews: {failures}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["prepare","review","evaluate"])
    ap.add_argument("--key-file",type=Path)
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    if args.action=="prepare":
        prepare_all()
    elif args.action=="review":
        review_missing(args)
    else:
        for offline,name in ((True,"offline"),(False,"reviewed")):
            metrics=[evaluate(directory,offline) for _,_,directory in directories()]
            pd.json_normalize(metrics).to_csv(OUT/f"{name}.csv",index=False)


if __name__=="__main__":
    main()
