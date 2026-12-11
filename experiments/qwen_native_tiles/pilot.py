"""Paired native-resolution pixel inspection pilot. All new data are written here."""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/VisA"
OUT = HERE / "results"
CATS = ("capsules", "cashew", "candle", "chewinggum", "fryum", "pipe_fryum")
DEV = CATS[:2]
URL = os.environ.get("QWEN_API_BASE", "").rstrip("/") + "/chat/completions"
MODEL = "qwen3-vl-plus"
TASK = """Inspect the product {category}. Panels 1 and 2 show whole normal references. Panel 3 is the query.
Inspect only the rectangle with the cyan 4-by-4 grid. The lines are guides, not evidence.
Report D for a cell overlapping a visible product defect, N for no visible defect, U for ambiguous.
Rows go top to bottom, columns left to right. Return JSON with evidence (one short sentence)
and grid (four strings of exactly four uppercase D/N/U letters)."""
SEED_SKILL = (HERE / "initial_skill.md").read_text(encoding="utf8").strip()

def digest(data):
    if isinstance(data,str):
        data=data.encode("utf8")
    return hashlib.sha256(data).hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)

@lru_cache(maxsize=None)
def group(cat):
    family="direction_f_dino" if cat in ("capsules","pipe_fryum") else "direction_f_six"
    return read(HERE.parent/family/"results"/(cat+"_42")/"queue.json")

def mask(row):
    if not row["label"]:
        return np.zeros((448,448),bool)
    with Image.open(DATA/row["mask"]) as im:
        return np.array(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0

def prepare():
    cases=[]
    for cat in CATS:
        pools={"normal":[],"small":[]}
        for row in group(cat)["items"]:
            if row["split"]!="test":
                continue
            area=int(mask(row).sum())
            if row["label"] and not 0<area<.002*448*448:
                continue
            bucket="small" if row["label"] else "normal"
            pools[bucket].append(dict(row,category=cat,area=area,bucket=bucket,
                                      uid=cat+"_"+row["id"]))
        for bucket,pool in pools.items():
            pool.sort(key=lambda row:digest("native-tiles-v1/"+row["image"]))
            splits=([("train",2),("selection",2)] if cat in DEV else [])+[("test",2 if bucket=="small" else 1)]
            offset=0
            for split,n in splits:
                selected=pool[offset:offset+n]
                assert len(selected)==n
                cases.extend(dict(row,split=split) for row in selected)
                offset+=n
    assert len({r["image"] for r in cases})==len(cases)==34
    manifest=OUT/"manifest.json"
    if manifest.exists() and read(manifest)!=cases:
        raise RuntimeError("Frozen manifest differs")
    save(manifest,cases)
    print("Frozen image splits: train 8, selection 8, test 18",flush=True)

def panel_sheet(row,quadrant,view):
    with Image.open(DATA/row["image"]) as im:
        query=im.convert("RGB")
    w,h=query.size
    dx,dy=quadrant%2,quadrant//2
    bounds=(dx*w//2,dy*h//2,(dx+1)*w//2,(dy+1)*h//2)
    if view=="tile":
        query=query.crop(bounds)
        x=y=0
        size=448
    elif view=="whole":
        x,y,size=dx*224,dy*224,224
    else:
        raise ValueError(view)
    query=query.resize((448,448),Image.Resampling.BILINEAR)
    pen=ImageDraw.Draw(query)
    for i in range(5):
        pos=min(size-1,i*size//4)
        pen.line((x+pos,y,x+pos,y+size-1),fill="cyan",width=1)
        pen.line((x,y+pos,x+size-1,y+pos),fill="cyan",width=1)
    sheet=Image.new("RGB",(896,944),"white")
    pen=ImageDraw.Draw(sheet)
    for i,path in enumerate(group(row["category"])["references"]):
        with Image.open(DATA/path) as im:
            sheet.paste(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR),(448*i,24))
        pen.text((448*i+5,3),f"{i+1} NORMAL REFERENCE",fill="black",font_size=15)
    sheet.paste(query,(0,496))
    pen.text((5,475),"3 QUERY",fill="black",font_size=15)
    enc=io.BytesIO()
    sheet.save(enc,"JPEG",quality=95,subsampling=0)
    return enc.getvalue()

def key():
    env=os.environ.get("CAMPUS_LLM_KEY","").strip()
    if env:return env
    return Path(os.environ["CAMPUS_LLM_KEY_FILE"]).read_text(encoding="utf-8-sig").strip()

def parse(raw):
    raw=raw.strip()
    if raw.startswith("```"):
        raw=raw.split("\n",1)[1].rsplit("```",1)[0].strip()
    obj=json.loads(raw)
    grid=obj["grid"]
    # Spaces between the four letters do not encode additional cells.
    if isinstance(grid,list) and all(isinstance(s,str) for s in grid):
        grid=["".join(s.split()) for s in grid]
        obj["grid"]=grid
    if (not isinstance(obj["evidence"],str) or not obj["evidence"].strip() or
        not isinstance(grid,list) or len(grid)!=4 or any(not isinstance(s,str) or len(s)!=4 or set(s)-set("DNU") for s in grid)):
        raise ValueError("Invalid grid")
    return obj

def infer(row,quad,view,skill):
    tag=digest(skill)[:16]
    path=OUT/"calls"/tag/view/row["uid"]/f"q{quad}.json"
    prompt=TASK.format(category=row["category"])+"\n\nInspection guidance:\n"+skill
    data=panel_sheet(row,quad,view)
    identity=dict(model=MODEL,temperature=0,max_tokens=380,prompt=prompt,sheet_hash=digest(data))
    if path.exists():
        obj=read(path)
        if obj["identity"]!=identity or obj["model"]!=MODEL or parse(obj["raw"])!=obj["answer"]:
            raise ValueError("Cache mismatch "+str(path))
        return obj
    content=[{"type":"text","text":prompt},{"type":"image_url","image_url":{"url":
             "data:image/jpeg;base64,"+base64.b64encode(data).decode("ascii")}}]
    payload=dict(model=MODEL,temperature=0,max_tokens=380,messages=[dict(role="user",content=content)])
    with requests.Session() as session:
        session.trust_env=False
        for attempt in range(3):
            try:
                response=session.post(URL,json=payload,headers={"Authorization":"Bearer "+key()},
                                      timeout=(8,110),allow_redirects=False)
                if response.status_code in (408,429,500,502,503,504):
                    raise requests.Timeout("gateway "+str(response.status_code))
                if response.status_code!=200:
                    raise RuntimeError("gateway HTTP "+str(response.status_code))
                reply=response.json()
                if reply["model"]!=MODEL:raise RuntimeError("unexpected target model")
                raw=reply["choices"][0]["message"]["content"]
                try:
                    answer=parse(raw)
                except (ValueError,KeyError,TypeError):
                    issue=OUT/"format_errors"/tag/view/row["uid"]/f"q{quad}_{digest(raw)[:14]}.json"
                    save(issue,dict(raw=raw,model=reply["model"],usage=reply.get("usage",{})))
                    raise
                obj=dict(identity=identity,answer=answer,raw=raw,model=reply["model"],
                         usage=reply.get("usage",{}),attempt=attempt+1)
                save(path,obj)
                return obj
            except (requests.ConnectionError,requests.Timeout,ValueError,KeyError) as exc:
                if attempt==2:raise RuntimeError(f"{row['uid']} q{quad}: {type(exc).__name__} {exc}") from exc
                time.sleep(2**attempt)

def collect(cases,views,skill,workers=8):
    jobs=[(r,q,v) for r in cases for q in range(4) for v in views]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(infer,r,q,v,skill):(r["uid"],q,v) for r,q,v in jobs}
        for i,future in enumerate(as_completed(futures),1):
            try:future.result()
            except Exception:
                for other in futures:other.cancel()
                raise
            if i%24==0 or i==len(jobs):print(f"Validated {i}/{len(jobs)} region replies",flush=True)

def cached_grids(row,view,skill):
    grid=np.empty((8,8),dtype="U1")
    evidence=[]
    for q in range(4):
        path=OUT/"calls"/digest(skill)[:16]/view/row["uid"]/f"q{q}.json"
        obj=read(path)["answer"]
        y,x=q//2*4,q%2*4
        grid[y:y+4,x:x+4]=np.array([list(s) for s in obj["grid"]])
        evidence.append(obj["evidence"])
    return grid,evidence

def counts(pred,truth):
    return dict(tp=int((pred&truth).sum()),fp=int((pred&~truth).sum()),
                fn=int((~pred&truth).sum()),tn=int((~pred&~truth).sum()))

def ratio(a,b):
    return a/b if b else None

def evaluate(row,view,skill):
    truth=mask(row)
    gt=truth.reshape(8,56,8,56).any(axis=(1,3))
    score=np.load(ROOT/row["dino_map"])
    lo,tau,hi=group(row["category"])["pixel_thresholds"]
    base=score>tau
    if view in ("dino","prior_one_window"):
        if view=="prior_one_window" and row["review_pixel"]:
            family="direction_f_dino" if row["category"] in ("capsules","pipe_fryum") else "direction_f_six"
            directory=HERE.parent/family/"results"/(row["category"]+"_42")
            # A routed request with no disagreement has a reply but no sparse edit file.
            previous=read(directory/"reviews"/(row["id"]+".json"))["result"]["grid"]
            x,y=row["x"],row["y"]
            crop=score[y:y+112,x:x+112]
            labels=np.array([list(s) for s in previous]).repeat(28,0).repeat(28,1)
            eligible=(lo<=crop)&(crop<=hi)
            part=base[y:y+112,x:x+112]
            part[eligible&(labels=="D")]=True
            part[eligible&(labels=="N")]=False
            changed=np.flatnonzero(base!=(score>tau))
            path=directory/"pixel_edits"/(row["id"]+".npz")
            archived=np.load(path)["indices"] if path.exists() else np.array([],dtype=int)
            assert np.array_equal(changed,archived)
        return dict(uid=row["uid"],category=row["category"],bucket=row["bucket"],view=view,
                    pixels=counts(base,truth))
    grid,evidence=cached_grids(row,view,skill)
    gc=counts(grid=="D",gt)
    soft=(2*gc["tp"]/(2*gc["tp"]+gc["fp"]+gc["fn"]) if gt.any() else float((grid=="N").mean()))
    pixgrid=grid.repeat(56,axis=0).repeat(56,axis=1)
    revised=base.copy()
    eligible=(lo<=score)&(score<=hi)
    revised[eligible&(pixgrid=="D")]=True
    revised[eligible&(pixgrid=="N")]=False
    trace=dict(true_pixels=int(truth.sum()),true_eligible=int((truth&eligible).sum()),
               d_true=int((truth&(pixgrid=="D")).sum()),
               d_true_eligible=int((truth&eligible&(pixgrid=="D")).sum()),
               recovered=int((truth&~base&revised).sum()),lost=int((truth&base&~revised).sum()))
    return dict(uid=row["uid"],category=row["category"],bucket=row["bucket"],view=view,
                pixels=counts(revised,truth),coarse_pixels=counts(pixgrid=="D",truth),cells=gc,writeback=trace,
                uncertain=int((grid=="U").sum()),hits=int(gc["tp"]>0),soft=soft,
                grid=["".join(s) for s in grid],truth=["".join("D" if a else "N" for a in s) for s in gt],
                evidence=evidence)

def summarize(items):
    out=dict(images=len(items))
    for level in ("pixels","coarse_pixels","cells"):
        if level not in items[0]:continue
        c={k:sum(r[level][k] for r in items) for k in ("tp","fp","fn","tn")}
        tp,fp,fn,tn=(c[k] for k in ("tp","fp","fn","tn"))
        out[level]=dict(**c,dice=ratio(2*tp,2*tp+fp+fn),recall=ratio(tp,tp+fn),fpr=ratio(fp,fp+tn))
    if "cells" in items[0]:
        out["writeback"]={k:sum(r["writeback"][k] for r in items) for k in items[0]["writeback"]}
        out.update(small_images_hit=sum(r["hits"] for r in items if r["bucket"]=="small"),
                   abnormal_calls_on_normals=sum(r["cells"]["fp"]>0 for r in items if r["bucket"]=="normal"),
                   uncertain_cells=sum(r["uncertain"] for r in items),mean_soft=np.mean([r["soft"] for r in items]))
    return out

def report(cases,best):
    records={}
    for name,view,skill in [("DINO","dino",""),("prior_one_window","prior_one_window",""),("whole_seed","whole",SEED_SKILL),
                            ("tile_seed","tile",SEED_SKILL),("tile_selected","tile",best)]:
        records[name]=[evaluate(r,view,skill) for r in cases]
    save(OUT/"test_per_image.json",records)
    summary={name:summarize(items) for name,items in records.items()}
    save(OUT/"test_summary.json",summary)
    return summary

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","training","selection","test"])
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if args.action=="prepare":prepare()
    else:
        cases=read(OUT/"manifest.json")
        split={"training":"train","selection":"selection","test":"test"}[args.action]
        cases=[r for r in cases if r["split"]==split]
        if args.action=="test":
            best=(OUT/"best_skill.md").read_text(encoding="utf8").strip()
            collect(cases,["whole","tile"],SEED_SKILL,args.workers)
            if best!=SEED_SKILL:collect(cases,["tile"],best,args.workers)
            report(cases,best)
        else:collect(cases,["tile"],SEED_SKILL,args.workers)

