"""A paired text-only intervention on the fixed seed-42 whole-image queue."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from run import HERE, OUT, directories, quant, save
from review import URL, parse, request_data
from evaluate import image_metrics, reviewed_score


def variant(group,row):
    identity,payload=request_data(group,row)
    prompt=identity["prompt"]+"\n"+(HERE/"prompt_addition.txt").read_text(encoding="utf8").strip()
    payload["messages"][0]["content"][0]["text"]=prompt
    return dict(identity,prompt=prompt),payload


def fetch(directory,group,row,key):
    path=directory/"prompt_pilot"/(row["id"]+".json")
    identity,payload=variant(group,row)
    if path.exists():
        rec=json.loads(path.read_text(encoding="utf8"))
        if rec["identity"]!=identity:
            raise ValueError("Prompt pilot input changed")
        parse(rec["raw"],True)
        return
    with requests.Session() as session:
        session.trust_env=False
        for attempt in range(1,4):
            start=time.monotonic()
            try:
                response=session.post(URL,json=payload,headers={"Authorization":"Bearer "+key},
                                      allow_redirects=False,timeout=(8,300))
                if response.status_code!=200:
                    raise RuntimeError(f"HTTP {response.status_code}")
                rec=response.json()
                raw=rec["choices"][0]["message"]["content"]
                answer=parse(raw,True)
            except (requests.RequestException,RuntimeError,ValueError,KeyError,TypeError,AttributeError):
                if attempt==3:
                    raise
                time.sleep(2**attempt)
                continue
            save(path,dict(identity=identity,raw=raw,result=answer,model_returned=rec.get("model"),
                           usage=rec.get("usage"),attempt=attempt,seconds=round(time.monotonic()-start,3)))
            print(directory.name,row["id"],answer["decision"],flush=True)
            return


def summarize(groups):
    records,images=[],[]
    for directory,g in groups:
        items=g["items"]
        answers={"original":{},"added_text":{}}
        for row in items:
            if not row["review_image"]:
                continue
            identity,_=request_data(g,row)
            changed,_=variant(g,row)
            assert {k for k in identity if identity[k]!=changed[k]}=={"prompt"}
            for name,folder,expected in (("original","reviews",identity),("added_text","prompt_pilot",changed)):
                record=json.loads((directory/folder/(row["id"]+".json")).read_text(encoding="utf8"))
                if record["identity"]!=expected or record["model_returned"]!=identity["model"]:
                    raise ValueError("Prompt pairing failed")
                answers[name][row["id"]]=parse(record["raw"],True)["decision"]
        for name,decision in answers.items():
            limits=g["image_thresholds"]
            score=np.array([reviewed_score(r["score"],decision.get(r["id"]),limits) for r in items])
            is_test=np.array([r["split"]=="test" for r in items])
            y=np.array([r["label"] for r in items],bool)[is_test]
            base=np.array([r["base"] for r in items],bool)[is_test]
            test_scores=score[is_test]
            pred=test_scores>limits[1]
            held=np.array([decision.get(r["id"])=="uncertain" for r in items])[is_test]
            for row,v in zip(items,score,strict=True):
                images.append(dict(category=g["category"],id=row["id"],method=name,
                                   selected=row["review_image"],decision=decision.get(row["id"]),
                                   base=row["base"],score=float(v),final=int(v>limits[1]),truth=row["label"]))
            records.append(dict(category=g["category"],method=name,
                                **image_metrics(test_scores,y,limits[1]),
                                reviewed=sum(r["review_image"] and r["split"]=="test" for r in items),
                                held=int(held.sum()),coverage=float((~held).mean()),
                                risk_on_decided=float((pred[~held]!=y[~held]).mean()),
                                corrected=int(sum((base!=y)&(pred==y))),harmed=int(sum((base==y)&(pred!=y))),
                                recalibrated_fnr=image_metrics(test_scores,y,quant(score[~is_test],.95))["fnr"]))
    df=pd.DataFrame(records)
    df.to_csv(OUT/"prompt_pilot.csv",index=False)
    pd.DataFrame(images).to_csv(OUT/"prompt_pilot_images.csv",index=False)
    print(df[["category","method","fp","fn","held","corrected","harmed"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["review","summarize"])
    parser.add_argument("--key-file",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    groups=[(d,json.loads((d/"queue.json").read_text(encoding="utf8"))) for _,s,d in directories() if s==42]
    if args.action=="summarize":
        summarize(groups)
    else:
        key=args.key_file.read_text(encoding="utf-8-sig").strip() if args.key_file else os.environ["CAMPUS_LLM_KEY"]
        failures=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks={pool.submit(fetch,d,g,r,key):(d.name,r["id"]) for d,g in groups for r in g["items"]
                   if r["review_image"]}
            for task in as_completed(tasks):
                try:
                    task.result()
                except Exception as err:
                    failures.append((*tasks[task],type(err).__name__))
        if failures:
            raise RuntimeError(f"Unfinished pilot cases: {failures}")
