"""Replay two equal-budget image gates and verify paired results independently of the evaluator."""
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from run import CROP, DATA, FULL, OUT, SIZE, directories, heatmap, quant


def selected_ids(frame, tau):
    selected = {"both_sides":set(), "normal_side":set()}
    # Keep the same number of peak crops and pixel-gray-window crops for each method.
    for _, candidates in frame[frame.review_image].groupby("review_pixel"):
        ranked = candidates.assign(
            distance=(candidates.score-tau).abs(),
            tie=candidates.id.map(lambda s:hashlib.sha256(s.encode()).hexdigest()),
        ).sort_values(["distance","tie"])
        lower=ranked[ranked.base==0]
        k=min(len(ranked)//2,len(lower))
        selected["both_sides"].update(ranked.id.iloc[:k])
        selected["normal_side"].update(lower.id.iloc[:k])
    return selected


def paired_counts(frame, selected):
    chosen=frame.id.isin(selected)
    decided=frame.decision.isin(["normal","defect"])
    if frame.loc[chosen,"decision"].isna().any():
        raise ValueError("Selected review has no response")
    base=frame.base.eq(1)
    final=base.where(~(chosen & decided),frame.decision.eq("defect"))
    y=frame.label.eq(1)
    return dict(test_images=len(y), reviewed=int(chosen.sum()), held=int(sum(chosen & ~decided)),
                fp=int(sum(final & ~y)), fn=int(sum(~final & y)),
                fpr=float(final[~y].mean()),fnr=float((~final[y]).mean()),risk=float((final!=y).mean()),
                corrected=int(sum((base!=y)&(final==y))),harmed=int(sum((base==y)&(final!=y))))


def verify_pixel_edits(directory, group, metrics):
    lo,tau,hi=group["pixel_thresholds"]
    corrected=harmed=0
    for r in group["items"]:
        if r["split"]!="test":
            continue
        path=directory/"pixel_edits"/(r["id"]+".npz")
        if not path.exists():
            continue
        with np.load(path) as edits:
            ids=edits["indices"]
            new=edits["values"]>tau
            assert str(edits["source_map"])==r["dino_map"]
        y,x=np.divmod(ids,SIZE)
        assert r["review_pixel"] and np.all((x>=r["x"])&(x<r["x"]+CROP)&(y>=r["y"])&(y<r["y"]+CROP))
        source=heatmap(r["dino_map"]).ravel()[ids]
        assert np.all((source>=lo)&(source<=hi)) and np.all((source>tau)!=new)
        truth=np.zeros(ids.size,bool)
        if r["mask"]:
            with Image.open(DATA/r["mask"]) as src:
                truth=np.asarray(src.convert("L").resize((SIZE,SIZE),Image.Resampling.NEAREST)).ravel()[ids]>0
        corrected+=int(sum(truth==new))
        harmed+=int(sum(truth!=new))
    assert (corrected,harmed)==(metrics["pixel_corrected"],metrics["pixel_harmed"])


def main():
    records,assignments,resources=[],[],[]
    for category,seed,directory in directories():
        group=json.loads((directory/"queue.json").read_text(encoding="utf8"))
        result=pd.read_csv(directory/"reviewed_images.csv")
        df=pd.DataFrame(group["items"]).merge(result[["id","decision"]],on="id",validate="one_to_one")
        test=df[df.split=="test"].copy()
        val=df[df.split=="validation"]
        original=FULL/"dino"/f"seed_{seed}/shot_2"/category
        raw=pd.read_csv(original/"test/predictions.csv")
        val_raw=pd.read_csv(original/"validation/predictions.csv")
        decisions=raw.score.gt(quant(val_raw.score,.95)).to_numpy()
        if raw.image.tolist()!=test.image.tolist() or not np.array_equal(decisions,test.base):
            raise ValueError("D0 differs from archived Part 2 DINO")
        offline=json.loads((directory/"offline_metrics.json").read_text(encoding="utf8"))
        actual=json.loads((directory/"reviewed_metrics.json").read_text(encoding="utf8"))
        verify_pixel_edits(directory,group,actual["pixel"])
        tau=group["image_thresholds"][1]
        selections=selected_ids(test,tau)
        assert len(selections["both_sides"])==len(selections["normal_side"])
        gates={"dino":set(),"all_gray":set(test.loc[test.review_image,"id"]),**selections}
        for name,ids in gates.items():
            values=paired_counts(test,ids)
            if name in ("dino","all_gray"):
                ref=(offline if name=="dino" else actual)["image"]
                assert all(values[k]==ref["direct_review"][k] for k in ["fp","fn"])
                assert all(values[k]==ref[k] for k in ["corrected","harmed"])
            records.append(dict(category=category,seed=seed,method=name,**values))
        for row in test.itertuples():
            assignments.append(dict(category=category,seed=seed,id=row.id,image=row.image,
                                    base=row.base,score=row.score,tau=tau,full_gray=row.review_image,
                                    both_sides=row.id in selections["both_sides"],
                                    normal_side=row.id in selections["normal_side"],decision=row.decision))
        # Check provenance and compute actual, distinct input counts.
        reused=new=cost_new=cost_total=0
        for path in (directory/"reviews").glob("*.json"):
            rec=json.loads(path.read_text(encoding="utf8"))
            tokens=rec["usage"]["total_tokens"]
            cost_total+=tokens
            if "reused_from" in rec:
                reused+=1
            else:
                new+=1
                cost_new+=tokens
        assert reused+new==sum(df.review_image | df.review_pixel)
        resources.append(dict(category=category,seed=seed,reused=reused,new=new,tokens_new=cost_new,
                              tokens_all=cost_total,validation_images=len(val)))
    pairs=pd.DataFrame(records)
    pairs.to_csv(OUT/"paired.csv",index=False)
    cols=["fpr","fnr","risk"]
    category=pairs.groupby(["method","category"])[cols].mean()
    category.to_csv(OUT/"by_category.csv")
    macro=category.groupby(level="method").mean()
    counts=pairs.groupby("method")[["reviewed","held","corrected","harmed"]].sum()
    summary=macro.join(counts)
    summary.to_csv(OUT/"macro.csv")
    pd.DataFrame(assignments).to_csv(OUT/"gate_assignments.csv",index=False)
    pd.DataFrame(resources).to_csv(OUT/"review_cost.csv",index=False)
    print(summary.to_string())


if __name__=="__main__":
    main()
