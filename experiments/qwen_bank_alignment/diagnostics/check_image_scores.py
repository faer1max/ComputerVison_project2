"""Independently verify image metrics from all native fields using separable linear operators."""
import csv
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "qwen_spatial_bank"))
from run_bank import protocol


@lru_cache
def interpolate_and_smooth(n):
    coord = np.clip((np.arange(448) + .5)*n/448 - .5, 0, n-1)
    lo = coord.astype(int)
    w = (coord-lo)[:, None]
    unit = np.eye(n)
    interp = unit[lo]*(1-w) + unit[np.minimum(lo+1,n-1)]*w
    return torch.tensor(gaussian_filter1d(interp,4,axis=0),dtype=torch.float32,device="cuda")


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest")
    rows=[]
    for field in sorted((ROOT/"fields").glob("*/*.npz")):
        with np.load(field) as z:
            cube = torch.from_numpy(z["grids"]).cuda()
            info = json.loads(str(z["meta"]))
        group = info["category"]
        splits,_=protocol(group)
        nval=len(splits["validation"])
        labels=np.asarray([r["label"]=="anomaly" for r in splits["test"]])
        op=interpolate_and_smooth(cube.shape[-1])
        chunks=[]
        for batch in cube.split(16):
            maps = (op @ batch @ op.T).flatten(1)
            chunks.append(maps.topk(math.ceil(.003*448*448),sorted=False).values.mean(1).cpu().numpy())
        scores=np.concatenate(chunks)
        tau=np.quantile(scores[:nval],.95,method="higher")
        test=scores[nval:]
        rows.append(dict(variant=info["variant"],category=group,seed=info["seed"],
                         image_auroc=roc_auc_score(labels,test),image_threshold=tau,
                         test_fpr=float((test[~labels]>tau).mean()),recall=float((test[labels]>tau).mean())))
    with (HERE/"image_check.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
