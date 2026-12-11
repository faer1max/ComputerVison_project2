"""Explore uncertainty of the original eight paired validation examples without model calls."""
from itertools import product
import numpy as np
from experiment import OLD, OUT, pilot


def main():
    gate = pilot.read(OLD / "gate.json")
    rows = {r["uid"]:r for r in pilot.read(OLD / "manifest.json")}
    groups = [[i for i,uid in enumerate(gate["uid"]) if rows[uid]["bucket"]==bucket]
              for bucket in ("normal","small")]
    delta=np.array(gate["candidate_scores"])-np.array(gate["base_scores"])
    signs=np.array(list(product((-1,1),repeat=len(delta))))
    exact=float(np.mean(np.abs((signs*delta).mean(axis=1))>=abs(delta.mean())-1e-12))
    n_group=[len(i) for i in groups]
    rng=np.random.default_rng(20261210)
    ids=np.concatenate([rng.choice(g,(20000,len(g))) for g in groups],axis=1)
    ci=np.quantile(delta[ids].mean(axis=1),[.025,.975])
    result=dict(n_by_normal_small=n_group,improved=int((delta>0).sum()),tied=int((delta==0).sum()),
                worsened=int((delta<0).sum()),mean=float(delta.mean()),
                bootstrap_ci_95=ci.tolist(),paired_sign_flip_p=exact,
                group_differences=[float(delta[g].mean()) for g in groups])
    pilot.save(OUT/"previous_gate_reanalysis.json",result)
    print(result)


if __name__=="__main__":
    main()
