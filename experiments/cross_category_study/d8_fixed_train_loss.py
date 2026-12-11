"""Evaluate every D8 snapshot on identical full-source training pairs."""
import itertools
from audit_d8_checkpoints import OUT, RUN, write_table
from run_dino_real import (GROUPS, SEEDS, CHECKPOINTS, FrozenCache, datasets, new_encoder, adapt, restore,
                           training_batches, reference_bank, losses, encode_tail, pc_kernel, load_json, json_write)
from dino_real_metrics import annotations
import torch
import numpy as np
import pandas as pd


@torch.inference_mode()
def main():
    folder=OUT/"fixed_loss"
    folder.mkdir(parents=True,exist_ok=True)
    data=datasets()
    cache=FrozenCache(RUN/"frozen_features")
    model=new_encoder()
    prefix=adapt(model,4,0)
    kernels=pc_kernel()
    output=[]
    for group in GROUPS:
        lock=load_json(RUN/group/"source_lock.json")
        batches=list(itertools.islice(training_batches(data,group,101,False),60))
        assert sum(len(a) for _,_,a in batches)==240
        for seed in SEEDS:
            for step in CHECKPOINTS:
                destination=folder/f"{group}-{seed}-{step:03}.json"
                initial=folder/f"{group}-101-000.json"
                if step==0 and seed!=101:
                    values=load_json(initial)
                elif destination.exists():
                    values=load_json(destination)
                else:
                    restore(RUN/group/f"D8-{seed}"/f"step-{step:03}.pt",model)
                    banks={c:reference_bank(model,prefix,cache,data[c]["refs"][42],amp=True) for c in GROUPS[group]}
                    all_terms=[]
                    for category,normal,anomaly in batches:
                        for offset in (0,2):
                            rows=pd.concat((normal.iloc[offset:offset+2], anomaly.iloc[offset:offset+2]))
                            values=cache.get(rows.image,[str(prefix),"teacher","foreground"])
                            with torch.autocast("cuda",torch.bfloat16):
                                z=encode_tail(model,values[str(prefix)],prefix)
                            mask=torch.from_numpy(np.stack(annotations(rows))).cuda()
                            terms=losses(z,banks[category],values["foreground"],values["teacher"],mask,kernels,
                                         2,lock["fraction"],lock["pixel_logit_midpoints"][category],(1,.1,1.))
                            all_terms.append(torch.stack(terms).cpu().numpy())
                    image,mask,preserve=np.mean(all_terms,axis=0,dtype=np.float64)
                    values=dict(fixed_image_loss=float(image),fixed_mask_loss=float(mask),
                                fixed_preserve_loss=float(preserve),fixed_total_loss=float(image+mask+.1*preserve))
                json_write(destination,values)
                output.append(dict(source=group,seed=seed,step=step,**values))
    write_table("fixed_training_loss.csv",pd.DataFrame(output))
    json_write(folder/"COMPLETE.json",dict(rows=len(output),pairs_per_fold=240))


if __name__=="__main__":
    import traceback
    try:
        main()
    except Exception:
        (OUT/"fixed_loss").mkdir(parents=True,exist_ok=True)
        (OUT/"fixed_loss/ERROR.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
