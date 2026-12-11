"""Fixed four-tile D8 localization pilot on source holdout only."""
from pathlib import Path
from PIL import Image
import time
from audit_d8_checkpoints import RUN, OUT
from dino_real_data import common, model_tensor, augment_image, dists2map
from dino_real_metrics import evaluate
from run_dino_real import (GROUPS, FrozenCache, datasets, new_encoder, adapt, restore, reference_bank,
                           predictions, score_maps, patch_distances, load_json, json_write)
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PILOT = OUT / "source_tile_pilot"


def view784(path):
    with Image.open(common.DATA_ROOT / path) as im:
        return np.asarray(im.convert("RGB").resize((784,784), Image.Resampling.BILINEAR))


def tiles(image):
    padded = np.pad(image, ((28,28),(28,28),(0,0)), mode="reflect")
    return [padded[y:y+448,x:x+448] for y in (0,392) for x in (0,392)]


@torch.inference_mode()
def stitched(model, image):
    batch = torch.stack([model_tensor(tile,"dino") for tile in tiles(image)]).cuda()
    token = model.get_intermediate_layers(batch)[0].reshape(2,2,32,32,384)
    return token[:,:,2:30,2:30,:].permute(0,2,1,3,4).reshape(56*56,384)


@torch.inference_mode()
def main():
    PILOT.mkdir(parents=True,exist_ok=True)
    # Identity geometry check with a synthetic token-coordinate image.
    coords=np.arange(784*784).reshape(784,784,1)
    pieces=[t[28:420,28:420] for t in tiles(coords)]
    np.testing.assert_array_equal(np.concatenate([np.concatenate(pieces[:2],axis=1),
                                                 np.concatenate(pieces[2:],axis=1)],axis=0),coords)
    data=datasets()
    cache=FrozenCache(RUN/"frozen_features")
    model=new_encoder()
    prefix=adapt(model,4,0)
    report=[]
    for group,categories in GROUPS.items():
        folder=RUN/group/"D8-101"
        step=load_json(folder/"selected.json")["step"]
        restore(folder/f"step-{step:03}.pt",model)
        f=load_json(RUN/group/"source_lock.json")["fraction"]
        for cat in categories:
            dest=PILOT/(cat+".json")
            if not dest.exists():
                sets=data[cat]
                rows=sets["holdout"]
                refs=sets["refs"][42]
                bank=reference_bank(model,prefix,cache,refs)
                base,_=evaluate(rows,score_maps(predictions(model,prefix,cache,rows,bank)),f,full=True)
                start=time.perf_counter()
                bank=F.normalize(torch.cat([stitched(model,view) for path in refs
                                            for view in augment_image(view784(path))]),dim=-1)
                assert bank.shape==(50176,384)
                maps=[]
                for path in rows.image:
                    features=stitched(model,view784(path))
                    mask=cache.get([path],["foreground"])["foreground"].reshape(1,1,32,32)
                    mask=F.interpolate(mask.float(),(56,56),mode="nearest-exact").flatten()
                    distances=patch_distances(features[None],bank).flatten()*mask
                    maps.append(dists2map(distances.reshape(56,56).cpu().numpy(),(448,448,3)))
                seconds=time.perf_counter()-start
                local,_=evaluate(rows,np.stack(maps),f,full=True)
                json_write(dest,dict(source=group,category=cat,train_seed=101,reference_seed=42,
                                     step=step,n=len(rows),fraction=f,base=base,local=local,tile_seconds=seconds))
            value=load_json(dest)
            for setting in ("base","local"):
                report.append(dict(category=cat,source=group,step=step,mode=setting,**value[setting]))
    table=pd.DataFrame(report)
    table.to_csv(PILOT/"per_category.csv",index=False)
    metrics=["image_auroc","pixel_auroc","pixel_ap","small_defect_ap","aupro"]
    print(table.groupby("mode")[metrics].mean().to_string(),flush=True)
    json_write(PILOT/"COMPLETE.json",dict(categories=6,unique_images=sum(len(v["holdout"]) for v in data.values())))


if __name__=="__main__":
    import traceback
    try:
        main()
    except Exception:
        PILOT.mkdir(parents=True,exist_ok=True)
        (PILOT/"ERROR.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
