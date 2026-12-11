"""Paired D8 source-holdout study, with a native-resolution whole-image arm."""
import time

from pilot_d8_localization import (PILOT, RUN, GROUPS, common, view784, stitched, datasets,
                                  FrozenCache, new_encoder, adapt, restore, reference_bank,
                                  patch_distances, augment_image, dists2map, load_json, json_write)
from course_inputs import DINO_MEAN, DINO_STD, model_tensor
from run_dino_real import extracted
from dino_real_metrics import evaluate, mask_for, ranking_metrics
from PIL import Image
from scipy.ndimage import gaussian_filter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import normalize

OUT = RUN.parent / "dino_real_resolution_control"
METRICS = ("image_auroc", "pixel_auroc", "pixel_ap", "small_defect_ap", "aupro")
MODES = ("whole448", "whole784", "tiles784", "native")


def native_rgb(path):
    with Image.open(common.DATA_ROOT/path) as im:
        return np.array(im.convert("RGB"))


def tensor(rgb):
    x = torch.from_numpy(np.array(rgb, copy=True)).permute(2,0,1).float()/255
    return normalize(x,DINO_MEAN,DINO_STD)


def features(model, rgb, mode):
    if mode == "tiles784":
        return stitched(model,rgb).reshape(56,56,384)
    h,w = rgb.shape[:2]
    padded = np.pad(rgb, ((0,-h%14),(0,-w%14),(0,0)), mode="reflect") if h%14 or w%14 else rgb
    # Padding must preserve every original decoded RGB pixel.
    assert np.array_equal(padded[:h,:w],rgb)
    z = model.get_intermediate_layers(tensor(padded)[None].cuda())[0]
    return z.reshape(padded.shape[0]//14,padded.shape[1]//14,384)


def native_map(d, fg, h, w):
    # Patch centers and 448 evaluation-pixel centers expressed in the unpadded image.
    gh,gw=d.shape
    iy=((torch.arange(gh,device=d.device)+.5)*14*32/h).long().clamp(max=31)
    ix=((torch.arange(gw,device=d.device)+.5)*14*32/w).long().clamp(max=31)
    d=d*fg[0,0][iy[:,None],ix[None,:]]
    a=(torch.arange(448,device=d.device)+.5)*2/448
    y,x=torch.meshgrid(a*(h/(14*gh))-1,a*(w/(14*gw))-1,indexing="ij")
    raster=F.grid_sample(d[None,None],torch.stack((x,y),-1)[None],align_corners=False,
                         padding_mode="border")[0,0].cpu().numpy()
    return gaussian_filter(raster,sigma=4)


@torch.inference_mode()
def measure(model,prefix,cache,rows,refs,mode,f):
    read=native_rgb if mode=="native" else view784
    if mode=="whole448":
        bank=reference_bank(model,prefix,cache,refs)
    else:
        vectors=[features(model,view,mode).reshape(-1,384) for ref in refs for view in augment_image(read(ref))]
        bank=F.normalize(torch.cat(vectors),dim=-1)
        del vectors
    maps=[]
    if mode=="whole448":
        for z,fg in extracted(model,prefix,cache,rows):
            for d in (patch_distances(z,bank)*fg).cpu().numpy():
                maps.append(dists2map(d.reshape(32,32),(448,448,3)))
    else:
        for path in rows.image:
            rgb=read(path)
            z=features(model,rgb,mode)
            gh,gw=z.shape[:2]
            fg=cache.get([path],["foreground"])["foreground"].reshape(1,1,32,32)
            d=patch_distances(z.reshape(1,-1,384),bank).reshape(gh,gw)
            if mode=="native":
                maps.append(native_map(d,fg,*rgb.shape[:2]))
            else:
                mask=F.interpolate(fg.float(),(gh,gw),mode="nearest-exact")[0,0]
                maps.append(dists2map((d*mask).cpu().numpy(),(448,448,3)))
    metrics,values=evaluate(rows,np.stack(maps),f,full=True)
    images=[]
    for row,heat,score in zip(rows.itertuples(),maps,values):
        ap=None
        if row.label=="anomaly":
            mask=mask_for(row.mask)
            if 0<mask.mean()<=.01:
                ap=ranking_metrics(heat[mask],np.sort(heat[~mask]))[1]
        images.append(dict(image=row.image,label=row.label,score=float(score),small_ap=ap))
    return metrics, images, int(len(bank))


def summarize(records):
    detail=pd.DataFrame([dict(category=r["category"],source=r["source"],step=r["step"],mode=r["mode"],
                              bank_patches=r["bank_patches"],**r["metrics"]) for r in records])
    detail.to_csv(OUT/"per_category.csv",index=False)
    macro=detail.groupby("mode")[list(METRICS)].mean().reindex(MODES)
    macro.to_csv(OUT/"macro.csv")
    images=pd.DataFrame([dict(category=r["category"],mode=r["mode"],**im) for r in records for im in r["images"]])
    wide=images.dropna(subset=["small_ap"]).pivot(index=["category","image"],columns="mode",values="small_ap")
    assert len(wide)==99 and wide.notna().all().all() and images.image.nunique()==192
    images.to_csv(OUT/"paired_images.csv",index=False)
    contrasts=[]
    for treatment,control in (("whole784","whole448"),("tiles784","whole784"),("native","whole784")):
        delta=wide[treatment]-wide[control]
        rng=np.random.default_rng(2026)
        boots=[rng.choice(v.to_numpy(),(5000,len(v)),replace=True).mean(1) for _,v in delta.groupby(level=0)]
        low,high=np.quantile(np.mean(boots,axis=0),[.025,.975])
        contrasts.append(dict(treatment=treatment,control=control,small_ap_delta=delta.groupby(level=0).mean().mean(),
                              ci_low=float(low),ci_high=float(high)))
    pd.DataFrame(contrasts).to_csv(OUT/"small_ap_contrasts.csv",index=False)
    print(macro.to_string(),flush=True)
    json_write(OUT/"COMPLETE.json",dict(categories=6,unique_queries=192,small_defects=99,
                                         configurations=len(records),paired_bootstrap=5000))


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert "4060" in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    data=datasets()
    model=new_encoder()
    prefix=adapt(model,4,0)
    cache=FrozenCache(RUN/"frozen_features")
    records=[]
    test=np.random.default_rng(42).integers(0,256,(448,448,3),dtype=np.uint8)
    torch.testing.assert_close(tensor(test),model_tensor(test,"dino"),rtol=0,atol=0)
    probe=torch.rand((32,32),device="cuda")
    np.testing.assert_allclose(native_map(probe,torch.ones(1,1,32,32,device="cuda"),448,448),
                               dists2map(probe.cpu().numpy(),(448,448,3)),atol=2e-6)
    for source,categories in GROUPS.items():
        folder=RUN/source/"D8-101"
        step=load_json(folder/"selected.json")["step"]
        restore(folder/f"step-{step:03}.pt",model)
        f=load_json(RUN/source/"source_lock.json")["fraction"]
        for cat in categories:
            rows=data[cat]["holdout"]
            refs=data[cat]["refs"][42]
            archived=load_json(PILOT/(cat+".json"))
            assert (archived["n"],archived["fraction"],archived["step"])==(len(rows),f,step)
            for mode in MODES:
                path=OUT/cat/(mode+".json")
                if not path.exists():
                    start=time.perf_counter()
                    m,images,n=measure(model,prefix,cache,rows,refs,mode,f)
                    if mode in ("whole448","tiles784"):
                        old=archived["base" if mode=="whole448" else "local"]
                        assert max(abs(m[k]-old[k]) for k in METRICS)<1e-5
                    with Image.open(common.DATA_ROOT/rows.image.iloc[0]) as im:
                        w,h=im.size
                    json_write(path,dict(category=cat,source=source,step=step,mode=mode,fraction=f,
                                         reference_images=refs,original_size=[w,h],bank_patches=n,metrics=m,
                                         images=images,seconds=time.perf_counter()-start))
                records.append(load_json(path))
                print(cat,mode,records[-1]["metrics"]["small_defect_ap"],flush=True)
    summarize(records)


if __name__=="__main__":
    main()
