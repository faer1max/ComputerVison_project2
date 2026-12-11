"""Paired source-holdout examples; choose by median small-defect area, before scoring."""
from pilot_d8_localization import (RUN,PILOT,tiles,stitched,view784,GROUPS,FrozenCache,datasets,new_encoder,adapt,
                                   restore,reference_bank,predictions,score_maps,patch_distances,augment_image,
                                   dists2map,load_json,F,torch,np,common)
from dino_real_metrics import mask_for,ranking_metrics
from course_inputs import shared_rgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


@torch.inference_mode()
def main():
    data=datasets()
    cache=FrozenCache(RUN/"frozen_features")
    model=new_encoder()
    prefix=adapt(model,4,0)
    panels,axes=plt.subplots(2,4,figsize=(10,5.5),constrained_layout=True)
    records=[]
    for idx,cat in enumerate(("candle","fryum")):
        group=next(g for g,cats in GROUPS.items() if cat in cats)
        path=RUN/group/"D8-101"
        restore(path/f"step-{load_json(path/'selected.json')['step']:03}.pt",model)
        split=data[cat]
        candidates=split["holdout"].query("label == 'anomaly'").copy()
        candidates["area"]=[int(mask_for(m).sum()) for m in candidates["mask"]]
        candidates=candidates[candidates.area.between(1,448*448*.01)].copy()
        candidates["deviation"]=(candidates.area-candidates.area.median()).abs()
        chosen=candidates.sort_values(["deviation","image"]).iloc[:1]
        record=chosen.iloc[0]
        mask=mask_for(record["mask"])
        image=shared_rgb(common.DATA_ROOT/record.image)
        refs=split["refs"][42]
        base=score_maps(predictions(model,prefix,cache,chosen,reference_bank(model,prefix,cache,refs)))[0]
        bank=F.normalize(torch.cat([stitched(model,v) for ref in refs for v in augment_image(view784(ref))]),dim=-1)
        fg=cache.get([record.image],["foreground"])["foreground"].reshape(1,1,32,32)
        distances=patch_distances(stitched(model,view784(record.image))[None],bank).flatten()
        distances*=F.interpolate(fg.float(),(56,56),mode="nearest-exact").flatten()
        local=dists2map(distances.reshape(56,56).cpu().numpy(),(448,448,3))
        y,x=np.nonzero(mask)
        x0,x1=max(0,int(x.min())-28),min(448,int(x.max())+29)
        y0,y1=max(0,int(y.min())-28),min(448,int(y.max())+29)
        roi=np.s_[y0:y1,x0:x1]
        axes[idx,0].imshow(image)
        axes[idx,0].add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color="deepskyblue",lw=1.6))
        axes[idx,0].set_title(cat)
        axes[idx,1].imshow(image[roi])
        axes[idx,1].contour(mask[roi],levels=[.5],colors=["lime"],linewidths=1)
        axes[idx,1].set_title("Detail + annotation")
        limit=max(float(base.max()),float(local.max()))
        row=dict(category=cat,image=record.image,mask=record["mask"],area=int(record.area))
        for ax,name,heat in zip(axes[idx,2:],("Whole","Tiled"),(base,local)):
            ap=ranking_metrics(heat[mask],np.sort(heat[~mask]))[1]
            ax.imshow(heat[roi],cmap="magma",vmin=0,vmax=limit)
            ax.contour(mask[roi],levels=[.5],colors=["lime"],linewidths=.8)
            ax.set_title(f"{name} | AP {ap:.1%}")
            row[name+"_AP"]=ap
        records.append(row)
        for ax in axes[idx]: ax.axis("off")
    panels.savefig(PILOT/"paired_examples.png",dpi=170)
    pd.DataFrame(records).to_csv(PILOT/"paired_examples.csv",index=False)


if __name__=="__main__":
    main()
