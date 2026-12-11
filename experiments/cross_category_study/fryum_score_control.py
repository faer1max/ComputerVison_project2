"""Source-only selection of the image readout and operating point for held-out fryum."""
import math
from compare_d8_resolution import (RUN, GROUPS, features, native_rgb, native_map, datasets, augment_image,
                                   FrozenCache, new_encoder, adapt, restore, patch_distances, F, np, pd,
                                   torch, json_write, load_json)
from dino_real_metrics import mask_for, ranking_metrics
from sklearn.metrics import roc_auc_score, average_precision_score

OUT=RUN.parent/"d8_native_fryum_readout"
FS=(.0001,.0003,.001,.003,.01)
PS=(1,2,4)
QS=(.90,.925,.95,.975)
F0=.003
SOURCE=GROUPS["B"]
REFS=(42,43,44)


@torch.inference_mode()
def collect(model, cache, sets, category, split, seeds):
    paths={s:OUT/"scores"/f"{category}-{split}-{s}.csv" for s in seeds}
    missing=[s for s in seeds if not paths[s].exists()]
    if not missing:
        return
    rows=pd.concat([sets["calibration"].assign(part="cal"),sets[split].assign(part=split)])
    assert set(sets["calibration"].image).isdisjoint(sets[split].image)
    banks={}
    for s in missing:
        banks[s]=F.normalize(torch.cat([features(model,v,"native").reshape(-1,384) for path in sets["refs"][s]
                                        for v in augment_image(native_rgb(path))]),dim=-1)
    out={s:[] for s in missing}
    for row in rows.itertuples():
        rgb=native_rgb(row.image)
        z=features(model,rgb,"native")
        fg=cache.get([row.image],["foreground"])["foreground"].reshape(1,1,32,32)
        gt=mask_for(row.mask) if row.label=="anomaly" else None
        small=gt is not None and 0<gt.mean()<=.01
        for s,bank in banks.items():
            d=patch_distances(z.reshape(1,-1,384),bank).reshape(z.shape[:2])
            for p in PS:
                h=native_map(d if p==1 else d.clamp_min(0).pow(p),fg,*rgb.shape[:2])
                pix_ap=ranking_metrics(h[gt],np.sort(h[~gt]))[1] if small else None
                values=h.ravel()
                largest=math.ceil(max(FS)*len(values))
                ordered=np.sort(np.partition(values,-largest)[-largest:])[::-1]
                sums=np.cumsum(ordered,dtype=np.float64)
                for f in FS:
                    n=math.ceil(f*len(values))
                    score=(sums[n-1]/n)**(1/p)
                    out[s].append(dict(category=category,reference_seed=s,part=row.part,image=row.image,
                                       label=row.label,small=small,f=f,p=p,score=score,small_pixel_ap=pix_ap))
    for s in missing:
        paths[s].parent.mkdir(parents=True,exist_ok=True)
        pending=paths[s].with_suffix(".pending")
        pd.DataFrame(out[s]).to_csv(pending,index=False)
        pending.replace(paths[s])
    print("Saved",category,split,missing,flush=True)


def measures(rows, t):
    pos=rows.label.eq("anomaly")
    small=rows.small
    y=rows.score>t
    subset=~pos|small
    return dict(auc=roc_auc_score(pos,rows.score),ap=average_precision_score(pos,rows.score),
                small_auc=roc_auc_score(pos[subset],rows.score[subset]),
                small_pixel_ap=rows.loc[small,"small_pixel_ap"].mean(),
                tp=int(y[pos].sum()),small_tp=int(y[small].sum()),fp=int(y[~pos].sum()),
                small_tpr=y[small].mean(),tpr=y[pos].mean(),fpr=y[~pos].mean())


def lock():
    rows=[]
    for c in SOURCE:
        a=pd.read_csv(OUT/"scores"/f"{c}-holdout-42.csv")
        for (f,p),g in a.groupby(["f","p"]):
            for q in QS:
                t=np.quantile(g[g.part=="cal"].score,q,method="higher")
                rows.append(dict(category=c,f=f,p=p,q=q,**measures(g[g.part=="holdout"],t)))
    surface=pd.DataFrame(rows)
    surface.to_csv(OUT/"source_val_surface.csv",index=False)
    macro=surface.groupby(["f","p","q"],as_index=False).mean(numeric_only=True)
    grid=macro[macro.q==.95].copy()
    grid["distance_to_base"]=abs(np.log(grid.f/F0))
    def choose(df):
        return df.sort_values(["small_auc","auc","distance_to_base","p"],ascending=[False,False,True,True]).iloc[0]
    fonly=choose(grid[grid.p==1])
    smaller=choose(grid[(grid.p==1)&(grid.f<F0)])
    ponly=choose(grid[(grid.f==F0)&(grid.p>1)])
    both=choose(grid)
    def choose_q(f,p):
        settings=macro[(macro.f==f)&(macro.p==p)].copy()
        settings["balanced_small"]=(1-settings.fpr+settings.small_tpr)/2
        feasible=settings[settings.fpr<=.10+1e-12]
        if feasible.empty:
            return float(settings.sort_values(["fpr","balanced_small","q"],ascending=[True,False,False]).iloc[0].q)
        return float(feasible.sort_values(["balanced_small","fpr","q"],ascending=[False,True,False]).iloc[0].q)
    policies={
      "native_base":(F0,1,.95),"threshold_selected":(F0,1,choose_q(F0,1)),
      "threshold_Q90":(F0,1,.90),"fraction_only":(fonly.f,1,.95),
      "smaller_fraction":(smaller.f,1,.95),
      "nonlinear_only":(F0,ponly.p,.95),"joint_score":(both.f,both.p,.95),
      "joint_operating":(both.f,both.p,choose_q(both.f,both.p))}
    frozen={k:dict(f=float(f),p=int(p),q=float(q)) for k,(f,p,q) in policies.items()}
    json_write(OUT/"source_lock.json",dict(policies=frozen,source=list(SOURCE),target="fryum",
                                           f_grid=list(FS),p_grid=list(PS),q_grid=list(QS),
                                           primary="macro small-defect image AUROC",allowed_source_fpr=.10))
    return frozen


def test(sets,policies):
    summary=[]
    paired=[]
    for s in REFS:
        a=pd.read_csv(OUT/"scores"/f"fryum-test-{s}.csv")
        base=a[(a.p==1)&(a.f==F0)&(a.part=="test")].set_index("image")
        assert len(base)==150 and base.small.sum()==75 and (base.label=="normal").sum()==50
        stored=RUN/"target/B/D8-101/fryum"/f"ref-{s}-x1"
        m448=load_json(stored.with_suffix(".json"))
        with np.load(stored.with_suffix(".npz")) as archive:
            whole=base.copy()
            n=int(archive["test_count"])
            scores=pd.Series(archive["test_scores"], index=archive["images"][:n])
            whole["score"]=scores.loc[whole.index]
        v=measures(whole,m448["image_threshold"])
        v["small_pixel_ap"]=m448["small_defect_ap"]
        assert abs(v["auc"]-m448["image_auroc"])<1e-8
        summary.append(dict(ref=s,policy="whole448",f=F0,p=1,q=.95,t=m448["image_threshold"],**v))
        original_t=np.quantile(a[(a.part=="cal")&(a.p==1)&(a.f==F0)].score,.95,method="higher")
        original=base.score>original_t
        for name,v in policies.items():
            f,p,q=v["f"],v["p"],v["q"]
            g=a[(a.p==p)&(a.f==f)]
            t=float(np.quantile(g[g.part=="cal"].score,q,method="higher"))
            rows=g[g.part=="test"].set_index("image").loc[base.index]
            pred=rows.score>t
            stats=measures(rows,t)
            summary.append(dict(ref=s,policy=name,f=f,p=p,q=q,t=t,**stats))
            for path in rows.index:
                paired.append(dict(ref=s,policy=name,image=path,label=rows.at[path,"label"],small=rows.at[path,"small"],
                                   base_pass=bool(original.at[path]),new_pass=bool(pred.at[path]),
                                   score=rows.at[path,"score"],threshold=t))
    raw=pd.DataFrame(summary)
    raw.to_csv(OUT/"test_per_reference.csv",index=False)
    means=raw.groupby("policy",sort=False).mean(numeric_only=True).drop(columns=["ref","t"])
    means.to_csv(OUT/"test_summary.csv")
    pd.DataFrame(paired).to_csv(OUT/"test_decisions.csv",index=False)
    print(means.to_string(),flush=True)
    json_write(OUT/"COMPLETE.json",dict(training_seed=101,references=list(REFS),test_images=150,
                                         small_defects=75,normal_images=50,calibration_images=len(sets["calibration"])))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert "4060" in torch.cuda.get_device_name(0)
    data=datasets()
    cache=FrozenCache(RUN/"frozen_features")
    model=new_encoder()
    adapt(model,4,0)
    folder=RUN/"B/D8-101"
    restore(folder/f"step-{load_json(folder/'selected.json')['step']:03}.pt",model)
    for c in SOURCE:
        collect(model,cache,data[c],c,"holdout",(42,))
        a=pd.read_csv(OUT/"scores"/f"{c}-holdout-42.csv")
        direct=a[(a.part=="holdout")&(a.p==1)&(a.f==F0)].set_index("image")
        prev=pd.read_csv(RUN.parent/"dino_real_resolution_control/paired_images.csv")
        prev=prev[(prev.category==c)&(prev["mode"]=="native")].set_index("image")
        np.testing.assert_allclose(direct.score,prev.loc[direct.index].score,rtol=3e-6,atol=1e-7)
    policies=lock()
    print("Locked on source",policies,flush=True)
    collect(model,cache,data["fryum"],"fryum","test",REFS)
    test(data["fryum"],policies)


if __name__=="__main__":
    main()
