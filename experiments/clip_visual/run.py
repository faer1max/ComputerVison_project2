"""Train frozen-text CLIP visual tails on the shared real-defect folds."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.clip_prompt_study.fit import _training_batches
from experiments.clip_visual import evaluation, vision
from experiments.clip_visual.prepare import PrefixCache

GROUPS = {"A": ("capsules", "fryum", "pipe_fryum"), "B": ("candle", "cashew", "chewinggum")}
ARMS = ("C4-1", "C5-1", "C4-4", "C5-4", "C5-23")
MANIFEST = ROOT / "outputs/part3/dino_real_4060/manifest.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), msg, flush=True)


def logits(model, prefix, text, amp=False, depth=20):
    with torch.autocast(device_type=prefix.device.type, dtype=torch.bfloat16, enabled=amp):
        glob, patch = vision.tail_features(model, prefix, prefix_depth=depth)
    return glob.float() @ text.T / .07, (patch.float().unsqueeze(-2) * text).sum(-1) / .07


def cached_logits(model, cache, paths, device, text, amp=False):
    layers = vision.ARMS[getattr(model, "_visual_study_arm", "C0")]
    depth = min(layers, default=24) - 1
    prefix = cache.get_for(paths, device, model, depth)
    return logits(model, prefix, text, amp, depth)


def loss_terms(glob, patch, rows):
    y = torch.tensor([r["label"] == "anomaly" for r in rows], device=glob.device).long()
    image = F.cross_entropy(glob, y)
    mask = torch.from_numpy(np.stack([evaluation.mask_for_row(r) for r in rows])).to(glob.device).bool()
    gt = torch.stack((~mask, mask), 1).float()
    probs = patch.softmax(-1).transpose(1, 2).reshape(-1, 2, 32, 32)
    probs = F.interpolate(probs, (448, 448), mode="bilinear", align_corners=False)
    eps = 1e-5
    pt = (gt * probs).sum(1) * (1-2*eps) + 2*eps
    focal = (-((1-pt).square()) * pt.log()).mean()
    dice = (1 - (2*(gt*probs).sum((2,3)) + 1)/((gt+probs).sum((2,3)) + 1)).mean(0)
    return torch.stack((image, focal, dice[0], dice[1]))


def subset(data, smoke):
    result = {}
    for cat, splits in data.items():
        result[cat] = {}
        for key in ("train", "holdout", "test", "calibration"):
            rows = [dict(row, object=cat) for row in splits[key]]
            if smoke:
                n = 4 if key == "train" else (2 if key == "calibration" else 1)
                rows = [r for label in ("normal", "anomaly") for r in
                        [r for r in rows if r["label"] == label][:n]]
            result[cat][key] = rows
    return result


def restore(parameters, checkpoint):
    if checkpoint["weights"].keys() != parameters.keys():
        raise ValueError("Trainable parameter names differ from checkpoint")
    with torch.no_grad():
        for name, value in checkpoint["weights"].items():
            parameters[name].copy_(value)


def train_one(fold, arm, seed, model, text, cache, data, config, args, fraction, checkpoints):
    dest = args.out / "training" / fold / arm / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    parameters = {k:p for k,p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.Adam(parameters.values(), lr=3e-5, betas=(.5,.999))
    categories = GROUPS[fold]
    rows = [r for cat in categories for r in data[cat]["train"]]
    batches = _training_batches(rows, seed, checkpoints[-1])
    signature = [config, fold, arm, seed]
    amp = config["train_bf16"]
    def predict(paths):
        return cached_logits(model,cache,paths,args.device,text)

    checks = {}
    for category in categories:
        row = data[category]["train"][0]
        archive = ROOT/"outputs/course448/part2/full/clip"/category/"test"
        archived = pd.read_csv(archive/"predictions.csv").set_index("image").loc[row["image"]]
        maps,native,_ = evaluation._forward([row], predict, 1)
        map_name = Path(str(archived.map_path).replace("\\", "/")).name
        original = np.load(archive/"maps"/map_name)
        checks[category] = dict(map_max_abs=float(np.max(np.abs(maps[0]-original))),
                                native_abs=float(abs(native[0]-archived.native_score)))
    save(dest/"baseline_check.json", checks)
    if any(max(record.values()) > .003 for record in checks.values()):
        raise RuntimeError(f"Zero-step visual predictions differ from Part 2: {checks}")

    records = []
    history = []
    start = 0
    def checkpoint(step):
        path = dest / f"checkpoint_{step:03}.pt"
        baseline_path = args.out / "baseline_validation" / (fold + ".json")
        if step == 0 and baseline_path.exists():
            per_class = read(baseline_path)
        else:
            per_class = {cat:evaluation.score_category(data[cat]["holdout"], predict, fraction,
                         batch_size=args.eval_batch) for cat in categories}
            if step == 0:
                save(baseline_path,per_class)
        score = float(np.mean([[v["image_auroc"],v["pixel_auroc"]] for v in per_class.values()]))
        val = dict(step=step, score=score, categories=per_class)
        if vision.text_digest(text) != config["text_sha256"] or not math.isfinite(score):
            raise RuntimeError("Frozen-text or validation invariant failed")
        bundle = dict(signature=signature, step=step, history=history, validation=val,
                      weights={k:p.detach().cpu() for k,p in parameters.items()},
                      optimizer=optimizer.state_dict())
        pending = path.with_suffix(".pending")
        torch.save(bundle,pending)
        os.replace(pending,path)
        save(path.with_suffix(".json"),val)
        records.append(val)
        log(f"{fold}/{arm}/{seed} step={step} source_score={score:.6f}")

    latest = None
    for step in checkpoints:
        path = dest / f"checkpoint_{step:03}.pt"
        if not path.exists():
            break
        if latest is not None:
            del latest
        latest = torch.load(path, weights_only=True, map_location="cpu")
        if latest["signature"] != signature or latest["step"] != step:
            raise RuntimeError(f"Checkpoint provenance mismatch: {path}")
        records.append(latest["validation"])
        if not path.with_suffix(".json").exists():
            save(path.with_suffix(".json"), records[-1])
        start = step
    if any((dest / f"checkpoint_{s:03}.pt").exists() for s in checkpoints[len(records):]):
        raise RuntimeError(f"Checkpoint sequence has a gap: {dest}")
    if latest is None:
        checkpoint(0)
    elif start < checkpoints[-1]:
        restore(parameters, latest)
        optimizer.load_state_dict(latest["optimizer"])
        history = latest["history"]
    del latest

    for step in range(start+1, checkpoints[-1]+1):
        cat, batch = batches[step-1]
        optimizer.zero_grad(set_to_none=True)
        accumulated = torch.zeros(4, device=args.device)
        for i in range(0,len(batch),args.microbatch):
            part = batch[i:i+args.microbatch]
            terms = loss_terms(*cached_logits(model,cache,[r["image"] for r in part],args.device,text,amp),part)
            weight = len(part)/len(batch)
            ((terms[0] + 4*terms[1:].sum())*weight).backward()
            accumulated += terms.detach()*weight
        grads = [p.grad for p in parameters.values() if p.grad is not None]
        grad = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item()
        if not math.isfinite(grad) or not torch.isfinite(accumulated).all() or (step==1 and grad==0):
            raise RuntimeError(f"Invalid gradient/loss: {fold}/{arm}/{seed}/{step} grad={grad}")
        if step==1:
            probe = next(p for p in parameters.values() if p.grad is not None and p.grad.abs().max()>0)
            idx = probe.grad.abs().argmax().item()
            before = probe.detach().reshape(-1)[idx].item()
        optimizer.step()
        if step==1 and probe.detach().reshape(-1)[idx].item()==before:
            raise RuntimeError("First optimizer step failed to change the visual parameter")
        history.append(dict(step=step,category=cat,gradient_norm=grad,
                            **dict(zip(("image_ce","focal","dice_normal","dice_defect"),accumulated.tolist()))))
        if step in checkpoints:
            checkpoint(step)
        elif step%10==0:
            log(f"{fold}/{arm}/{seed} step={step} image_ce={history[-1]['image_ce']:.4f}")
    best = max(records,key=lambda r:(r["score"],-r["step"]))
    save(dest/"selection.json",dict(step=best["step"], score=best["score"], trajectory=records))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--manifest",type=Path,default=MANIFEST)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    ap.add_argument("--seeds",nargs="+",type=int)
    ap.add_argument("--microbatch",type=int,default=1)
    ap.add_argument("--eval-batch",type=int,default=2)
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--fp32",action="store_true")
    args=ap.parse_args()
    if args.microbatch<1 or args.eval_batch<1:
        ap.error("Batch sizes must be positive")
    args.out=args.out.resolve()
    cache_path=(args.cache or args.out/"prefix").resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    folds=["A"] if args.smoke else ["A","B"]
    seeds=args.seeds or ([101] if args.smoke else [101,102,103])
    checkpoints=(0,1) if args.smoke else (0,30,60,120,180)
    data=subset(read(args.manifest)["data"],args.smoke)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device=torch.device(args.device)
    model,text=vision.load_frozen(device)
    template=vision.make_tail_template(model)
    del model
    text=text.detach().to(device).float()
    cache=PrefixCache(cache_path)
    fractions=evaluation.source_fractions()
    ref_manifest_hash=read(ROOT/"outputs/part3/clip_prompt_study/COMPLETE.json")["manifest_sha256"]
    manifest_hash=hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if ref_manifest_hash!=manifest_hash:
        raise ValueError("Source split disagrees with the archived P0 fraction selection")
    if read(cache_path/"metadata.json")["text_sha256"]!=vision.text_digest(text):
        raise ValueError("Prefix cache and current P0 text differ")
    config=dict(version=1, smoke=args.smoke, folds=folds, arms=args.arms, seeds=seeds,
                microbatch=args.microbatch, steps=list(checkpoints), cache=str(cache_path),
                text_sha256=vision.text_digest(text), fractions=fractions,
                train_bf16=device.type=="cuda" and torch.cuda.is_bf16_supported() and not args.fp32,
                manifest_sha256=manifest_hash)
    run_manifest=args.out/"run_manifest.json"
    if run_manifest.exists() and read(run_manifest)!=config:
        raise ValueError("Output directory belongs to a different configuration")
    save(run_manifest,config)
    for fold in folds:
        for arm in args.arms:
            for seed in seeds:
                dest=args.out/"training"/fold/arm/str(seed)
                if (dest/"selection.json").exists() and all((dest/f"checkpoint_{step:03}.pt").exists() for step in checkpoints):
                    continue
                torch.manual_seed(seed)
                model=vision.clone_tail(template,device)
                vision.configure_arm(model,arm)
                train_one(fold,arm,seed,model,text,cache,data,config,args,fractions[fold],checkpoints)
                del model

    rows=[]
    for fold in folds:
        jobs=[("C0",0)]+[(a,s) for a in args.arms for s in seeds]
        for arm,seed in jobs:
            model=vision.clone_tail(template,device)
            vision.configure_arm(model,arm)
            step=0
            if arm!="C0":
                fit=args.out/"training"/fold/arm/str(seed)
                step=read(fit/"selection.json")["step"]
                state=torch.load(fit/f"checkpoint_{step:03}.pt",map_location="cpu",weights_only=True)
                restore({k:p for k,p in model.named_parameters() if p.requires_grad},state)
                del state
            def predict(paths):
                return cached_logits(model,cache,paths,device,text)
            for cat in GROUPS["B" if fold=="A" else "A"]:
                path=args.out/"target"/fold/arm/str(seed)/(cat+".json")
                if not path.exists() or not path.with_suffix(".npz").exists():
                    v=evaluation.score_category(data[cat]["test"],predict,fractions[fold],
                        cal_rows=data[cat]["calibration"],output=path.with_suffix(".npz"),
                        full=True,batch_size=args.eval_batch)
                    save(path, dict(fold=fold,arm=arm,seed=seed,category=cat,selected_step=step,**v))
                rows.append(read(path))
            del model
    df=pd.DataFrame(rows)
    metrics=["image_auroc","pixel_auroc","pixel_ap","small_defect_ap","native_auroc","aupro"]
    df.to_csv(args.out/"per_category.csv",index=False)
    macro=df.groupby(["arm","category"])[metrics].mean().groupby("arm").mean()
    macro.to_csv(args.out/"macro.csv")
    comparisons=(("C4-4","C4-1"),("C5-4","C5-1"),("C5-1","C4-1"),
                 ("C5-4","C4-4"),("C5-23","C5-1"))
    deltas=[]
    for arm,baseline in comparisons:
        if arm in args.arms and baseline in args.arms:
            left=df[df.arm==arm].set_index(["fold","seed","category"])
            right=df[df.arm==baseline].set_index(["fold","seed","category"])
            delta=(left[metrics]-right[metrics]).reset_index()
            deltas.append(delta.assign(comparison=f"{arm} minus {baseline}"))
    if deltas:
        pd.concat(deltas,ignore_index=True).to_csv(args.out/"paired_differences.csv",index=False)
    trajectory=[]
    checkpoint_count=0
    for fold in folds:
        for arm in args.arms:
            for seed in seeds:
                fit=args.out/"training"/fold/arm/str(seed)
                choice=read(fit/"selection.json")
                for step in checkpoints:
                    if not (fit/f"checkpoint_{step:03}.pt").is_file():
                        raise FileNotFoundError(f"Missing checkpoint in {fit}, step {step}")
                    checkpoint_count+=1
                    record=read(fit/f"checkpoint_{step:03}.json")
                    for cat, values in record["categories"].items():
                        trajectory.append(dict(fold=fold, arm=arm, seed=seed, category=cat,
                                               step=step, selected=choice["step"]==step, **values))
    pd.DataFrame(trajectory).to_csv(args.out/"validation_trajectory.csv",index=False)
    n_fits=len(folds)*len(seeds)*len(args.arms)
    if len(df)!=3*(len(folds)+n_fits) or len(macro)!=len(args.arms)+1:
        raise RuntimeError("Incomplete target evaluation matrix")
    save(args.out/"COMPLETE.json",dict(smoke=args.smoke, fits=n_fits, checkpoints=checkpoint_count,
                                      target_rows=len(df),text_sha256=vision.text_digest(text)))
    log(macro.to_string())


if __name__=="__main__":
    main()
