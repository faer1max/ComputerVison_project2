"""Retrospective D8 learning curves. Never select weights using target labels."""
from pathlib import Path
import statistics
import time

from run_dino_real import (CHECKPOINTS, SEEDS, GROUPS, REF_SEEDS, ROOT, FrozenCache, adapt, datasets,
                           extracted, json_write, load_json, new_encoder, patch_distances, reference_bank,
                           restore, score_maps)
from dino_real_metrics import evaluate
import numpy as np
import pandas as pd
import torch

RUN = ROOT / "outputs/part3/dino_real_4060"
OUT = ROOT / "outputs/part3/dino_real_checkpoint_audit"
METRICS = ["image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "small_defect_ap", "aupro"]
TERMS = ["image_loss", "mask_loss", "preserve_loss"]


def write_table(name, frame):
    path = OUT / name
    pending = path.with_suffix(".pending")
    frame.to_csv(pending, index=False, encoding="utf-8-sig")
    pending.replace(path)


def extract_losses():
    rows, updates = [], []
    for group in GROUPS:
        for seed in SEEDS:
            folder = RUN / group / f"D8-{seed}"
            selected = load_json(folder / "selected.json")["step"]
            history = torch.load(folder / "step-180.pt", map_location="cpu", weights_only=True)["steps"]
            assert [r["step"] for r in history] == list(range(1,181))
            for h in history:
                h["total_loss"] = h["image_loss"] + h["mask_loss"] + .1*h["preserve_loss"]
                updates.append(dict(source=group, seed=seed, **h))
            for step in CHECKPOINTS:
                validation = load_json(folder / f"step-{step:03}.json")["categories"]
                row = dict(source=group, target="B" if group=="A" else "A", seed=seed, step=step,
                           source_selected=(step==selected))
                for k in ["total_loss", *TERMS]:
                    row[k] = statistics.mean(h[k] for h in history[step-30:step]) if step else None
                    row["last_"+k] = history[step-1][k] if step else None
                for k in ["image_auroc", "pixel_auroc", "pixel_ap"]:
                    row["source_val_"+k] = statistics.mean(v[k] for v in validation.values())
                rows.append(row)
    write_table("training_updates.csv",pd.DataFrame(updates))
    frame=pd.DataFrame(rows)
    write_table("source_checkpoints.csv",frame)
    return frame


@torch.inference_mode()
def score_category(model, prefix, cache, sets, f):
    refs = {s: reference_bank(model, prefix, cache, sets["refs"][s]) for s in REF_SEEDS}
    patches = {s:[] for s in refs}
    for z, foreground in extracted(model, prefix, cache, sets["test"]):
        for s, bank in refs.items():
            patches[s].append((patch_distances(z, bank)*foreground).cpu().numpy())
    result = {}
    for s, parts in patches.items():
        values, _ = evaluate(sets["test"], score_maps(np.concatenate(parts)), f, full=True)
        result[str(s)] = {k:values[k] for k in METRICS}
    return result


def main():
    assert load_json(RUN/"COMPLETE.json")["training_fits"] == 48
    assert "4060" in torch.cuda.get_device_name(0)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    checkpoints = extract_losses()
    data = datasets()
    manifest = load_json(RUN/"manifest.json")["data"]
    for cat, sets in data.items():
        assert sets["test"].image.tolist() == [x["image"] for x in manifest[cat]["test"]]
        assert all(sets["refs"][s] == manifest[cat]["refs"][str(s)] for s in REF_SEEDS)
    cache = FrozenCache(RUN/"frozen_features")
    model = new_encoder()
    prefix = adapt(model,4,0)
    # Control a second forward/metric evaluation against an archived, nonzero selected checkpoint.
    restore(RUN/"B/D8-102/step-060.pt",model)
    fraction = load_json(RUN/"B/source_lock.json")["fraction"]
    probe = score_category(model,prefix,cache,data["capsules"],fraction)
    errors=[]
    for s in REF_SEEDS:
        original=load_json(RUN/f"target/B/D8-102/capsules/ref-{s}-x1.json")
        errors.extend(abs(probe[str(s)][k]-original[k]) for k in METRICS)
    assert max(errors)<1e-5, max(errors)
    json_write(OUT/"reproduction.json",dict(max_abs_metric_difference=max(errors), category="capsules",
                                             group="B",seed=102,step=60,reference_seeds=list(REF_SEEDS)))
    target_rows=[]
    for entry in checkpoints.itertuples():
        fresh = entry.step != 0 and not entry.source_selected
        if fresh:
            restore(RUN/entry.source/f"D8-{entry.seed}"/f"step-{entry.step:03}.pt",model)
        fraction=load_json(RUN/entry.source/"source_lock.json")["fraction"]
        for category in GROUPS[entry.target]:
            if fresh:
                out=OUT/"measured"/entry.source/f"{entry.seed}-{entry.step:03}"/(category+".json")
                if not out.exists():
                    values=score_category(model,prefix,cache,data[category],fraction)
                    json_write(out, values)
                values=load_json(out)
                origin="checkpoint_forward"
            else:
                arm=f"D8-{entry.seed}" if entry.source_selected else "D0"
                values={str(s):load_json(RUN/"target"/entry.source/arm/category/f"ref-{s}-x1.json") for s in REF_SEEDS}
                origin="archived_selected" if entry.source_selected else "frozen_initialization"
            for ref in REF_SEEDS:
                row=dict(source=entry.source, target=entry.target, seed=entry.seed, step=entry.step, category=category,
                         reference_seed=ref, origin=origin, top_fraction=fraction)
                target_rows.append(dict(row, **{k:values[str(ref)][k] for k in METRICS}))
        print(f"{entry.source}->{entry.target} seed {entry.seed} step {entry.step} finished", flush=True)
    detail=pd.DataFrame(target_rows)
    keys=["source","target","seed","step"]
    assert len(detail)==270 and not detail.duplicated(keys+["category","reference_seed"]).any()
    write_table("target_by_category_reference.csv",detail)
    combined=checkpoints.merge(detail.groupby(keys)[METRICS].mean().add_prefix("target_").reset_index(),
                               on=keys,validate="one_to_one")
    assert len(combined)==30
    write_table("checkpoint_by_fold_seed.csv",combined)
    numeric=["total_loss", *TERMS, "source_val_image_auroc","source_val_pixel_auroc","source_val_pixel_ap",
             *["target_"+k for k in METRICS]]
    write_table("checkpoint_by_fold.csv",combined.groupby(["source","target","step"])[numeric].mean().reset_index())
    write_table("checkpoint_macro.csv",combined.groupby("step")[numeric].mean().reset_index())
    json_write(OUT/"COMPLETE.json",dict(checkpoints=len(combined),target_measurements=len(detail),updates=1080))


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/"ERROR.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
