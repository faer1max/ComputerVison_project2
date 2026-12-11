"""Evaluate the predeclared final checkpoint with the main experiment's frozen settings."""
import argparse
import hashlib
from pathlib import Path
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.clip_visual import evaluation, vision
from experiments.clip_visual.prepare import PrefixCache
from experiments.clip_visual.run import GROUPS, MANIFEST, cached_logits, log, read, restore, save, subset

METRICS = ["image_auroc", "pixel_auroc", "pixel_ap", "small_defect_ap", "native_auroc", "aupro"]


def write_csv(frame, path, index=False):
    pending = path.with_suffix(".pending.csv")
    frame.to_csv(pending, index=index)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-batch", type=int, default=2)
    args = parser.parse_args()
    out = args.out.resolve()
    config = read(out/"run_manifest.json")
    completion = read(out/"COMPLETE.json")
    if config["smoke"] or config["steps"][-1] != 180 or args.eval_batch < 1:
        raise ValueError("Expected a completed formal experiment with step 180 and a positive batch size")
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Fixed-step evaluation must use the original image manifest")
    data = subset(read(args.manifest)["data"], False)
    cache = PrefixCache(Path(config["cache"]))
    if read(cache.root/"metadata.json")["text_sha256"] != config["text_sha256"]:
        raise ValueError("Prefix cache provenance mismatch")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    template = text = None
    rows = []
    for fold in config["folds"]:
        jobs = [("C0",0)] + [(arm,s) for arm in config["arms"] for s in config["seeds"]]
        for arm,seed in jobs:
            fit = out/"training"/fold/arm/str(seed)
            selected = 0 if arm == "C0" else read(fit/"selection.json")["step"]
            reuse = arm == "C0" or selected == 180
            expected_step = 0 if arm == "C0" else 180
            model = None
            for cat in GROUPS["B" if fold=="A" else "A"]:
                root = "target" if reuse else "target_fixed180"
                path = out/root/fold/arm/str(seed)/(cat+".json")
                archive = path.with_suffix(".npz")
                if not (path.is_file() and archive.is_file()):
                    if reuse:
                        raise FileNotFoundError(f"Missing original selected-step score or prediction: {path}")
                    if model is None:
                        if template is None:
                            base, text = vision.load_frozen(device)
                            template = vision.make_tail_template(base)
                            del base
                            text = text.detach().float().to(device)
                            if vision.text_digest(text) != config["text_sha256"]:
                                raise ValueError("Frozen text anchors changed since the main evaluation")
                        model = vision.clone_tail(template,device)
                        vision.configure_arm(model,arm)
                        ckpt = torch.load(fit/"checkpoint_180.pt", map_location="cpu", weights_only=True)
                        if ckpt["step"]!=180 or ckpt["signature"] != [config,fold,arm,seed]:
                            raise ValueError(f"Last-checkpoint provenance mismatch in {fit}")
                        restore({k:p for k,p in model.named_parameters() if p.requires_grad},ckpt)
                        del ckpt
                    def predict(paths):
                        return cached_logits(model,cache,paths,device,text)
                    metrics = evaluation.score_category(data[cat]["test"],predict,config["fractions"][fold],
                          cal_rows=data[cat]["calibration"], output=archive, full=True, batch_size=args.eval_batch)
                    save(path,dict(fold=fold,arm=arm,seed=seed,category=cat,scored_step=180,**metrics))
                record = read(path)
                scored = record.pop("selected_step") if reuse else record.pop("scored_step")
                if (record["fold"],record["arm"],record["seed"],record["category"],scored) != (
                        fold,arm,seed,cat,expected_step):
                    raise ValueError(f"Results conflict with the fixed-step plan: {path}")
                rows.append(dict(**record,selected_step=selected,evaluated_step=scored,
                                 reused_selected=reuse,predictions=archive.relative_to(out).as_posix()))
            del model
            log(f"Fixed step: {fold}/{arm}/{seed}, evaluated={expected_step}, selected={selected}")
    df = pd.DataFrame(rows)
    if df.duplicated(["fold","arm","seed","category"]).any() or len(df) != completion["target_rows"]:
        raise RuntimeError("Incomplete fixed-step result matrix")
    write_csv(df,out/"fixed180_per_category.csv")
    macro = df.groupby(["arm","category"])[METRICS].mean().groupby("arm").mean()
    write_csv(macro,out/"fixed180_macro.csv",index=True)
    save(out/"FIXED180_COMPLETE.json",dict(rows=len(df),reused_rows=int(df.reused_selected.sum()),
                                          text_sha256=config["text_sha256"],manifest_sha256=config["manifest_sha256"]))
    log(macro.to_string())


if __name__=="__main__":
    main()
