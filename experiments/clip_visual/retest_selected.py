"""Select checkpoints from source validation and rerun the original held-out test."""
import hashlib
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.clip_visual import evaluation, vision
from experiments.clip_visual.fixed180 import METRICS, write_csv
from experiments.clip_visual.run import GROUPS, MANIFEST, PrefixCache, cached_logits, log, read, restore, save, subset


def select(root, config):
    choices = []
    for fold in config["folds"]:
        choices.append(dict(fold=fold, arm="C0", seed=0, step=0))
        for arm in config["arms"]:
            for seed in config["seeds"]:
                fit = root/"training"/fold/arm/str(seed)
                scores = {}
                for step in config["steps"]:
                    val = read(fit/f"checkpoint_{step:03}.json")
                    if val["step"] != step or set(val["categories"]) != set(GROUPS[fold]):
                        raise ValueError(f"Unexpected validation data at {fit}, step {step}")
                    scores[step] = mean(v[k] for v in val["categories"].values()
                                        for k in ("image_auroc", "pixel_auroc"))
                    if not math.isclose(scores[step], val["score"], abs_tol=1e-12):
                        raise ValueError(f"Invalid validation score at {fit}, step {step}")
                best = max(scores, key=lambda s: (scores[s], -s))
                choices.append(dict(fold=fold, arm=arm, seed=seed, step=best, score=scores[best]))
    return choices


def main():
    root = ROOT/"outputs/part3/clip_visual_frozen"
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = read(root/"run_manifest.json")
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Image manifest changed")
    choices = select(root, config)
    save(out/"selected.json", choices)
    data = subset(read(MANIFEST)["data"], False)
    cache = PrefixCache(Path(config["cache"]))
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    base, text = vision.load_frozen(device)
    template = vision.make_tail_template(base)
    del base
    text = text.detach().float().to(device)
    if not (vision.text_digest(text) == read(cache.root/"metadata.json")["text_sha256"] == config["text_sha256"]):
        raise ValueError("Frozen text or prefix cache changed")
    if config["fractions"] != evaluation.source_fractions():
        raise ValueError("Source-selected heatmap fractions changed")
    rows = []
    for choice in choices:
        fold, arm, seed, step = (choice[k] for k in ("fold", "arm", "seed", "step"))
        model = vision.clone_tail(template, device)
        vision.configure_arm(model, arm)
        if arm != "C0":
            ckpt = torch.load(root/"training"/fold/arm/str(seed)/f"checkpoint_{step:03}.pt",
                              map_location="cpu", weights_only=True, mmap=True)
            if ckpt["signature"] != [config, fold, arm, seed] or ckpt["step"] != step:
                raise ValueError(f"Checkpoint provenance mismatch: {choice}")
            restore({k:p for k,p in model.named_parameters() if p.requires_grad}, ckpt)
            del ckpt
        def predict(paths):
            return cached_logits(model, cache, paths, device, text)
        for cat in GROUPS["B" if fold=="A" else "A"]:
            prefix = Path("target")/fold/arm/str(seed)/cat
            archive = (out/prefix).with_suffix(".npz")
            values = evaluation.score_category(data[cat]["test"], predict, config["fractions"][fold],
                cal_rows=data[cat]["calibration"], output=archive, full=True, batch_size=2)
            row = dict(fold=fold, arm=arm, seed=seed, category=cat, selected_step=step, **values)
            save(archive.with_suffix(".json"), row)
            rows.append(row)
        del model
        log(f"Retested {fold}/{arm}/{seed}, selected step {step}, {len(rows)}/96 category results")

    df = pd.DataFrame(rows)
    if len(df) != read(root/"COMPLETE.json")["target_rows"] or df.duplicated(["fold","arm","seed","category"]).any():
        raise ValueError("Incomplete target matrix")
    write_csv(df, out/"per_category.csv")
    macro = df.groupby(["arm","category"])[METRICS].mean().groupby("arm").mean()
    write_csv(macro, out/"macro.csv", index=True)
    selected_matches = sum(c["step"] == read(root/"training"/c["fold"]/c["arm"]/str(c["seed"])/"selection.json")["step"]
                           for c in choices if c["arm"] != "C0")
    max_diff = {metric:0.0 for metric in METRICS}
    exact_predictions = 0
    for row in rows:
        prefix = Path("target")/row["fold"]/row["arm"]/str(row["seed"])/row["category"]
        original = read((root/prefix).with_suffix(".json"))
        for metric in METRICS:
            max_diff[metric] = max(max_diff[metric], abs(row[metric]-original[metric]))
        with np.load((root/prefix).with_suffix(".npz")) as old, np.load((out/prefix).with_suffix(".npz")) as new:
            exact_predictions += set(old.files) == set(new.files) and all(np.array_equal(old[k],new[k]) for k in old.files)
    save(out/"COMPLETE.json", dict(target_rows=len(df), selected_matches=selected_matches,
         exact_prediction_archives=exact_predictions, max_absolute_metric_differences=max_diff))
    log(macro.to_string())


if __name__ == "__main__":
    main()
