"""Compare the two source-selected continuations with their parent on held-out products."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/cross_category_study"))
from dino_real_data import FrozenCache, GROUPS, REF_SEEDS, datasets
from dino_real_metrics import mask_for, ranking_metrics
from run_dino_real import json_write, restore
from native_ops import NativeOps, make_models


BASE = ROOT / "outputs/part3/dino_real_4060/B/D8-101/step-180.pt"
DEFAULT_OUT = ROOT / "outputs/part3/native_d8_continuation"
HISTORY = ROOT / "outputs/part3/d8_native_fryum_readout"
METRICS = ("image_auc", "image_ap", "pixel_auc", "pixel_ap", "small_image_auc",
           "small_pixel_ap", "small_recall", "recall", "fpr")


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def locked_checkpoints(run, base):
    variants = {"A": (0, base)}
    for arm in ("B", "C"):
        folder = run / arm
        selected = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
        step = int(selected["step"])
        if step not in (0, 10, 20, 40, 60):
            raise ValueError(f"Unexpected source-selected continuation step: {arm}/{step}")
        expected = folder / f"step-{step:03d}.pt"
        if expected.name != selected["checkpoint"] or not expected.is_file():
            raise ValueError(f"Invalid checkpoint in selection record: {folder}")
        variants[arm] = (step, expected)
    return variants


@torch.inference_mode()
def measure(ops, data, seed):
    refs = data["refs"][seed]
    cal, test = data["calibration"], data["test"]
    assert not set(cal.image).intersection(test.image) and not set(refs).intersection(cal.image)
    assert not set(refs).intersection(test.image) and cal.label.eq("normal").all()
    bank = ops.bank(refs)
    cal_scores = [{"image": row.image, "score": float(ops.query(row, bank, 2).score)}
                  for row in cal.itertuples()]
    threshold = float(np.quantile([r["score"] for r in cal_scores], .95, method="higher"))
    positive_pixels, negative_pixels, images = [], [], []
    for row in test.itertuples():
        out = ops.query(row, bank, 2)
        heat = out.heatmap.detach().cpu().numpy().reshape(448, 448)
        score = float(out.score)
        gt = mask_for(row.mask if row.label == "anomaly" else None)
        assert (row.label == "anomaly") == bool(gt.any())
        pos = heat[gt]
        neg = heat[~gt]
        small = bool(0 < gt.mean() <= .01)
        ap = float(ranking_metrics(pos, np.sort(neg))[1]) if small else None
        if pos.size:
            positive_pixels.append(pos)
        negative_pixels.append(neg)
        images.append(dict(image=row.image, label=row.label, small=small, score=score,
                           alarm=score > threshold, small_pixel_ap=ap))
    pixel_auc, pixel_ap = ranking_metrics(np.concatenate(positive_pixels),
                                          np.sort(np.concatenate(negative_pixels)))
    vals = pd.DataFrame(images)
    y = vals.label.eq("anomaly")
    sub = ~y | vals.small
    metrics = dict(image_auc=float(roc_auc_score(y, vals.score)),
                   image_ap=float(average_precision_score(y, vals.score)),
                   pixel_auc=pixel_auc, pixel_ap=pixel_ap,
                   small_image_auc=float(roc_auc_score(y[sub], vals.score[sub])),
                   small_pixel_ap=float(vals.loc[vals.small, "small_pixel_ap"].mean()),
                   small_recall=float(vals.alarm[vals.small].mean()), recall=float(vals.alarm[y].mean()),
                   fpr=float(vals.alarm[~y].mean()), threshold=threshold,
                   positives=int(y.sum()), negatives=int((~y).sum()), small_images=int(vals.small.sum()),
                   tp=int(vals.alarm[y].sum()), fp=int(vals.alarm[~y].sum()),
                   small_tp=int(vals.alarm[vals.small].sum()))
    return dict(metrics=metrics, images=images, calibration=cal_scores, references=list(refs))


def verify_fryum(seed, result, history):
    old = pd.read_csv(history / "test_decisions.csv")
    old = old[(old.policy == "nonlinear_only") & (old.ref == seed)].set_index("image")
    new = pd.DataFrame(result["images"]).set_index("image")
    assert old.index.is_unique and len(old) == len(new) == 150
    old = old.loc[new.index]
    assert old.label.equals(new.label) and np.array_equal(old.small, new.small)
    np.testing.assert_allclose(new.score, old.score, rtol=8e-4, atol=2e-5)
    np.testing.assert_array_equal(new.alarm, old.new_pass)
    original = pd.read_csv(history / "test_per_reference.csv")
    original = original[(original.policy == "nonlinear_only") & (original.ref == seed)].iloc[0]
    metrics = result["metrics"]
    # FP32 nearest-neighbor ties and Gaussian arithmetic can differ between GPUs.
    np.testing.assert_allclose(metrics["small_pixel_ap"], original.small_pixel_ap, atol=.001, rtol=0)
    np.testing.assert_allclose(metrics["threshold"], original.t, rtol=8e-4, atol=2e-5)
    return dict(max_score_error=float((new.score - old.score).abs().max()),
                small_pixel_ap_error=float(metrics["small_pixel_ap"] - original.small_pixel_ap),
                disagreement_count=int((new.alarm != old.new_pass).sum()))


def report(output, records):
    per_ref, decisions, calibration = [], [], []
    for row in records:
        key = {k: row[k] for k in ("arm", "category", "seed", "step")}
        per_ref.append({**key, **row["metrics"]})
        decisions.extend({**key, **image} for image in row["images"])
        calibration.extend({**key, **image} for image in row["calibration"])
    details, imgs = pd.DataFrame(per_ref), pd.DataFrame(decisions)
    if len(details) != 27 or imgs.image.nunique() != 460:
        raise ValueError("Incomplete target comparisons")
    details.to_csv(output / "per_reference.csv", index=False)
    imgs.to_csv(output / "decisions.csv", index=False)
    pd.DataFrame(calibration).to_csv(output / "calibration.csv", index=False)
    grouped = details.groupby(["arm", "category"])[list(METRICS)].mean()
    grouped.to_csv(output / "per_category.csv")
    macro = grouped.groupby(level="arm").mean()
    macro.to_csv(output / "macro.csv")
    pairs = []
    for first, second in (("C", "A"), ("C", "B"), ("B", "A")):
        index = ["category", "seed", "image"]
        x = imgs[imgs.arm == first].set_index(index)
        y = imgs[imgs.arm == second].set_index(index).loc[x.index]
        np.testing.assert_array_equal(x.label, y.label)
        opened, closed = x.alarm & ~y.alarm, ~x.alarm & y.alarm
        negative = x.label.eq("normal")
        counts = pd.DataFrame(dict(small_recovered=opened & x.small, small_lost=closed & x.small,
                                   new_fp=opened & negative, removed_fp=closed & negative))
        counts = counts.groupby(level=["category", "seed"]).sum()
        delta = details[details.arm == first].set_index(["category", "seed"])[list(METRICS)]
        delta = delta - details[details.arm == second].set_index(["category", "seed"])[list(METRICS)]
        pairs.append(delta.join(counts).assign(contrast=f"{first}-{second}").reset_index())
    pd.concat(pairs).to_csv(output / "paired_differences.csv", index=False)
    lines = ["# 原生整图续训的跨产品测试", "",
             "B 折训练，A 折的三个产品用于测试。A 组是第 0 步原权重，B 组按线性图分数续训，"
             "C 组按平方图分数续训。B、C 的权重由源验证选定。"
             "三组均以距离平方、最高 0.3% 和独立正常标定的 Q95 评估。", "",
             "下表按产品和参考种子等权平均，单位为百分数。"
             "小缺陷的掩码面积占比至多 1%，小缺陷像素 AP 是逐图 AP 均值。", "",
             "| 组 | 追加步数 | 图 AUROC | 像素 AUROC | 像素 AP | 小缺陷图 AUROC | 小缺陷召回 | 小缺陷像素 AP | 正常误报率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cols = ["image_auc", "pixel_auc", "pixel_ap", "small_image_auc", "small_recall", "small_pixel_ap", "fpr"]
    for arm, row in macro.iterrows():
        step = int(details.loc[details.arm == arm, "step"].iloc[0])
        lines.append(f"| {arm} | {step} | " + " | ".join(f"{100*row[c]:.2f}" for c in cols) + " |")
    for first, second in (("C", "A"), ("C", "B")):
        diff = (macro.loc[first] - macro.loc[second]) * 100
        lines.append(f"| {first}−{second}（百分点） | — | " + " | ".join(f"{diff[c]:+.2f}" for c in cols) + " |")
    lines += ["", "各产品及各参考种子的指标见 per_category.csv 和 per_reference.csv。"
              "paired_differences.csv 按同一批测试图列出找回或新漏的小缺陷、新增或消除的误报及配对指标差。"
              "三组参考种子复用相同的 460 张测试图。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--foreground-cache", type=Path)
    parser.add_argument("--fryum-history", type=Path, default=HISTORY)
    args = parser.parse_args()
    variants = locked_checkpoints(args.out, args.base)
    output = args.out / "target"
    output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cache = FrozenCache(args.foreground_cache) if args.foreground_cache else None
    student, teacher = make_models(args.base)
    data = datasets()
    records, reused = [], {}
    parent_params = None
    for arm, (step, checkpoint) in variants.items():
        weights = restore(checkpoint, student)["params"]
        if arm == "A":
            parent_params = weights
        elif step == 0:
            if weights.keys() != parent_params.keys() or any(
                    not torch.equal(values, parent_params[name]) for name, values in weights.items()):
                raise ValueError(f"{arm} selected +0 but its parameters differ from the parent")
        ops = NativeOps(student, teacher, foreground_cache=cache)
        digest = fingerprint(checkpoint)
        for category in GROUPS["A"]:
            for seed in REF_SEEDS:
                key = dict(arm=arm, step=step, category=category, seed=seed, checkpoint_sha256=digest)
                path = output / arm / category / f"ref-{seed}.json"
                row = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                if any(row.get(k) != v for k, v in key.items()):
                    if step == 0 and (category, seed) in reused:
                        result = reused[(category, seed)]
                    else:
                        result = measure(ops, data[category], seed)
                    row = {**result, **key}
                    if arm == "A" and category == "fryum":
                        row["reproduction"] = verify_fryum(seed, row, args.fryum_history)
                    json_write(path, row)
                if arm == "A":
                    reused[(category, seed)] = {k: row[k] for k in ("metrics", "images", "calibration", "references")}
                records.append(row)
                print(f"{arm} +{step} {category} ref-{seed}  small AUROC={row['metrics']['small_image_auc']:.5f}",
                      flush=True)
    report(output, records)
    json_write(output / "COMPLETE.json", dict(configurations=len(records), unique_target_images=460,
               source="B", target="A", selected_steps={k: v[0] for k, v in variants.items()}))


if __name__ == "__main__":
    main()
