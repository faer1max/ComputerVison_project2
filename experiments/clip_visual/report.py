"""Validate the completed five-arm two-fold study and write a Chinese report."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
GROUPS = {"A": ("capsules", "fryum", "pipe_fryum"), "B": ("candle", "cashew", "chewinggum")}
ARMS = {"C0": ("冻结基线", 0), "C4-1": ("第 24 层 V LoRA", 16384),
        "C5-1": ("第 24 层完整解冻", 12596224), "C4-4": ("第 21–24 层 V LoRA", 65536),
        "C5-4": ("第 21–24 层完整解冻", 50384896), "C5-23": ("第 23 层完整解冻", 12596224)}
SEEDS = (101, 102, 103)
STEPS = (0, 30, 60, 120, 180)
METRICS = ("image_auroc", "pixel_auroc", "pixel_ap", "small_defect_ap", "native_auroc", "aupro")
HEADERS = ("图级 AUROC", "像素 AUROC", "像素 AP", "小缺陷 AP", "原生图级 AUROC", "AUPRO")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def table(columns, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     [columns, ["---"] * len(columns), *rows])


def build(out, manifest):
    run = read(out / "run_manifest.json")
    done = read(out / "COMPLETE.json")
    require(run["smoke"] is False and done["smoke"] is False, "Formal study required")
    require(set(run["arms"]) == set(ARMS) - {"C0"} and set(run["folds"]) == set(GROUPS) and
            list(STEPS) == run["steps"] and set(run["seeds"]) == set(SEEDS), "Incomplete matrix")
    require(done["fits"] == 30 and done["target_rows"] == 96 and
            run["text_sha256"] == done["text_sha256"], "Completion metadata mismatch")
    require(hashlib.sha256(manifest.read_bytes()).hexdigest() == run["manifest_sha256"], "Source manifest mismatch")
    data = read(manifest)["data"]
    require(sum(len(data[c]["test"]) for cats in GROUPS.values() for c in cats) == 960, "Target count mismatch")
    for pattern, count in (("training/*/*/*/selection.json", 30), ("training/*/*/*/checkpoint_*.pt", 150),
                           ("training/*/*/*/checkpoint_*.json", 150), ("target/*/*/*/*.json", 96),
                           ("target/*/*/*/*.npz", 96)):
        require(len(list(out.glob(pattern))) == count, f"Wrong file count for {pattern}")
    selections = {}
    rows = {}
    for fold, source in GROUPS.items():
        target = GROUPS["A" if fold == "B" else "B"]
        for arm in ARMS:
            for seed in ((0,) if arm == "C0" else SEEDS):
                step = 0
                if arm != "C0":
                    fit = out / "training" / fold / arm / str(seed)
                    selected = read(fit / "selection.json")
                    scores = {}
                    for s in STEPS:
                        path = fit / f"checkpoint_{s:03}.json"
                        val = read(path)
                        require(path.with_suffix(".pt").stat().st_size > 0 and val["step"] == s and
                                set(val["categories"]) == set(source), f"Checkpoint mismatch in {path}")
                        recalculated = mean(float(v[k]) for v in val["categories"].values()
                                            for k in ("image_auroc", "pixel_auroc"))
                        require(math.isclose(val["score"], recalculated, abs_tol=1e-10), f"Score mismatch in {path}")
                        scores[s] = val["score"]
                    step = max(STEPS, key=lambda s: (scores[s], -s))
                    require(selected["step"] == step and math.isclose(selected["score"], scores[step]),
                            f"Selection mismatch in {fit}")
                    selections[arm, fold, seed] = (step, scores)
                for cat in target:
                    path = out / "target" / fold / arm / str(seed) / f"{cat}.json"
                    result = read(path)
                    require((result["fold"], result["arm"], result["seed"], result["category"],
                             result["selected_step"]) == (fold, arm, seed, cat, step), f"Target mismatch in {path}")
                    require(all(math.isfinite(result[k]) for k in METRICS), f"Invalid metric in {path}")
                    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
                        require(archive["image"].tolist() == [r["image"] for r in data[cat]["test"]],
                                f"Prediction IDs mismatch in {path}")
                    rows[arm, fold, cat, seed] = result
    with (out / "per_category.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    require(len(csv_rows) == 96 and set(rows) ==
            {(r["arm"], r["fold"], r["category"], int(r["seed"])) for r in csv_rows}, "per_category.csv mismatch")

    def arm_mean(arm, metric):
        return mean(v[metric] for key, v in rows.items() if key[0] == arm)

    summary = table(("组别", "视觉更新范围", "参数量", *HEADERS),
                    [[a, desc, f"{count:,}", *[f"{100*arm_mean(a,m):.2f}" for m in METRICS]]
                     for a, (desc, count) in ARMS.items()])
    pairs = [("C4-1", "C0"), ("C5-1", "C0"), ("C4-4", "C0"), ("C5-4", "C0"),
             ("C5-1", "C4-1"), ("C5-4", "C4-4"), ("C4-4", "C4-1"),
             ("C5-4", "C5-1"), ("C5-23", "C5-1")]
    contrasts = []
    for a, b in pairs:
        keys = [(fold, cat, seed) for arm, fold, cat, seed in rows if arm == a]
        def difference(key, metric):
            fold, cat, seed = key
            return rows[a, fold, cat, seed][metric] - rows[b, fold, cat, 0 if b == "C0" else seed][metric]
        contrasts.append([f"{a} − {b}", *[f"{100*mean(difference(key, m) for key in keys):+.2f}" for m in METRICS]])
    pair_table = table(("同产品配对差值", *HEADERS), contrasts)
    trajectories = []
    for arm in list(ARMS)[1:]:
        selected = [v for k, v in selections.items() if k[0] == arm]
        peak = mean(scores[step] for step, scores in selected)
        last = mean(scores[180] for _, scores in selected)
        trajectories.append([arm, *[sum(t == s for t, _ in selected) for s in STEPS],
                             f"{100*peak:.2f}", f"{100*last:.2f}", f"{100*(last-peak):+.2f}"])
    cp_table = table(("组别", *[f"第 {s} 步" for s in STEPS], "源验证峰值", "源验证末步", "末步减峰值"), trajectories)
    body = [
        "# CLIP 视觉编码器微调结果",
        "## 留出产品的图级检测与像素定位",
        "各指标以百分制报告。每个产品先对训练种子取平均，再对六个留出产品等权平均。C0 每个产品评估一次。",
        summary,
        "## 配对比较",
        "每个差值均先按相同目标产品和相同训练种子配对，再取平均，单位为百分点。与 C0 比较时共用该产品的冻结预测。",
        pair_table,
        "## 检查点与过拟合诊断",
        "各组共 6 次拟合，表中五列计数为选中对应检查点的次数。源验证分是三个源类的图级和像素 AUROC 等权均值。"
        "峰值与末步列均在每次拟合内计算后取平均，平分优先选较早步。峰值后回落反映源验证退化，目标成绩对应源侧选定权重。",
        cp_table,
        "## 数据与计分口径",
        "A 组为 capsules、fryum、pipe_fryum，B 组为 candle、cashew、chewinggum。"
        "A 训练有 368 张图、92 张源验证图，目标 B 共 500 张测试图。B 训练有 400 张图、100 张源验证图，目标 A 共 460 张测试图。"
        "两折合计 960 张独立目标测试图，共 600 张缺陷、360 张正常。各组复用相同图像。",
        f"文本侧全程冻结。两折的热图取分比例复用原始 P0 源验证结果，A 为 {run['fractions']['A']:.2%}，B 为 {run['fractions']['B']:.2%}。"
        "热图由第 24 层图块双线性上采样并平滑获得。小缺陷 AP 先在每幅掩码面积占比至多 1% 的异常图内计算像素 AP。"
        "AUPRO 的区域采用 8 连通，积分至 FPR 0.30。原生图级分来自整图与两条冻结提示的匹配。",
        "通过完整性核验的产出包括 30 次拟合、150 个训练检查点和 96 组目标产品预测。"
        "参数量仅计训练参数，LoRA 在 V 投影使用 rank 8。单层位置比较使用 C5-23 与 C5-1。"
    ]
    remote_fits = [read(path) for path in sorted(out.glob("training/*/*/*/hpc_provenance.json"))]
    if remote_fits:
        body.extend([
            "## 计算环境",
            f"30 次拟合中有 {len(remote_fits)} 次在学校 HPC 完成，表中列出实际采用的分片。"
            "两端共用同一 FP32 视觉输入缓存、冻结文本向量、数据清单和选择规则。"
            "设备和 PyTorch 版本存在差异，跨设备梯度计算可能带来数值差异。",
            table(("源折", "组别", "种子", "GPU", "PyTorch", "Slurm 作业"),
                  [[p["fold"], p["arm"], p["seed"], p["gpu"], p["torch"], p["slurm_job"]]
                   for p in remote_fits])
        ])
    return "\n\n".join(body) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/part3/dino_real_4060/manifest.json")
    args = parser.parse_args()
    report = build(args.out, args.manifest)
    tmp = args.out / "RESULTS.md.pending"
    tmp.write_text(report, encoding="utf8")
    os.replace(tmp, args.out / "RESULTS.md")
