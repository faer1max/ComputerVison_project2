"""Write the paired fryum operating-point and ranking comparisons from saved results."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/part3/d8_native_fryum_readout"
NAMES = {
    "whole448": "448 整图对照",
    "native_base": "原生整图基线",
    "threshold_selected": "只选判定分位",
    "threshold_Q90": "强制降低到 Q90",
    "fraction_only": "只选热图比例",
    "smaller_fraction": "只选更小的热图比例",
    "nonlinear_only": "只选非线性幂次",
    "joint_score": "联合选择比例与幂次",
    "joint_operating": "联合选择比例、幂次与分位",
}


def bootstrap_small_auc(decisions, draws=5000):
    # The same physical image must be resampled together across all reference seeds.
    sample = decisions[decisions.small | decisions.label.eq("normal")]
    baseline = sample[sample.policy == "native_base"].pivot(index="image", columns="ref", values="score")
    small = sample.groupby("image").small.first().loc[baseline.index].to_numpy()

    def wins(frame):
        scores = frame.to_numpy()
        margins = scores[small, None, :] - scores[None, ~small, :]
        return ((margins > 0) + 0.5 * (margins == 0)).mean(axis=2)

    rng = np.random.default_rng(42)
    def weights(size):
        return rng.multinomial(size, np.full(size, 1 / size), size=draws) / size

    pos, neg = weights(small.sum()), weights((~small).sum())
    ref = wins(baseline)
    output = []
    for name, rows in sample.groupby("policy", sort=False):
        frame = rows.pivot(index="image", columns="ref", values="score").loc[baseline.index, baseline.columns]
        diff = wins(frame) - ref
        resampled = ((pos @ diff) * neg).sum(axis=1)
        low, high = np.quantile(resampled, [.025, .975])
        output.append(dict(policy=name, delta=diff.mean(), low=low, high=high))
    return pd.DataFrame(output).set_index("policy")


def main():
    results = pd.read_csv(OUT / "test_per_reference.csv")
    decisions = pd.read_csv(OUT / "test_decisions.csv")
    ci = bootstrap_small_auc(decisions)
    ci.to_csv(OUT / "paired_small_auc_intervals.csv")
    means = results.groupby("policy").mean(numeric_only=True)
    lines = [
        "# fryum 原生整图的图级读分对照",
        "",
        "使用 B 折的 candle、cashew、chewinggum 验证集选择热图取分比例 f、距离幂次 p 和判定分位 Q。"
        "固定 D8 训练种子 101、第 180 步、2-shot。三组参考种子各自独立建库和标定，使用同一批 fryum 测试图。"
        "原生组的参考图与查询图均采用原始分辨率；像素评价沿用 448×448 和原有前景掩码。",
        "",
        "各项得分和检出率均以百分数表示，按三个参考种子等权平均。小缺陷指掩码面积占比大于零且至多 1%。"
        "小缺陷图 AUROC 比较 75 张小缺陷与 50 张正常图。小缺陷像素 AP 先在每张小缺陷图内计算，再取平均。",
        "",
        "| 方案 | f | p | Q | 整体图 AUROC | 小缺陷图 AUROC | 小缺陷检出率 | 全部缺陷检出率 | 正常误报率 | 小缺陷像素 AP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, title in NAMES.items():
        r = means.loc[name]
        values = [r.auc, r.small_auc, r.small_tpr, r.tpr, r.fpr, r.small_pixel_ap]
        cells = " | ".join(f"{100 * v:.2f}" for v in values)
        lines.append(f"| {title} | {100*r.f:g}% | {r.p:g} | {100*r.q:g} | {cells} |")

    lines += ["", "## 与原生整图基线逐图配对", "",
              "计数按参考种子 42 / 43 / 44 的顺序列出，每次包含同样的 150 张测试图。"
              "找回与漏掉均指相对基线发生翻转的小缺陷。最后一列是小缺陷图 AUROC 的差值及按图分层配对 bootstrap 的 95% 区间，单位为百分点。"
              "区间以当前 checkpoint 和三组参考图为条件，未校正多重比较。",
              "", "| 方案 | 找回小缺陷 | 新漏掉小缺陷 | 新误报正常 | 修正正常误报 | 小缺陷图 AUROC 差值 [95% 区间] |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, data in decisions.groupby("policy", sort=False):
        if name == "native_base":
            continue
        added = data.new_pass & ~data.base_pass
        removed = ~data.new_pass & data.base_pass
        normal = data.label.eq("normal")
        counts = [added & data.small, removed & data.small, added & normal, removed & normal]
        cells = [" / ".join(map(str, v.groupby(data.ref).sum())) for v in counts]
        row = ci.loc[name] * 100
        lines.append("| " + " | ".join([NAMES[name], *cells, f"{row.delta:+.2f} [{row.low:+.2f}, {row.high:+.2f}]"]) + " |")
    source = pd.read_csv(OUT / "source_val_surface.csv").groupby(["f", "p", "q"]).mean(numeric_only=True)
    lines += ["", "## 源验证集选择依据", "",
              "源验证含 60 张缺陷图（其中 49 张小缺陷）与 40 张正常图，各产品另有独立正常标定图，合计 180 张。"
              "取分比例和幂次按三类宏平均小缺陷图 AUROC 选择。判定分位在源宏平均误报率至多 10% 的候选中，按小缺陷召回与特异度的平均值选择。",
              "", "| 方案 | 小缺陷图 AUROC | 小缺陷检出率 | 正常误报率 |",
              "|---|---:|---:|---:|"]
    for name in ("native_base", "threshold_selected", "fraction_only", "nonlinear_only", "joint_score", "joint_operating"):
        config = results[results.policy == name].iloc[0]
        stats = source.loc[(config.f, config.p, config.q)]
        lines.append(f"| {NAMES[name]} | {100*stats.small_auc:.2f} | {100*stats.small_tpr:.2f} | {100*stats.fpr:.2f} |")
    lines += ["", "## 如何解释", "",
              "f 控制一张图内多少高分像素参与平均。Q 控制正常标定图中取哪个图分数作为报警线。每次取 45 张独立正常 fryum 图标定，测试图分数严格大于阈值才报异常。改变 Q 时只移动报警线。",
              "", "p 在每个 patch 的最近邻余弦距离上施加，随后沿用原有插值和平滑，取最高 f 的均值并开 p 次方。"
              "对已聚合的单个图分数再做严格单调变换不能改变图 AUROC。若使用非线性仅用于图级报警，对外输出的原始热图可以保留基线像素 AP。",
              "", "此前原生分辨率试验在 A 折源验证子集上观察到 fryum 小缺陷像素 AP 下降。这里评估 B 折训练模型在留出 fryum 上的表现。"
              "两次的 checkpoint、样本和主要指标有所不同。fryum 是已讨论过的公开基准，本次控制的是新读分参数对测试标签的依赖。",
              "", "具体数值阈值、每张图的判定、源验证候选全表分别见同目录的 test_per_reference.csv、test_decisions.csv 和 source_val_surface.csv。"]
    (OUT / "fryum_readout_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
