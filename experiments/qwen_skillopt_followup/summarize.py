"""Create the concise Chinese results handoff from the immutable gate and test outputs."""
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent / "results"


def read(name):
    return json.loads((OUT/name).read_text(encoding="utf8"))


def main():
    test = read("test.json")
    plan = read("selection.json")
    s = test["summaries"]
    role = "入选规则" if test["comparison_role"]=="selected" else "第 2 轮候选（仅诊断）"
    out = ["# SkillOpt 两轮复验", "",
           "研究问题是：在输入图、视觉权重、像素灰区与调用次数固定时，学习可复用的文字检查规则能否改善小缺陷定位？",
           "", "## 选择集", "",
           "两轮使用不同的训练图，在同一组 16 张选择图上择优，小缺陷图用网格 F1，正常图用明确回答 N 的格子比例，对图取平均。", "",
           "| 轮次 | 当前规则 | 候选规则 | 小缺陷图候选分 | 正常图候选分 | 是否采用 |",
           "|---|---:|---:|---:|---:|---|"]
    for r in plan["steps"]:
        cases = r["per_image"]
        pos = mean(x["soft"] for x in cases if x["bucket"]=="small")
        neg = mean(x["soft"] for x in cases if x["bucket"]=="normal")
        out.append(f"| {r['step']} | {r['starting_score']:.4f} | {r['candidate_score']:.4f} | {pos:.4f} | {neg:.4f} | {'否' if r['action']=='reject' else '是'} |")
    out.extend(["", "## 冻结后的六类留出测试", "",
                "36 张图含 18 张小缺陷图、18 张正常图，每类各 3+3 张。网格命中指至少一个 D 格与真实缺陷重叠。所有方法按同图配对。", "",
                f"| 指标 | 初版 | {role} |", "|---|---:|---:|"])
    a, b = s["seed"], s["comparison"]
    def line(label, left, right):
        out.append(f"| {label} | {left} | {right} |")
    for k,name in [("mean_soft","平均选择指标"),("small_score","小缺陷图网格 F1 均值"),("normal_score","正常图明确 N 的格子占比")]:
        line(name,f"{a[k]:.4f}",f"{b[k]:.4f}")
    for k,name in [("small_images_hit","命中小缺陷图"),("abnormal_calls_on_normals","正常图至少一格误报")]:
        line(name,f"{a[k]}/18",f"{b[k]}/18")
    for k,name in [("dice","写回后像素 Dice"),("recall","写回后缺陷像素召回率"),("fpr","写回后像素误报率")]:
        fmt=".4f" if k=="dice" else ".2%"
        line(name,format(a["pixels"][k],fmt),format(b["pixels"][k],fmt))
    ci=test["paired_bootstrap_95"]
    out.extend(["",f"平均选择指标同图差值为 {test['paired_difference']:+.4f}，按类别与正常/缺陷分层的配对图像 bootstrap 95% 区间为 [{ci[0]:+.4f}, {ci[1]:+.4f}]。区间仅描述本次图样，不包含模型重复生成的波动。",
                "", "## 写回规则允许找回多少像素？", ""])
    t=test["oracle"]
    out.append(f"共 {t['truth']} 个真实缺陷像素。DINO 初始检出 {t['base_tp']} 个；漏掉的 {t['truth']-t['base_tp']} 个中，只有 {t['eligible_missed']} 个落在允许改判的灰区。即使可用理想网格标出所有缺陷所在格并保护已检出像素，固定灰区下召回率也至多从 {t['base_tp']/t['truth']:.2%} 提高到 {(t['base_tp']+t['eligible_missed'])/t['truth']:.2%}。这个上限只针对召回率，没有约束误报。")
    out.extend(["", "## 规则与复核资料", "",
        "视觉模型使用校园 Qwen3-VL-Plus，文本优化器为 qwen-plus。训练、选择和测试各自按原图划分，均排除上轮 34 张图。这里没有重复模型种子或测试独立生产批次。",
        "", "[实验协议与资料来源](../README.md)、[逐图计数与配对区间](test.json)、[逐轮采纳依据](selection.json)、[最终规则](best_skill.md)、[第一轮反思及编辑](step1_reflection.json)、[第二轮反思及编辑](step2_reflection.json)。", ""])
    (OUT/"复验结果.md").write_text("\n".join(out),encoding="utf8")


if __name__=="__main__":
    main()
