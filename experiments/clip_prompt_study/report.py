"""Verify the paired experiment and summarize its saved results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/part3/clip_prompt_study"
NAMES={"P0":"P0 原版损坏","P1":"P1 加 defective","P2":"P2 加 missing piece",
       "P3":"P3 加 scratched surface","soft":"浅层 + 深层软提示","free":"自由双原型"}
METRICS={"image_auroc":"图级 AUROC（热图）","native_auroc":"图级 AUROC（原生）",
         "pixel_auroc":"像素 AUROC","pixel_ap":"像素 AP","small_defect_ap":"小缺陷 AP"}


def table(data):
    vals=data.rename(index=NAMES,columns=METRICS)
    out=["| 组别 | "+" | ".join(vals.columns)+" |","|---|"+"---:|"*len(vals.columns)]
    out.extend("| "+str(i)+" | "+" | ".join(f"{100*x:.2f}" for x in row)+" |" for i,row in vals.iterrows())
    return "\n".join(out)


def main():
    assert (OUT/"COMPLETE.json").is_file()
    per=pd.read_csv(OUT/"per_category.csv")
    cols=list(METRICS)
    assert len(per)==60 and not per.duplicated(["fold","arm","category","seed"]).any()
    assert np.isfinite(per[cols]).all().all()
    result=per.groupby(["arm","category"])[cols].mean().groupby("arm").mean().loc[list(NAMES)]
    selections=[]
    for fold in ("A","B"):
        for seed in (101,102,103):
            starts=[]
            schedules=[]
            for arm in ("free","soft"):
                base=OUT/"training"/fold/arm/str(seed)
                best=json.loads((base/"best.json").read_text())
                assert [m["step"] for m in best["checkpoints"]]==[0,30,60,120,180]
                pick=max(best["checkpoints"],key=lambda m:(m["validation_score"],-m["step"]))
                assert best["step"]==pick["step"]
                init=torch.load(base/"checkpoint_000.pt",map_location="cpu",weights_only=True)
                final=torch.load(base/"checkpoint_180.pt",map_location="cpu",weights_only=True)
                starts.append(init["prototypes"])
                schedules.append(init["configuration"]["schedule_sha256"])
                assert len(final["history"])==180
                tail=np.mean([v["loss"] for v in final["history"][-60:]])
                selections.append((fold,seed,arm,best["step"],best["validation_score"],tail))
            torch.testing.assert_close(*starts,rtol=0,atol=0)
            assert schedules[0]==schedules[1]
    val=pd.DataFrame(selections,columns=["source_fold","seed","arm","chosen_step","source_validation","last_epoch_mean_loss"])
    from cache import records
    from run import GROUPS,evaluate,save
    torch.set_num_threads(4)
    parts,lookup=records()
    locked=json.loads((OUT/"fraction_selection.json").read_text())
    final_scores=[]
    for fold,seed,arm,step,_,_ in selections:
        last=OUT/"training"/fold/arm/str(seed)/"checkpoint_180.pt"
        proto=torch.load(last,map_location="cpu",weights_only=True)["prototypes"]
        for cat in GROUPS["B" if fold=="A" else "A"]:
            dest=OUT/"fixed180"/fold/arm/str(seed)/(cat+".json")
            if not dest.exists():
                rows=[lookup[r["image"]] for r in parts[cat]["test"]]
                m=evaluate(rows,proto,locked[fold]["fraction"],True)
                save(dest,dict(fold=fold,seed=seed,arm=arm,category=cat,**m))
            final_scores.append(json.loads(dest.read_text()))
    diag=pd.DataFrame(final_scores)
    diag.to_csv(OUT/"fixed180_per_category.csv",index=False)
    fixed=diag.groupby(["arm","category"])[cols].mean().groupby("arm").mean()
    val.to_csv(OUT/"selection_audit.csv",index=False)
    fractions=json.loads((OUT/"fraction_selection.json").read_text())
    lines=["# CLIP 提示实验结果","",
           "六类 VisA 按产品两折互换，共 960 张独立目标测试图。以下为百分数。训练组先对三个种子取均值，再对六类等权平均。小缺陷按真值面积占整图不超过 1% 定义，先计算单图 AP，再对产品内图像取平均。","",
           table(result),"","## 三类实验","",
           "P0 使用 damaged object。P1、P2、P3 均保留 damaged object，并分别加 defective object、object with a missing piece、object with a scratched surface。正常提示均为 object。两条异常文本分别编码、归一化、等权平均、再归一化。此阶段冻结已有 MVTec 提示。","",
           "软提示组更新 43,008 个浅层与深层连续参数。自由双原型组更新两个 768 维向量。逐折逐种子验证了两组起始原型和图像批次一致，使用相同图级与像素损失、学习率和训练步数。所有架构均冻结视觉骨干。","",
           f"源折 A、B 的 P0 验证分别选择热图比例 {fractions['A']['fraction']*100:g}% 和 {fractions['B']['fraction']*100:g}%。各折所有实验共用。","",
           "## 主要对照",""]
    for a,b in [("P1","P0"),("P2","P1"),("P3","P1"),("soft","P0"),("free","P0"),("soft","free")]:
        diff=100*(result.loc[a]-result.loc[b])
        lines.append(f"- {NAMES[a]} 减 {NAMES[b]}，热图图级 AUROC {diff.image_auroc:+.2f}、像素 AUROC {diff.pixel_auroc:+.2f}、像素 AP {diff.pixel_ap:+.2f}、小缺陷 AP {diff.small_defect_ap:+.2f} 个百分点。")
    lines+=["","差值描述该六类基准。缺失、划痕措辞的总体比较没有按缺陷亚型分层。","",
            "## 训练与初始化核验","",
            "用六类各 3 张正常图、3 张缺陷图，在 CPU 独立重建 P0。与 Part 2 存档相比，36 张图的热图最大绝对误差为 1.79×10⁻⁷，原生整图分数为 1.79×10⁻⁷，原版 top-1% 图分数为 1.20×10⁻⁷。",""]
    for arm in ("free","soft"):
        group=val[val.arm==arm]
        chosen=", ".join(str(int(x)) for x in group.chosen_step)
        lines.append(f"- {NAMES[arm]}的末轮平均训练损失为 {group.last_epoch_mean_loss.mean():.4f}。按 A、B 源折和种子 101–103 排列，选中步数依次为 {chosen}。")
    lines+=["","### 固定第 180 步","",
            "与上表使用完全相同的目标清单与读分比例。这里固定使用末轮权重，作为独立诊断。","",table(fixed),"",
            "[固定 180 步的逐类结果](fixed180_per_category.csv)","","## 分折成绩",""]
    for fold,sub in per.groupby("fold"):
        lines += [f"### 源折 {fold}","",table(sub.groupby(["arm","category"])[cols].mean().groupby("arm").mean().loc[list(NAMES)]),""]
    lines+=["[逐类、逐种子数据](per_category.csv) · [源验证选点](selection_audit.csv) · [读分比例验证记录](fraction_selection.json)"]
    (OUT/"RESULTS_CN.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(table(result))


if __name__=="__main__":
    main()
