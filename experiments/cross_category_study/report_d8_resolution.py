"""Generate the Chinese readout from the verified resolution-control run."""
from pathlib import Path
import json
import pandas as pd

root=Path(__file__).resolve().parents[2]/"outputs/part3/dino_real_resolution_control"
names=dict(whole448="整图 448",whole784="整图 784",tiles784="784 四切片",native="原生整图")


def report():
    status=json.loads((root/"COMPLETE.json").read_text())
    assert status["configurations"]==24
    macro=pd.read_csv(root/"macro.csv").set_index("mode")
    detail=pd.read_csv(root/"per_category.csv")
    small=detail.pivot(index="category",columns="mode",values="small_defect_ap")
    contrasts=pd.read_csv(root/"small_ap_contrasts.csv")
    lines=["# D8 输入分辨率、切片与小缺陷定位", "",
           "在既有源验证样本上，使用相同 D8 权重、2 张正常参考图（参考种子 42）及 8 个旋转做配对评估。共 6 类、192 张图，其中 99 张小缺陷图。训练种子 101，源 A、B 选择的 checkpoint 分别为第 0 步和第 180 步。", "",
           "| 输入 | 图级 AUROC | 像素 AUROC | 像素 AP | 小缺陷 AP | AUPRO |",
           "|---|---:|---:|---:|---:|---:|"]
    for mode,row in macro.iterrows():
        lines.append("| "+names[mode]+" | "+" | ".join(f"{row[k]:.2%}" for k in ["image_auroc","pixel_auroc","pixel_ap","small_defect_ap","aupro"])+" |")
    lines+=["","## 不同产品的小缺陷 AP","",
            "| 产品 | 整图 448 | 整图 784 | 784 四切片 | 原生整图 |","|---|---:|---:|---:|---:|"]
    for cat,row in small.iterrows():
        lines.append("| "+cat+" | "+" | ".join(f"{row[k]:.2%}" for k in names)+" |")
    lines+=["","## 逐图配对差值","",
            "小缺陷 AP 为图内像素 AP，再对图与产品分层平均。在每个产品内部对小缺陷图有放回配对抽样 5,000 次，区间只描述本样本与固定种子下的波动。","",
            "| 比较（前者减后者） | 小缺陷 AP 差值 | 95% 区间，百分点 |","|---|---:|---:|"]
    for r in contrasts.itertuples():
        lines.append(f"| {names[r.treatment]} − {names[r.control]} | {100*r.small_ap_delta:+.2f} 个百分点 | [{100*r.ci_low:+.2f}, {100*r.ci_high:+.2f}] |")
    lines+=["","## 特征与几何口径","",
            "整图 784 从原始 RGB 直接双线性缩放后一次前向，保留 56×56 个图块。四切片使用同一份 784 图像与相同尺寸的最终网格，重叠边缘只作上下文。其差值综合反映局部视野、位置编码及切片边界的作用。每种方案的查询及参考特征都使用同一模式提取。",
            "原生整图直接输入解码 RGB，在右侧和底部反射补齐至 14 的倍数。该组保持原始长宽比，参考图仍用既定旋转和插值，距图在扣除补边坐标后映射到与基线相同的 448×448 评价空间。这里保留的是查询输入的原始采样，最终热图与像素级评价仍采用课程口径。原生整图与正方形 784 的比较也包含长宽比和位置网格变化。",
            "所有模式复用整图冻结前景、最近邻距离、σ=4 平滑和源侧锁定读分比例（A 为 0.1%，B 为 0.3%）。448 与四切片的五项主指标已按产品和上一次小试存档核对，容差为 0.00001。此次试验没有更新模型参数。",
            "","[逐类指标](per_category.csv) · [逐图配对记录](paired_images.csv) · [复现入口](../../../experiments/cross_category_study/compare_d8_resolution.py)"]
    lines+=["","## 正常参考库核查","",
            "从每类四种模式的实际运行记录核对参考图路径与 bank 行数。六类均使用相同的两张正常图与每图八个旋转。","",
            "| 产品 | 原始宽×高 | 448 库 | 784 整图库 | 784 切片库 | 原生图库 |","|---|---:|---:|---:|---:|---:|"]
    for cat in small.index:
        runs=[json.loads((root/cat/(mode+".json")).read_text()) for mode in names]
        w,h=runs[-1]["original_size"]
        counts=[r["bank_patches"] for r in runs]
        assert all(r["reference_images"]==runs[0]["reference_images"] for r in runs)
        assert counts==[16384,50176,50176,16*((w+13)//14)*((h+13)//14)]
        lines.append(f"| {cat} | {w}×{h} | "+" | ".join(f"{v:,}" for v in counts)+" |")
    (root/"分辨率对照结果.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
