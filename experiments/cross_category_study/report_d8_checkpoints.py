"""Publish the paired audit after its three completion events (Windows)."""
from pathlib import Path
import ctypes
import json
import os
import traceback
from ctypes import wintypes

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT=Path(__file__).resolve().parents[2]/"outputs/part3/dino_real_checkpoint_audit"


def await_marker(folder):
    api=ctypes.WinDLL("kernel32",use_last_error=True)
    api.FindFirstChangeNotificationW.argtypes=[wintypes.LPCWSTR,wintypes.BOOL,wintypes.DWORD]
    api.FindFirstChangeNotificationW.restype=wintypes.HANDLE
    for name in ("FindNextChangeNotification","FindCloseChangeNotification"):
        getattr(api,name).argtypes=[wintypes.HANDLE]
    api.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    api.WaitForSingleObject.restype=wintypes.DWORD
    folder.mkdir(parents=True,exist_ok=True)
    handle=api.FindFirstChangeNotificationW(str(folder),False,1|16)
    if handle in (None,ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        while not (folder/"COMPLETE.json").exists():
            if (folder/"ERROR.txt").exists():
                raise RuntimeError((folder/"ERROR.txt").read_text(encoding="utf-8"))
            if api.WaitForSingleObject(handle,0xffffffff)!=0 or not api.FindNextChangeNotification(handle):
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        api.FindCloseChangeNotification(handle)


def table(frame, columns):
    lines=["| "+" | ".join(title for _,title,_ in columns)+" |","| "+" | ".join("---" for _ in columns)+" |"]
    for _,row in frame.iterrows():
        cells=[]
        for key,_,format_ in columns:
            value=row[key]
            cells.append("—" if pd.isna(value) else format(value,format_))
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)


def report():
    for folder in (OUT,OUT/"fixed_loss",OUT/"source_tile_pilot"):
        await_marker(folder)
    frame=pd.read_csv(OUT/"checkpoint_by_fold_seed.csv").merge(
        pd.read_csv(OUT/"fixed_training_loss.csv"),on=["source","seed","step"],validate="one_to_one")
    assert len(frame)==30 and frame.source_selected.sum()==6
    frame.to_csv(OUT/"D8_all_checkpoints.csv",index=False,encoding="utf-8-sig")
    fold=frame.groupby(["source","target","step"],as_index=False).mean(numeric_only=True)
    fold.to_csv(OUT/"D8_fold_curves.csv",index=False,encoding="utf-8-sig")
    selected=frame[frame.source_selected]
    official=pd.read_csv(OUT.parent/"dino_real_4060/target_macro.csv")
    d8=official[(official.arm=="D8")&(official.compression==1)].iloc[0]
    for metric in ("image_auroc","pixel_auroc","pixel_ap","small_defect_ap","aupro"):
        assert abs(selected["target_"+metric].mean()-d8[metric])<1e-7
    fig,axes=plt.subplots(2,3,figsize=(12,6),constrained_layout=True)
    for i,(source,sub) in enumerate(frame.groupby("source")):
        for j,(col,title) in enumerate([("fixed_total_loss","Train loss"),("target_pixel_ap","Held-out pixel AP"),
                                        ("target_small_defect_ap","Held-out small-defect AP")]):
            ax=axes[i,j]
            for seed,curve in sub.groupby("seed"):
                curve=curve.sort_values("step")
                factor=1 if j==0 else 100
                ax.plot(curve.step,curve[col]*factor,marker="o",ms=3,label=str(seed))
                chosen=curve[curve.source_selected]
                ax.scatter(chosen.step,chosen[col]*factor,facecolors="none",edgecolors="black",s=85)
            ax.set_title(f"{source} to {sub.target.iloc[0]} | {title}")
            ax.set_xticks([0,30,60,120,180])
            ax.set_xlabel("Training step")
            ax.set_ylabel("Loss" if j==0 else "%")
            ax.grid(alpha=.2)
    axes[0,0].legend(title="Training seed",fontsize=8)
    fig.savefig(OUT/"D8_curves.png",dpi=155)
    plt.close(fig)
    cols=[("source","训练折","s"),("target","测试折","s"),("step","步数",".0f"),("fixed_total_loss","固定训练对损失",".4f"),
          ("total_loss","近 30 步损失",".4f"),("source_val_pixel_ap","源验证像素 AP",".2%"),
          ("target_image_auroc","目标图级 AUROC",".2%"),("target_pixel_auroc","目标像素 AUROC",".2%"),
          ("target_pixel_ap","目标像素 AP",".2%"),("target_small_defect_ap","目标小缺陷 AP",".2%")]
    parts=["# D8 完整解冻末四层的跨折诊断","## 各 checkpoint 的训练与测试",
           "A 包含 capsules、fryum、pipe_fryum，B 包含 candle、cashew、chewinggum。表内由每折三个训练种子等权平均。每个种子的目标成绩先对三个目标产品和三个参考种子等权平均。A→B 有 500 张独立目标图，B→A 有 460 张。",
           "固定训练对损失是在每个权重上重算的训练目标。每折固定 240 对图，所有真实缺陷图各一次，同产品正常图按固定清单配对。参考种子 42、微批 2 对、BF16 前向均沿用训练设置。总损失为图级项＋掩码项＋0.1×正常特征保持项。近 30 步损失为在线更新前的已记录批损失均值，第 0 步没有历史更新。",
           table(fold,cols),"![两个训练折的损失与留出折表现](D8_curves.png)",
           "空心黑圈标出原方案仅用源验证选定的 checkpoint。曲线的其他目标成绩属于事后诊断。正式主结果沿用原先选定的权重。"]
    for source,sub in fold.groupby("source"):
        early=sub[sub.step==60].iloc[0]
        last=sub[sub.step==180].iloc[0]
        parts.append(f"{source} 训练时，从 60 步到 180 步，固定训练损失由 {early.fixed_total_loss:.4f} 到 {last.fixed_total_loss:.4f}，另一折像素 AP 由 {early.target_pixel_ap:.2%} 到 {last.target_pixel_ap:.2%}，小缺陷 AP 由 {early.target_small_defect_ap:.2%} 到 {last.target_small_defect_ap:.2%}。")
    alternatives=[]
    for _,curve in frame.groupby(["source","seed"]):
        metric=(curve.source_val_image_auroc+curve.source_val_pixel_auroc)/2
        eligible=curve[metric>=metric[curve.step==0].iloc[0]]
        alternatives.append(eligible.sort_values(["source_val_pixel_ap","step"],ascending=[False,True]).iloc[0])
    alternate=pd.DataFrame(alternatives)
    parts += ["## 此前提出的选模规则能否迁移",
              f"在源验证双 AUROC 均值达到初始值的 checkpoint 中，改选像素 AP 最高者，六类目标像素 AP 从 {selected.target_pixel_ap.mean():.2%} 降至 {alternate.target_pixel_ap.mean():.2%}。B 折种子 102 和 103 改选第 30 步，另外四次拟合选中相同权重。这次同基准回顾不支持采用该规则。",
              "从第 60 步到第 180 步，两折平均图级 AUROC 有所回落，但目标像素 AP 上升。存在指标权衡和种子波动，没有观察到各指标同步、持续的后期退化。留出折曲线仅用来诊断，不能据此追选第 180 步。"]
    parts += ["## 数据文件",
              "[全部 30 个 checkpoint，逐折逐种子与分项损失](D8_all_checkpoints.csv) · [完整 1,080 次更新](training_updates.csv) · [270 条逐产品逐参考种子目标结果](target_by_category_reference.csv)",
              "第 0 步权重等于冻结基线，原先入选的权重复用正式评估记录，其余权重重新前向测试。逐产品表的 origin 标记来源。完整库与每折读分比例沿用正式实验。"]
    pilot=pd.read_csv(OUT/"source_tile_pilot/per_category.csv")
    results=pilot.groupby("mode",as_index=False).mean(numeric_only=True)
    parts+=["## 小缺陷局部定位的源验证小试",
            "先固定原 D8 的源验证入选权重和参考图。试验用训练种子 101、参考种子 42，A 训练的入选步数为 0，B 训练的入选步数为 180。两个设置逐图共用 192 张源验证图。以下指标为六类宏平均。",
            table(results,[("mode","设置","s"),("image_auroc","图级 AUROC",".2%"),("pixel_auroc","像素 AUROC",".2%"),
                           ("pixel_ap","像素 AP",".2%"),("small_defect_ap","小缺陷 AP",".2%"),("aupro","AUPRO",".2%")]),
            "base 为 448 整图。local 从原始 RGB 直接缩放到 784×784，反射填充 28 像素，按每轴 0、392 四切片。每张 448×448 输入保留中央 28×28 个 token，共同拼成 56×56。正常参考视图同步裁切并采用同一 D8 编码器。拼图后映射原版全图前景，沿用一次双线性插值到 448 与 σ=4 平滑。图级读分比例维持原折设置。",
            "小缺陷指真值面积大于 0 且至多占全图 1%。在每张符合条件的图上算像素 AP，然后按类平均。源验证已有 99 张此类图。使用真值覆盖率模拟两种网格的诊断只反映离散化损失，实际 DINO 推理从 RGB 产生图块特征。",
            "[局部定位逐类结果](source_tile_pilot/per_category.csv) · [真值网格诊断明细](source_small_defect_grid.csv) · [配对热图示例](source_tile_pilot/paired_examples.png) · [切片方法与跨折验证设计](../../../experiments/cross_category_study/SMALL_DEFECT_LOCALIZATION.md)"]
    note=OUT/"D8_checkpoint_report.md"
    pending=note.with_suffix(".pending")
    pending.write_text("\n\n".join(parts)+"\n",encoding="utf-8")
    os.replace(pending,note)
    (OUT/"REPORT_COMPLETE.json").write_text(json.dumps({"fits":6,"checkpoints":30,"rows":270}),encoding="utf-8")


if __name__=="__main__":
    try:
        report()
    except Exception:
        (OUT/"REPORT_ERROR.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
