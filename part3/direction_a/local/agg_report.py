"""Turn agg_simple outputs into the markdown summary table."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STATS_ORDER = None


def macro(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    per_seed = frame.groupby(["space", "stat", "seed"])[columns].mean().reset_index()
    out = per_seed.groupby(["space", "stat"])[columns].agg(["mean", "std"]).reset_index()
    out.columns = ["space", "stat"] + [f"{c}_{s}" for c in columns for s in ("mean", "std")]
    return out


def main() -> None:
    image = pd.read_csv(HERE / "agg_simple_image.csv")
    boot = pd.read_csv(HERE / "agg_simple_boot.csv")
    published = pd.read_csv(HERE / "dino_layer12.csv")
    meta = json.loads((HERE / "agg_simple_meta.json").read_text(encoding="utf-8"))
    bins = [c for c in image.columns if c.startswith("rec_")]

    lines = ["# Simple-threshold aggregation comparison, run log", ""]
    lines.append(f"Rows: {meta['rows']}  categories: {len(meta['categories'])}  seeds: {meta['seeds']}  "
                 f"shots: {meta['shots']}  runtime: {meta['seconds']} s  bootstrap reps: {meta['boot_reps']}")
    lines.append("")

    # gate 1: reproduce the published DINO row
    ours = image[(image.space == "m448") & (image.stat == "topk1%")][
        ["category", "seed", "shot", "auroc", "ap", "tau"]]
    merged = ours.merge(published[["category", "seed", "shot", "image_auroc", "image_ap", "image_threshold"]],
                        on=["category", "seed", "shot"], how="inner")
    d_auc = (merged.auroc - merged.image_auroc).abs()
    d_ap = (merged.ap - merged.image_ap).abs()
    d_tau = (merged.tau - merged.image_threshold).abs()
    lines.append("## Gate")
    lines.append("")
    lines.append("| gate | rule | result |")
    lines.append("| --- | --- | --- |")
    lines.append(f"| anchor: m448:topk1% vs published dino_layer12.csv | 1e-4 | "
                 f"{'PASS' if d_auc.max() <= 1e-4 else 'FAIL'}, n={len(merged)}, "
                 f"max dAUROC {d_auc.max():.2e}, max dAP {d_ap.max():.2e}, max dTau {d_tau.max():.2e} |")
    lines.append(f"| native: p32 top-10 mean vs npz native | 1e-5 | "
                 f"{'PASS' if meta['native_gate_max_abs'] <= 1e-5 else 'FAIL'}, "
                 f"max abs {meta['native_gate_max_abs']:.2e} |")
    lines.append("")

    for shot in (1, 8):
        if shot not in set(image.shot):
            continue
        frame = image[image.shot == shot]
        table = macro(frame, ["auroc", "ap", "recall", "fpr"])
        delta = boot[boot.shot == shot].groupby(["space", "stat"]).agg(
            d=("d_auroc", "mean"), lo=("ci_lo", "mean"), hi=("ci_hi", "mean"),
            agree=("d_auroc", lambda s: int((s > 0).sum()))).reset_index()
        table = table.merge(delta, on=["space", "stat"], how="left")
        table = table.sort_values("auroc_mean", ascending=False)
        lines.append(f"## k={shot}: macro over six categories and three seeds")
        lines.append("")
        lines.append("| space | stat | AUROC | AP | recall@T1 | FPR@T1 | dAUROC vs topk1% | CI | seeds>0 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, row in table.iterrows():
            lines.append(f"| {row.space} | {row.stat} | {row.auroc_mean:.4f} | {row.ap_mean:.4f} | "
                         f"{row.recall_mean:.4f} | {row.fpr_mean:.4f} | {row.d:+.4f} | "
                         f"[{row.lo:+.4f}, {row.hi:+.4f}] | {int(row.agree)}/3 |")
        lines.append("")

    lines.append("## Soft edge (geo) against its hard twin (topk) at the same mass")
    lines.append("")
    lines.append("| mass | k | space | geo AUROC | topk AUROC | geo-topk |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for shot in (1, 8):
        for mass in ("0.03%", "0.1%", "0.3%", "1%", "3%", "10%"):
            for space in ("m448", "p32"):
                a = image[(image.shot == shot) & (image.space == space) & (image.stat == f"geo{mass}")].auroc.mean()
                b = image[(image.shot == shot) & (image.space == space) & (image.stat == f"topk{mass}")].auroc.mean()
                if pd.isna(a) or pd.isna(b):
                    continue
                lines.append(f"| {mass} | {shot} | {space} | {a:.4f} | {b:.4f} | {a - b:+.4f} |")
    lines.append("")

    lines.append("## Recall by annotated defect area, k=1")
    lines.append("")
    header = "| space | stat | " + " | ".join(b.replace("rec_", "") for b in bins) + " |"
    lines.append(header)
    lines.append("| --- | --- | " + " | ".join("---" for _ in bins) + " |")
    focus = image[(image.shot == 1)]
    ranking = focus.groupby(["space", "stat"]).auroc.mean().sort_values(ascending=False)
    keep = list(ranking.index[:8])
    if ("m448", "topk1%") not in keep:
        keep.append(("m448", "topk1%"))
    for space, stat in keep:
        subset = focus[(focus.space == space) & (focus.stat == stat)]
        cells = [f"{subset[b].mean():.3f}" for b in bins]
        lines.append(f"| {space} | {stat} | " + " | ".join(cells) + " |")
    counts = focus[(focus.space == "m448") & (focus.stat == "topk1%")][[f"n_{b.replace('rec_', '')}" for b in bins]].mean()
    lines.append("| | **n images** | " + " | ".join(f"{v:.0f}" for v in counts.values) + " |")
    lines.append("")

    lines.append("## Per-category tail curve (m448, top-q mean): descriptive only")
    lines.append("")
    lines.append("The argmax column is chosen on test AUROC and is therefore a measurement of what the")
    lines.append("released constant costs, not a proposed per-category rule.")
    lines.append("")
    masses = ["0.03%", "0.1%", "0.3%", "1%", "3%", "10%"]
    for shot in (1, 8):
        frame = image[(image.space == "m448") & (image.shot == shot)]
        if frame.empty:
            continue
        lines.append(f"| k={shot} | " + " | ".join(masses) + " | argmax |")
        lines.append("| --- | " + " | ".join("---" for _ in masses) + " | --- |")
        for category in sorted(frame.category.unique()):
            values = [frame[(frame.category == category) & (frame.stat == f"topk{m}")].auroc.mean() for m in masses]
            best = masses[int(pd.Series(values).to_numpy().argmax())]
            lines.append(f"| {category} | " + " | ".join(f"{v:.4f}" for v in values) + f" | {best} |")
        lines.append("")

    lines.append("## Acceptance rule of the plan, applied at the operating point")
    lines.append("")
    lines.append("| k | space | stat | <0.2% recall gain | overall recall | FPR change | pass |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    small = bins[0]
    for shot in (1, 8):
        for space, stat in (("m448", "pct99.9"), ("m448", "topk0.3%"), ("m448", "geo0.3%")):
            a = image[(image.space == space) & (image.stat == stat) & (image.shot == shot)]
            b = image[(image.space == space) & (image.stat == "topk1%") & (image.shot == shot)]
            if a.empty or b.empty:
                continue
            d_small = a[small].mean() - b[small].mean()
            d_rec = a.recall.mean() - b.recall.mean()
            d_fpr = a.fpr.mean() - b.fpr.mean()
            ok = (d_small >= 0.02) and (d_rec >= -0.01) and (d_fpr <= 0.005)
            lines.append(f"| {shot} | {space} | {stat} | {d_small:+.3f} | {d_rec:+.3f} | {d_fpr:+.3f} | "
                         f"{'PASS' if ok else 'fail'} |")
    lines.append("")

    locv = HERE / "agg_locv.csv"
    if locv.exists():
        frame = pd.read_csv(locv)
        lines.append("## Can the width be chosen without the evaluated category?")
        lines.append("")
        lines.append("Leave-one-category-out: for each held-out category the mass is chosen on the other")
        lines.append("five, then applied to the held-out one. The gain below is therefore out of fold.")
        lines.append("")
        lines.append("| k | criterion | base | out-of-fold | gain | per-category oracle | folds that chose 0.3% |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for shot in sorted(frame.shot.unique()):
            part = frame[frame.shot == shot]
            for criterion in ("mean", "maximin", "recall"):
                summary_row = part[(part.criterion == criterion) & (part.held_out == "MACRO")]
                if summary_row.empty:
                    continue
                row = summary_row.iloc[0]
                folds = part[(part.criterion == criterion) & (part.held_out != "MACRO")]
                share = float(folds.chosen.str.contains("0.3%").mean())
                lines.append(f"| {shot} | {criterion} | {row.auroc_base:.4f} | {row.auroc:.4f} | "
                             f"{row.gain:+.4f} | {row.oracle_gain:+.4f} | {share*6:.0f}/6 |")
        lines.append("")

    continuous = HERE / "agg_locv_continuous.csv"
    if continuous.exists():
        frame = pd.read_csv(continuous)
        pooled = frame[frame.objective == "pooled"]
        lines.append("## Estimating the tail mass continuously (no candidate grid)")
        lines.append("")
        lines.append("f* is the vertex of a quadratic fitted to the smoothed pooled-AUROC curve of the")
        lines.append(
            "five training categories (each rank-standardised inside itself), located on a 240-point")
        lines.append("log grid and refined by interpolation; the interval is a 100-rep image bootstrap.")
        lines.append("")
        lines.append("| k | pooled f* | cells | fold range | mean CI width | out-of-fold gain | folds positive |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for shot in sorted(pooled.shot.unique()):
            part = pooled[pooled.shot == shot]
            lines.append(f"| {shot} | {part.f_star.mean()*100:.3f}% | {part.cells.mean():.2f} | "
                         f"[{part.f_star.min()*100:.3f}, {part.f_star.max()*100:.3f}] | "
                         f"{(part.boot_hi - part.boot_lo).mean()*100:.3f} | {part.gain.mean():+.4f} | "
                         f"{int((part.gain > 0).sum())}/6 |")
        lines.append("")
        lines.append("| held out | k=1 | k=2 | k=4 | k=8 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for held in sorted(pooled.held_out.unique()):
            values = [pooled[(pooled.held_out == held) & (pooled.shot == shot)].f_star.mean() * 100
                      for shot in sorted(pooled.shot.unique())]
            lines.append(f"| {held} | " + " | ".join(f"{v:.3f}%" for v in values) + " |")
        lines.append("")

    redundancy = HERE / "agg_redundancy.csv"
    if redundancy.exists():
        frame = pd.read_csv(redundancy)
        lines.append("## Redundancy")
        lines.append("")
        for space in ("m448", "p32"):
            sub = frame[frame.space == space]
            high = sub[sub.spearman_mean >= 0.99]
            lines.append(f"* {space}: {len(high)} of {len(sub)} pairs have Spearman >= 0.99; "
                         f"median {sub.spearman_mean.median():.3f}.")
        lines.append("")

    (HERE / "agg_simple_run.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("write", HERE / "agg_simple_run.md")


if __name__ == "__main__":
    main()
