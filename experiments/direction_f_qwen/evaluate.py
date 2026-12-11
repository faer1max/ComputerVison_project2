"""Paired evaluation. Evaluation masks and labels are used only after queue selection."""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from prepare import CELL, CROP, DATA, OUT, ROOT, SIZE, groups, heatmap, quant, save
from review import parse, request_data

sys.path.insert(0, str(ROOT / "experiments/qwen_spatial_bank"))
from metric_eval import _annotations, _pixel_metrics


def divide(num, den):
    return float(num/den) if den else None


def image_metrics(scores, labels, threshold):
    pred = scores > threshold
    fp = int(np.sum(pred & ~labels))
    fn = int(np.sum(~pred & labels))
    fpr, recall, _ = roc_curve(labels, scores, drop_intermediate=False)
    return dict(fp=fp, fn=fn, fpr=divide(fp, sum(~labels)), fnr=divide(fn, sum(labels)),
                risk=float(np.mean(pred != labels)), threshold=threshold,
                auroc=float(roc_auc_score(labels, scores)), ap=float(average_precision_score(labels,scores)),
                # Descriptive test ROC operating envelope; no deployment threshold is fitted to it.
                fnr_at_test_fpr_le_05=float(1-recall[fpr <= .05].max()))


def reviewed_score(score, decision, limits):
    # Preserve the within-group baseline order. Only routed scores can change.
    lo, tau, hi = limits
    pos = np.clip((score-lo)/(hi-lo), 0, 1)
    if decision == "defect":
        return max(np.nextafter(tau, hi), tau + (hi-tau)*pos)
    if decision == "normal":
        return lo + (tau-lo)*pos
    return score


def revise_field(field, row, grid, thresholds):
    lo, tau, hi = thresholds
    x, y = row["x"], row["y"]
    crop = field[y:y+CROP, x:x+CROP]
    cells = np.array([list(line) for line in grid]).repeat(CELL, axis=0).repeat(CELL, axis=1)
    eligible = (crop >= lo) & (crop <= hi)
    up = eligible & (cells == "D") & (crop <= tau)
    down = eligible & (cells == "N") & (crop > tau)
    crop[up] = np.nextafter(np.float32(tau), np.float32(np.inf))
    crop[down] = np.float32(tau)
    return int(eligible.sum()), int((eligible & (cells=="U")).sum())


def load_answers(directory, group, baseline_only):
    if baseline_only:
        return {}
    answers = {}
    for row in group["items"]:
        if not (row["review_image"] or row["review_pixel"]):
            continue
        path = directory / "reviews" / (row["id"] + ".json")
        record = json.loads(path.read_text(encoding="utf8"))
        identity, _ = request_data(group,row)
        if record["identity"] != identity:
            raise ValueError(f"Stale reply: {path}")
        record["result"] = parse(record["raw"], row["review_image"])
        answers[row["id"]] = record
    return answers


def pixel_evaluation(directory, group, rows, answers, revised):
    lo, tau, hi = group["pixel_thresholds"]
    annotations = _annotations(tuple(DATA / r["mask"] if r["label"] else None for r in rows))
    total = SIZE * SIZE * len(rows)
    positives = sum(item[2] for item in annotations)
    background = np.empty(total - positives, dtype=np.float32)
    regions, offset = [], 0
    fp = fn = corrected = harmed = eligible = ambiguous = gray_total = 0
    abstain_defects = abstain_fp = abstain_fn = 0
    for row, (flat_mask, components, _) in zip(rows, annotations):
        f = heatmap(row["dino_map"])
        mask = np.zeros(f.shape, dtype=bool) if flat_mask is None else flat_mask.reshape(f.shape)
        original = f > tau
        gray_total += int(np.sum((f >= lo) & (f <= hi)))
        if row["review_pixel"]:
            x, y = row["x"], row["y"]
            sl = np.s_[y:y+CROP, x:x+CROP]
            band = (f[sl] >= lo) & (f[sl] <= hi)
            hold = band
            if revised:
                grid = answers[row["id"]]["result"]["grid"]
                held, unsure = revise_field(f,row,grid,group["pixel_thresholds"])
                uncertain_cells = np.array([list(line) for line in grid]) == "U"
                hold = band & uncertain_cells.repeat(CELL,axis=0).repeat(CELL,axis=1)
                ambiguous += unsure
                changed = original != (f > tau)
                if changed.any():
                    indices = np.flatnonzero(changed)
                    target = directory / "pixel_edits"
                    target.mkdir(exist_ok=True)
                    np.savez_compressed(target / (row["id"]+".npz"), indices=indices,
                                        values=f.ravel()[indices], source_map=row["dino_map"])
            else:
                held = int(band.sum())
            eligible += held
            abstain_defects += int(np.sum(mask[sl] & hold))
            abstain_fp += int(np.sum(original[sl] & ~mask[sl] & hold))
            abstain_fn += int(np.sum(~original[sl] & mask[sl] & hold))
        pred = f > tau
        corrected += int(np.sum((original != mask) & (pred == mask)))
        harmed += int(np.sum((original == mask) & (pred != mask)))
        fp += int(np.sum(pred & ~mask))
        fn += int(np.sum(~pred & mask))
        neg = f[~mask]
        background[offset:offset+neg.size] = neg
        offset += neg.size
        regions.extend(f.ravel()[idx] for idx in components)
    held = ambiguous if revised else eligible
    tp = positives-fn
    return dict(**_pixel_metrics(background,regions), pixel_fpr=fp/(total-positives),
                pixel_fnr=fn/positives, dice=2*tp/(2*tp+fp+fn), iou=tp/(tp+fp+fn),
                pixel_corrected=corrected, pixel_harmed=harmed, gray_pixels=gray_total,
                eligible_pixels=eligible, held_pixels=held, pixel_coverage=1-held/total,
                accepted_pixel_risk=(fp+fn-abstain_fp-abstain_fn)/(total-held),
                held_defect_pixels=abstain_defects)


def evaluate(directory, baseline_only):
    group = json.loads((directory/"queue.json").read_text(encoding="utf8"))
    answers = load_answers(directory,group,baseline_only)
    records = []
    for row in group["items"]:
        ans = answers.get(row["id"],{}).get("result",{})
        decision = ans.get("decision") if row["review_image"] else None
        records.append(dict(id=row["id"], image=row["image"], split=row["split"], label=row["label"],
                            base=row["base"], score=row["score"], review_image=row["review_image"],
                            review_pixel=row["review_pixel"], decision=decision,
                            final_score=reviewed_score(row["score"],decision,group["image_thresholds"]),
                            held=row["review_image"] and decision in (None,"uncertain")))
    df = pd.DataFrame(records)
    test, val = df[df.split=="test"], df[df.split=="validation"]
    y = test.label.to_numpy(bool)
    base, score = test.score.to_numpy(), test.final_score.to_numpy()
    tau = group["image_thresholds"][1]
    label = "offline" if baseline_only else "reviewed"
    df.to_csv(directory/(label+"_images.csv"),index=False)
    risk = []
    for qlo,qhi in [(None,None),(.94,.96),(.925,.97),(.90,.975),(.85,.99),(.8,1.)]:
        low, high = (quant(val.score,[qlo,qhi]) if qlo is not None else (tau,tau))
        held = ((base >= low) & (base <= high)) if qlo is not None else np.zeros(len(y),bool)
        keep = ~held
        risk.append(dict(qlo=qlo,qhi=qhi,coverage=float(keep.mean()),
                         risk=divide(sum((base[keep]>tau) != y[keep]),sum(keep)), held=int(held.sum())))
    pd.DataFrame(risk).to_csv(directory/"risk_coverage.csv",index=False)
    keep = ~test.held.to_numpy(bool)
    pred = score > tau
    # Report forced binary fallback *as well as* the policy that keeps unresolved cases open.
    base_metrics = image_metrics(base,y,tau)
    calibrated_tau = float(quant(val.final_score,.95))
    image = dict(base=base_metrics, direct_review=image_metrics(score,y,tau),
                 validation_calibrated=image_metrics(score,y,calibrated_tau),
                 retained_coverage=float(keep.mean()),retained_risk=divide(sum(pred[keep]!=y[keep]),sum(keep)),
                 held=int((~keep).sum()), corrected=int(sum(((base>tau)!=y)&(pred==y))),
                 harmed=int(sum(((base>tau)==y)&(pred!=y))))
    pixel = pixel_evaluation(directory,group,[r for r in group["items"] if r["split"]=="test"],
                             answers,not baseline_only)
    usage = [r for r in answers.values()]
    result = dict(category=group["category"],seed=group["seed"],test_images=len(test),
                  image=image,pixel=pixel, successful_reviews=len(usage),
                  successful_response_tokens=sum((r.get("usage") or {}).get("total_tokens",0) for r in usage),
                  successful_response_seconds=sum(r["seconds"] for r in usage))
    save(directory/(label+"_metrics.json"),result)
    print(directory.name,label,round(pixel["dice"],4),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only",action="store_true")
    baseline_only=parser.parse_args().baseline_only
    results=[evaluate(path,baseline_only) for path in groups()]
    pd.json_normalize(results).to_csv(OUT/("offline.csv" if baseline_only else "reviewed.csv"),index=False)
