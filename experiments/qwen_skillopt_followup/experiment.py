"""Two bounded SkillOpt updates on a disjoint industrial-inspection challenge set."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen_native_tiles"))
import pilot
import optimize as first

OUT = HERE / "results"
OLD = pilot.OUT
pilot.OUT = OUT
DEV = pilot.CATS[:4]
SEED = pilot.SEED_SKILL


def freeze(path, value):
    if path.exists() and pilot.read(path) != value:
        raise ValueError(f"Frozen artifact changed: {path}")
    pilot.save(path, value)


def manifest():
    excluded = {pilot.digest((pilot.DATA / r["image"]).read_bytes())
                for r in pilot.read(OLD / "manifest.json")}
    seen = set(excluded)
    cases = []
    for cat in pilot.CATS:
        ordered = sorted((r for r in pilot.group(cat)["items"] if r["split"] == "test"),
                         key=lambda r: pilot.digest("skillopt-independent-v2/" + r["image"]))
        for bucket in ("normal", "small"):
            splits = (["train1","train2","selection","selection"] if cat in DEV else []) + ["test"] * 3
            for r in ordered:
                if bool(r["label"]) != (bucket == "small"):
                    continue
                area = int(pilot.mask(r).sum())
                if bucket == "small" and not 0 < area < 0.002 * 448**2:
                    continue
                sha = pilot.digest((pilot.DATA / r["image"]).read_bytes())
                if sha in seen:
                    continue
                seen.add(sha)
                cases.append(dict(r, uid=cat+"_"+r["id"], category=cat, bucket=bucket,
                                  area=area, sha256=sha, split=splits.pop(0)))
                if not splits:
                    break
            if splits:
                raise RuntimeError("Insufficient unused samples")
    assert len(cases) == 68 and len(seen) == len(excluded) + 68
    freeze(OUT / "manifest.json", cases)
    return cases


def observe(rows, skill):
    pilot.collect(rows, ["tile"], skill)
    return [pilot.evaluate(r, "tile", skill) for r in rows]


def select_traces(items):
    # Interleave defect-containing and background tiles. Use a reproducible order within each.
    groups = [sorted([item for item in items if item["contains_defect"] == flag],
                     key=lambda r: pilot.digest(r["id"])) for flag in (True,False)]
    result = []
    while any(groups) and len(result) < 8:
        for g in groups:
            if g and len(result) < 8:
                result.append(g.pop(0))
    return result


def propose(step, rows, initial, history):
    from skillopt.gradient.reflect import run_error_analyst_minibatch, run_success_analyst_minibatch
    from skillopt.optimizer.clip import rank_and_select
    from skillopt.optimizer.skill import apply_patch_with_report
    from skillopt.model.openai_compatible_backend import tracker
    path = OUT / f"step{step}_reflection.json"
    if path.exists():
        rec = pilot.read(path)
        assert rec["starting_skill"] == initial and rec["history"] == history
        return rec["candidate"]
    predictions = observe(rows, initial)
    directory = OUT / f"step{step}_trajectories" / "predictions"
    success, failure = [], []
    for r, item in zip(rows, predictions):
        for q in range(4):
            y,x = q//2*4, q%2*4
            gt = [s[x:x+4] for s in item["truth"][y:y+4]]
            pred = [s[x:x+4] for s in item["grid"][y:y+4]]
            uid = r["uid"] + f"_q{q}"
            trace = dict(id=uid, task_description="Label 16 cells D/N/U from the visible evidence.",
                         task_type=r["category"], target_system_prompt=initial, n_turns=1,
                         contains_defect=any("D" in s for s in gt))
            pilot.save(directory / uid / "conversation.json", [
                dict(role="user", content=pilot.TASK.format(category=r["category"])),
                dict(role="assistant", content=json.dumps(dict(grid=pred,evidence=item["evidence"][q]))),
                dict(role="system", content="Verified four reference rows: " + " ".join(gt))])
            (success if gt == pred else failure).append(trace)
    pool = []
    analyses = {}
    for name,items,analyst in [("success",success,run_success_analyst_minibatch),
                                ("failure",failure,run_error_analyst_minibatch)]:
        batch = select_traces(items)
        if not batch:
            continue
        result = analyst(initial,batch,str(directory),edit_budget=1,step_buffer_context=history)
        if result is None:
            raise RuntimeError("Optimizer did not return a valid response for " + name)
        analyses[name] = dict(ids=[r["id"] for r in batch], result=result)
        pool.extend(result["patch"]["edits"])
    chosen = rank_and_select(initial,dict(edits=pool,reasoning="Independent success and error analysts"),1)
    candidate, edits = apply_patch_with_report(initial,chosen)
    candidate = candidate.strip()
    pilot.save(path, dict(starting_skill=initial,history=history,analyses=analyses,ranked=chosen,
                          applied=edits,candidate=candidate,usage_snapshot=tracker.summary()))
    return candidate


def average(items):
    return float(np.mean([r["soft"] for r in items]))


def train(cases):
    first.configure()
    from skillopt.evaluation.gate import evaluate_gate
    val = [r for r in cases if r["split"]=="selection"]
    current = SEED
    records = []
    baseline = observe(val, current)
    score = average(baseline)
    for step in (1,2):
        history = json.dumps([{k:r[k] for k in ("candidate","action","starting_score","candidate_score")}
                              for r in records])
        candidate = propose(step,[r for r in cases if r["split"]==f"train{step}"],current,history)
        tested = observe(val,candidate)
        candidate_score = average(tested)
        gate = evaluate_gate(candidate,0,current,score,current,score,step-1,step,
                             cand_soft=candidate_score,metric="soft")
        records.append(dict(step=step,starting_score=score,candidate_score=candidate_score,
                            candidate=candidate,action=gate.action,per_image=tested))
        print(f"Step {step}: {gate.action}, {score:.5f} -> {candidate_score:.5f}", flush=True)
        current,score = gate.current_skill,gate.current_score
        pilot.save(OUT / f"step{step}_gate.json",records[-1])
    freeze(OUT/"selection.json",dict(initial=average(baseline),steps=records,selected=current,
                                     base_per_image=baseline))
    (OUT/"best_skill.md").write_text(current+"\n",encoding="utf8")


def oracle(rows):
    # Upper bound on recall for any D/N/U strategy with frozen eligibility and original map.
    totals = dict(truth=0,base_tp=0,eligible_missed=0)
    for r in rows:
        gt = pilot.mask(r)
        f = np.load(pilot.ROOT/r["dino_map"])
        lo,tau,hi = pilot.group(r["category"])["pixel_thresholds"]
        totals["truth"] += int(gt.sum())
        totals["base_tp"] += int((gt & (f>tau)).sum())
        totals["eligible_missed"] += int((gt & (f>=lo) & (f<=hi) & (f<=tau)).sum())
    return totals


def test(cases):
    plan = pilot.read(OUT/"selection.json")
    rows = [r for r in cases if r["split"]=="test"]
    selected = plan["selected"]
    compare = selected if selected!=SEED else plan["steps"][-1]["candidate"]
    a = observe(rows,SEED)
    b = observe(rows,compare) if compare!=SEED else a
    paired = np.array([y["soft"]-x["soft"] for x,y in zip(a,b)])
    rng = np.random.default_rng(42)
    # Resample paired original images within each product and image stratum.
    strata = [[i for i,r in enumerate(rows) if r["category"]==cat and r["bucket"]==z]
              for cat in pilot.CATS for z in ("normal","small")]
    draws = np.concatenate([rng.choice(ids,(10000,len(ids)),replace=True) for ids in strata],axis=1)
    summaries = {}
    for label,items in (("seed",a),("comparison",b)):
        summaries[label] = pilot.summarize(items)
        summaries[label]["normal_score"] = average([r for r in items if r["bucket"]=="normal"])
        summaries[label]["small_score"] = average([r for r in items if r["bucket"]=="small"])
    pilot.save(OUT/"test.json",dict(comparison_role="selected" if selected!=SEED else "shadow_last",
        summaries=summaries,paired_difference=float(paired.mean()),
        paired_bootstrap_95=np.quantile(paired[draws].mean(axis=1),[.025,.975]).tolist(),
        oracle=oracle(rows),dino=pilot.summarize([pilot.evaluate(r,"dino","") for r in rows]),
        images=dict(seed=a,comparison=b)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","offline","run"])
    args=parser.parse_args()
    cases=manifest()
    if args.action=="offline":
        rows=[r for r in cases if r["split"]=="test"]
        freeze(OUT/"offline_bounds.json",dict(oracle=oracle(rows),
               dino=pilot.summarize([pilot.evaluate(r,"dino","") for r in rows]),
               archive_window=pilot.summarize([pilot.evaluate(r,"prior_one_window","") for r in rows])))
    if args.action=="run":
        train(cases)
        test(cases)
