"""One official SkillOpt reflection, bounded update and held-out validation gate."""
import os
import numpy as np

from pilot import OUT, URL, SEED_SKILL, TASK, collect, digest, evaluate, key, read, save

VERSION="1729976294d07511131d391063da5fce22353d60"
OPTIMIZER="qwen-plus"

def configure():
    os.environ.update(OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL=URL.removesuffix("/chat/completions"),
                      OPTIMIZER_OPENAI_COMPATIBLE_API_KEY=key(),
                      OPTIMIZER_OPENAI_COMPATIBLE_MODEL=OPTIMIZER,
                      OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS="2500",
                      OPTIMIZER_OPENAI_COMPATIBLE_TEMPERATURE="0")
    endpoint=URL.split("/")[2].split(":")[0]
    os.environ["NO_PROXY"]=",".join(filter(None,[os.environ.get("NO_PROXY",""),endpoint]))
    from skillopt.model import set_optimizer_backend
    set_optimizer_backend("openai_compatible")

def reflect(train):
    from skillopt.gradient.reflect import run_error_analyst_minibatch
    from skillopt.optimizer.skill import apply_patch_with_report
    from skillopt.model.openai_compatible_backend import tracker
    reflection=OUT/"reflection.json"
    pred_dir=OUT/"training_trajectories"/"predictions"
    failures=[]
    for row in train:
        item=evaluate(row,"tile",SEED_SKILL)
        case=item["uid"]
        save(pred_dir/case/"conversation.json",[
            {"role":"user","content":TASK.format(category=row["category"])},
            {"role":"assistant","content":str(dict(grid=item["grid"],quadrant_evidence=item["evidence"]))},
            {"role":"system","content":"Verified reference grid (D=overlaps annotated defect). "+str(item["truth"])},
        ])
        if item["soft"]<1:
            failures.append(dict(id=case,task_description="Localize defects in a fixed 8x8 field, from four 4x4 views.",
                task_type="industrial visual inspection",n_turns=4,target_system_prompt=SEED_SKILL,
                fail_reason=f"Localization score {item['soft']:.4f}, grid counts {item['cells']}, U={item['uncertain']}."))
    if reflection.exists():
        rec=read(reflection)
        if rec["failures"]!=[f["id"] for f in failures] or rec["seed"]!=digest(SEED_SKILL):
            raise ValueError("Reflection identity mismatch")
    else:
        if not failures:raise ValueError("Training set contains no failed cases to reflect on")
        result=run_error_analyst_minibatch(SEED_SKILL,failures,str(pred_dir),edit_budget=1)
        if result is None:raise RuntimeError("Official SkillOpt analyst did not return a valid patch")
        rec=dict(upstream_commit=VERSION,optimizer=OPTIMIZER,failures=[f["id"] for f in failures],
                 seed=digest(SEED_SKILL),result=result,optimizer_usage=tracker.summary())
        save(reflection,rec)
    candidate,applied=apply_patch_with_report(SEED_SKILL,rec["result"]["patch"])
    candidate=candidate.strip()
    save(OUT/"edit_applied.json",applied)
    (OUT/"candidate_skill.md").write_text(candidate+"\n",encoding="utf8")
    return candidate

def main():
    configure()
    from skillopt.evaluation.gate import evaluate_gate
    cases=read(OUT/"manifest.json")
    train=[r for r in cases if r["split"]=="train"]
    val=[r for r in cases if r["split"]=="selection"]
    collect(train,["tile"],SEED_SKILL)
    candidate=reflect(train)
    print("Official reflection and patch complete; evaluating frozen selection split",flush=True)
    collect(val,["tile"],SEED_SKILL)
    if candidate!=SEED_SKILL:collect(val,["tile"],candidate)
    base=[evaluate(r,"tile",SEED_SKILL)["soft"] for r in val]
    cand=[evaluate(r,"tile",candidate)["soft"] for r in val]
    b=float(np.mean(base))
    c=float(np.mean(cand))
    gate=evaluate_gate(candidate,0,SEED_SKILL,b,SEED_SKILL,b,0,1,cand_soft=c,metric="soft")
    save(OUT/"gate.json",dict(action=gate.action,base=b,candidate=c,uid=[r["uid"] for r in val],
        base_scores=base,candidate_scores=cand,selected_sha256=digest(gate.best_skill),criterion="strictly higher mean per-image score"))
    (OUT/"best_skill.md").write_text(gate.best_skill+"\n",encoding="utf8")
    print(gate.action,b,c,flush=True)

if __name__=="__main__":
    main()

