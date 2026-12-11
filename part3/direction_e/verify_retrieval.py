"""Reconcile Direction E archived tables. Uses Python's standard library; never runs inference.
Usage: python -B verify_retrieval.py PROJECT_ROOT [OUTPUT_DIRECTORY]
"""
import csv
import hashlib
import shutil
import sys
import tempfile
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1]).resolve()
if len(sys.argv) > 2:
    out = Path(sys.argv[2]).resolve()
else:
    # The default must be outside the project tree (checked below); a temp dir keeps
    # the documented one-argument form usable without writing into the repository.
    out = Path(tempfile.mkdtemp(prefix="visa-retrieval-audit-"))
if out == root or root in out.parents:
    raise SystemExit("Output must be outside the research project")
out.mkdir(exist_ok=True, parents=True)
direction = Path("part3/direction_e")
names = ["sweep_per_category", "sweep_macro", "sweep_memory_time", "ann_macro", "fused_macro"]
tables = {}
evidence = {}
ledger = []
index = []
row_ids = {}
units = {"n_categories":"count", "ms_per_image":"ms/image (retrieval)", "bytes_per_vec":"B/vector",
         "x_compress_vs_fp16":"ratio"}
unit0 = lambda field: units.get(field,"MiB" if field.endswith("MiB") else "fraction")
def copy_source(rel):
    src = root / rel
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    dest = out / "snapshots" / rel.name
    dest.parent.mkdir(exist_ok=True)
    shutil.copyfile(src,dest)
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == sha
    index.append(dict(source_path=rel.as_posix(),sha256=sha,bytes=src.stat().st_size,
                      snapshot=dest.relative_to(out).as_posix()))
    return sha
def write(name, rows):
    with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

for name in names:
    rel=direction/(name+".csv")
    sha=copy_source(rel)
    with (root/rel).open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    tables[name]=rows
    for lineno,r in enumerate(rows,2):
        q=(r["shot"],r["variant"],r.get("category","macro"))
        assert (name,*q) not in row_ids
        row_ids[name,*q]=lineno
        for field,raw in r.items():
            if field in {"shot","variant","category"}: continue
            id_=f"{name}:{lineno}:{field}"
            evidence[name,*q,field]=id_
            ledger.append(dict(key=id_,experiment=name,shot=q[0],variant=q[1],category=q[2],
                               seed_protocol="42 (RESULTS.md)",metric=field,value=raw,unit=unit0(field),
                               source_path=rel.as_posix(),source_locator=f"L{lineno}/{field}",source_sha256=sha))
copy_source(direction/"RESULTS.md")
write("source_index.csv",index)
write("retrieval_cells.csv",ledger)

cats = {"candle","capsules","cashew","chewinggum","fryum","pipe_fryum"}
assert len(tables["sweep_per_category"]) == 192
by_group=defaultdict(list)
for r in tables["sweep_per_category"]:
    by_group[r["shot"],r["variant"]].append(r)
def check_combinations(name,n_variants):
    groups=defaultdict(set)
    for r in tables[name]:
        groups[r["shot"]].add(r["variant"])
    assert set(groups)=={"1","8"} and groups["1"]==groups["8"] and len(groups["1"])==n_variants
    assert len(tables[name])==2*n_variants
for name,n in [("sweep_macro",16),("sweep_memory_time",16),("ann_macro",9),("fused_macro",6)]:
    check_combinations(name,n)
tolerances={"ms_per_image":"0.0005","peak_MiB":"0.05","bank_MiB":"0.0005"}
checks=[]
for r in tables["sweep_macro"]:
    shot,v=r["shot"],r["variant"]
    items=by_group[shot,v]
    assert {i["category"] for i in items}==cats and len(items)==6
    for field in ["ms_per_image","peak_MiB","bank_MiB","image_auroc","image_ap","test_fpr","pixel_auroc","pixel_ap","aupro"]:
        vmean=mean(Decimal(i[field]) for i in items)
        saved=Decimal(r[field])
        tol=Decimal(tolerances.get(field,"0.00005"))
        passed=abs(vmean-saved)<=tol+Decimal("1e-22")
        assert passed,(shot,v,field,vmean,saved,tol)
        constituents="|".join(evidence["sweep_per_category",shot,v,i["category"],field] for i in items)
        checks.append(dict(shot=shot,variant=v,metric=field,six_categories_mean=vmean,archived_macro=saved,
                           rounding_tolerance=tol,pass_within_tolerance=passed,input_keys=constituents,
                           macro_key=evidence["sweep_macro",shot,v,"macro",field]))
write("category_crosscheck.csv",checks)

lookup={(r["experiment"],r["shot"],r["variant"],r["category"],r["metric"]):r for r in ledger}
def entry(table,variant,field,shot=8):
    return lookup[table,str(shot),variant,"macro",field]
derived=[]
def contrast(id_,a,b,mode,notes):
    old,new=Decimal(a["value"]),Decimal(b["value"])
    if mode=="absolute":
        result,unit=new-old,a["unit"]
    elif mode=="ratio":
        result,unit=new/old,"ratio"
    elif mode=="speedup":
        result,unit=old/new,"retrieval time ratio (baseline / candidate)"
    elif mode=="percent":
        result,unit=(new/old-1)*100,"% relative"
    derived.append(dict(claim=id_,metric=a["metric"],baseline=old,candidate=new,operation=mode,result=result,
                        unit=unit,source_key_baseline=a["key"],source_key_candidate=b["key"],interpretation=notes))
for table, variant in [("sweep_memory_time","kcenter"),("fused_macro","int4f"),("fused_macro","int1f")]:
    for f in ["resident_MiB","total_peak_MiB","ms_per_image","aupro","image_auroc"]:
        a=entry("sweep_memory_time","exact_fp16",f)
        b=entry(table,variant,f)
        mode="absolute" if f in {"aupro","image_auroc"} else "percent"
        contrast(variant+"_"+f,a,b,mode,"GPU retrieval implementation, 8-shot seed 42")
contrast("kcenter_speed",entry("sweep_memory_time","exact_fp16","ms_per_image"),
         entry("sweep_memory_time","kcenter","ms_per_image"),"speedup","kernel only")
contrast("HNSW_versus_CPU_flat_index",entry("ann_macro","flat","index_MiB"),
         entry("ann_macro","hnsw_ef128","index_MiB"),"percent","both CPU serialized/index sizes as archived")
contrast("HNSW_versus_GPU_fp16_storage",entry("sweep_memory_time","exact_fp16","resident_MiB"),
         entry("ann_macro","hnsw_ef128","index_MiB"),"percent","CPU index versus GPU bank; distinct memory pools")
for v in ["hnsw_ef16","hnsw_ef128","ivfflat_np8","ivfpq12_np8","ivfpq48_np8"]:
    for f in ["image_auroc","pixel_auroc","aupro","test_fpr","ms_per_image"]:
        contrast(v+"_"+f,entry("sweep_macro","exact_fp16",f),entry("ann_macro",v,f),
                 "ratio" if f=="ms_per_image" else "absolute","CPU FAISS versus GPU fp16; rounded macro inputs")
write("selected_differences.csv",derived)
gpurows=[]
for name in ["sweep_memory_time","fused_macro"]:
    for r in tables[name]:
        if r["shot"]!="8": continue
        gpurows.append(dict(source=name,variant=r["variant"],ms_per_image=Decimal(r["ms_per_image"]),
                        total_peak_MiB=Decimal(r["total_peak_MiB"]),aupro=Decimal(r["aupro"]),
                        source_keys="|".join(entry(name,r["variant"],f)["key"] for f in ["ms_per_image","total_peak_MiB","aupro"])))
def improves(x,y):
    scores_x=(x["ms_per_image"],x["total_peak_MiB"],-x["aupro"])
    scores_y=(y["ms_per_image"],y["total_peak_MiB"],-y["aupro"])
    return all(a<=b for a,b in zip(scores_x,scores_y)) and any(a<b for a,b in zip(scores_x,scores_y))
pareto=[]
for target in gpurows:
    winners=[r["variant"] for r in gpurows if improves(r,target)]
    pareto.append(dict(**target,dominated_by="|".join(winners),nondominated=(not winners)))
write("gpu_pareto_8shot.csv",pareto)
print(f"{len(ledger)} source cells; {len(checks)} macro checks; {len(derived)} comparisons")
print("Nondominated: "+", ".join(r["variant"] for r in pareto if r["nondominated"]))

