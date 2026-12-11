"""Collect the explicitly submitted fold-B LoRA array without replacing local fits."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HPC = ROOT / "outputs/part3/clip_visual_hpc"
OUT = ROOT / "outputs/part3/clip_visual_frozen"
ACCESS = Path(__file__).with_name("hpc_access.py")
REMOTE = "clip_visual_20261210"
STEPS = (0, 30, 60, 120, 180)
STATES_BAD = {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
              "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def access(mode, *args):
    p = subprocess.run([sys.executable, str(ACCESS), mode, *args], cwd=ROOT,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       errors="replace", timeout=180)
    if p.returncode:
        raise RuntimeError(f"{mode} returned {p.returncode}: {p.stderr.strip()[-300:]}")
    return p.stdout.strip()


def accounting(job):
    result = access("ssh", f"/opt/slurm/bin/sacct -n -P -X -j {job} -o JobID%40,JobIDRaw%40,JobName%40,State%35")
    records = {}
    for line in result.splitlines():
        cols = [col.strip() for col in line.split("|")]
        if len(cols) < 4 or cols[2] != "cv-clip-B":
            continue
        match = re.fullmatch(job + r"_(101|102|103)", cols[0])
        if match:
            records[int(match[1])] = (cols[1], cols[3].split()[0].rstrip("+"))
    return records


def owned_job(job, seed):
    text = access("ssh", f"/opt/slurm/bin/scontrol show job -o {job}_{seed} 2>/dev/null || true")
    for line in text.splitlines():
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        if fields.get("JobName") != "cv-clip-B" or fields.get("ArrayJobId") != job:
            continue
        tasks = fields.get("ArrayTaskId", "").split("%")[0].split(",")
        if any(re.fullmatch(r"\d+(?:-\d+)?", t) and
               int(t.split("-")[0]) <= seed <= int(t.split("-")[-1]) for t in tasks):
            return fields
    return {}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(archive, staging, seed):
    files = {"HPC_COMPLETE.json", "hpc_provenance.json", "selection.json", "baseline_check.json"}
    for step in STEPS:
        files.update({f"checkpoint_{step:03}.pt", f"checkpoint_{step:03}.json"})
    dest = staging / str(seed)
    dest.mkdir()
    seen = set()
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            if member.isdir() and member.name.rstrip("/") == str(seed):
                continue
            prefix = f"{seed}/"
            name = member.name[len(prefix):]
            if (not member.name.startswith(prefix) or not member.isfile() or
                    name not in files or name in seen or not 0 < member.size < 16 * 1024**2):
                raise ValueError(f"Unexpected result tar member: {member.name!r}")
            with tar.extractfile(member) as src, (dest/name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
            seen.add(name)
    if seen != files:
        raise ValueError(f"Missing shard files: {files-seen}")
    return dest


def validate(dest, config, config_hash, bundle_hash, seed, job, rawid):
    import torch
    done = read(dest/"HPC_COMPLETE.json")
    provenance = read(dest/"hpc_provenance.json")
    if (done["provenance"] != provenance or
        any(provenance[k] != v for k,v in {
            "fold":"B", "seed":seed, "arm":"C4-4", "config_sha256":config_hash,
            "bundle_sha256":bundle_hash, "frozen_text_sha256":config["text_sha256"]}.items())):
        raise ValueError("Remote shard provenance differs from the local experiment")
    if not (provenance.get("slurm_array")==job and provenance.get("slurm_task")==str(seed)):
        if not (rawid and rawid.isdigit() and provenance.get("slurm_job")==rawid):
            raise ValueError("Could not tie remote fit to the submitted Slurm task")
    checks = read(dest/"baseline_check.json")
    categories = {"candle","cashew","chewinggum"}
    if set(checks) != categories or not all(0 <= x <= .003 for c in checks.values() for x in c.values()):
        raise ValueError("Part 2 parity check failed")
    selection = read(dest/"selection.json")
    trajectory = []
    for step in STEPS:
        p = dest/f"checkpoint_{step:03}.pt"
        if done["files"][p.name] != {"sha256":digest(p), "size":p.stat().st_size}:
            raise ValueError(f"Checkpoint transfer checksum mismatch: {p.name}")
        checkpoint = torch.load(p, weights_only=True, map_location="cpu")
        val = read(p.with_suffix(".json"))
        if (checkpoint["signature"] != [config, "B", "C4-4", seed] or
                checkpoint["step"] != step or checkpoint["validation"] != val or
                val["step"] != step or set(val["categories"]) != categories or
                len(checkpoint["history"]) != step or
                sum(w.numel() for w in checkpoint["weights"].values()) != 65536):
            raise ValueError(f"Invalid checkpoint identity or contents: {p.name}")
        score = sum(v[k] for v in val["categories"].values()
                    for k in ("image_auroc","pixel_auroc")) / 6
        if not math.isclose(val["score"], score, abs_tol=1e-10):
            raise ValueError("Invalid checkpoint selection metric")
        trajectory.append(val)
    best = max(trajectory,key=lambda v:(v["score"],-v["step"]))
    if (selection["trajectory"] != trajectory or selection["step"] != best["step"] or
        done["selected_step"] != best["step"] or selection["score"] != best["score"]):
        raise ValueError("Inconsistent source-validation selection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-file",type=Path,required=True)
    parser.add_argument("--once",action="store_true")
    parser.add_argument("--interval",type=int,default=30,choices=range(3,46),metavar="3..45")
    args=parser.parse_args()
    submitted=read(args.job_file)
    job=str(submitted["job_id"])
    seeds=submitted["seeds"]
    if (not re.fullmatch(r"[1-9]\d*",job) or submitted["job_name"]!="cv-clip-B" or
        submitted["remote"]!=REMOTE or sorted(seeds)!=[101,102,103]):
        raise ValueError("Invalid explicit CLIP submission record")
    manifest=OUT/"run_manifest.json"
    config=read(manifest)
    config_hash=digest(manifest)
    bundle_hash=digest(HPC/"bundle.pt")
    status={}
    stage_root=OUT/".incoming"
    stage_root.mkdir(exist_ok=True)
    terminal={"published","kept_local","failed"}
    while True:
        try:
            stats=accounting(job)
            for seed in seeds:
                if status.get(seed, {}).get("state") in terminal:
                    continue
                dst=OUT/"training/B/C4-4"/str(seed)
                rawid, state=stats.get(seed,("",""))
                if dst.exists():
                    if (dst/"HPC_COMPLETE.json").exists():
                        status[seed]=dict(state="published")
                    else:
                        live=owned_job(job,seed)
                        if live.get("JobState") in {"PENDING","RUNNING","CONFIGURING"}:
                            access("ssh",f"/opt/slurm/bin/scancel {job}_{seed}")
                        elif not live and state not in STATES_BAD | {"COMPLETED"}:
                            status[seed]=dict(state="checking_local_ownership")
                            continue
                        status[seed]=dict(state="kept_local",slurm=state)
                    continue
                result=f"{REMOTE}/results/B-C4-4-{seed}"
                ready=access("ssh",f"if test -f {result}.ready; then echo ready; else echo waiting; fi")
                if ready.splitlines()[-1:] != ["ready"]:
                    status[seed]=dict(state="failed" if state in STATES_BAD else "waiting",slurm=state)
                    continue
                with tempfile.TemporaryDirectory(dir=stage_root) as tmp:
                    staging=Path(tmp)
                    archive=staging/"fit.tar"
                    # Relative SCP destination avoids treating a Windows drive as a remote host.
                    access("get",result+".tar",archive.relative_to(ROOT).as_posix())
                    data=unpack(archive,staging,seed)
                    validate(data,config,config_hash,bundle_hash,seed,job,rawid)
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    try:
                        if dst.exists():
                            raise FileExistsError(dst)
                        os.rename(data,dst)
                    except FileExistsError:
                        status[seed]=dict(state="local_won_race")
                    else:
                        status[seed]=dict(state="published",slurm=state)
        except Exception as exc:
            print(f"Sync warning: {exc}",flush=True)
        record=dict(job_id=job, updated=time.strftime("%Y-%m-%d %H:%M:%S"), seeds=status)
        path=HPC/f"sync_{job}.json"
        pending=path.with_suffix(".pending")
        pending.write_text(json.dumps(record,indent=2),encoding="utf8")
        pending.replace(path)
        print(json.dumps(record),flush=True)
        if args.once or all(status.get(s,{}).get("state") in terminal for s in seeds):
            return
        time.sleep(args.interval)


if __name__=="__main__":
    main()
