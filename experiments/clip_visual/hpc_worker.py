"""Train one predeclared visual fit from a trusted exported tail and cached prefixes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("CVPROJECT_DATA_ROOT", str(ROOT / "data/VisA"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external/AnomalyCLIP"))
from experiments.clip_visual import vision
from experiments.clip_visual.prepare import PrefixCache
from experiments.clip_visual.run import MANIFEST, read, save, subset, train_one


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, required=True, help="Private output root for this fit")
    parser.add_argument("--fold", required=True, choices=["A", "B"])
    parser.add_argument("--arm", required=True, choices=tuple(a for a in vision.ARMS if a != "C0"))
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    config = read(args.config)
    if (config["smoke"] or args.fold not in config["folds"] or args.arm not in config["arms"]
            or args.seed not in config["seeds"] or sha256(args.manifest) != config["manifest_sha256"]):
        raise ValueError("Task is outside the formal run manifest")
    if not torch.cuda.is_available() or (config["train_bf16"] and not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Allocated hardware does not support the canonical training precision")
    metadata = read(args.cache / "metadata.json")
    if (metadata["text_sha256"], metadata["block"], metadata["dtype"]) != (config["text_sha256"], 20, "float32"):
        raise ValueError("Prefix mismatch")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.set_float32_matmul_precision("highest")
    # This pickle contains the project's native AnomalyCLIP module types.
    bundle = torch.load(args.bundle, weights_only=False, map_location="cpu")
    text = bundle["text"].detach().float().cuda()
    if vision.text_digest(text) != config["text_sha256"]:
        raise ValueError("Exported text anchors differ from the canonical frozen anchors")
    torch.manual_seed(args.seed)
    model = vision.clone_tail(bundle["template"], "cuda")
    del bundle
    vision.configure_arm(model, args.arm)
    data = subset(read(args.manifest)["data"], False)
    dest = args.out / "training" / args.fold / args.arm / str(args.seed)
    provenance = dict(host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                      slurm_array=os.environ.get("SLURM_ARRAY_JOB_ID"),
                      slurm_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      config_sha256=sha256(args.config), bundle_sha256=sha256(args.bundle),
                      fold=args.fold, arm=args.arm, seed=args.seed,
                      frozen_text_sha256=vision.text_digest(text))
    save(dest / "hpc_provenance.json", provenance)
    options = SimpleNamespace(device=torch.device("cuda"), microbatch=config["microbatch"],
                              eval_batch=2, out=args.out)
    train_one(args.fold, args.arm, args.seed, model, text, PrefixCache(args.cache),
              data, config, options, config["fractions"][args.fold], tuple(config["steps"]))
    files = {}
    for step in config["steps"]:
        path = dest / f"checkpoint_{step:03}.pt"
        value = read(path.with_suffix(".json"))
        if value["step"] != step:
            raise ValueError(f"Missing or incorrect checkpoint {step}")
        files[path.name] = {"sha256": sha256(path), "size": path.stat().st_size}
    selection = read(dest / "selection.json")
    if selection["step"] not in config["steps"] or vision.text_digest(text) != config["text_sha256"]:
        raise ValueError("Incomplete fit or frozen text mismatch")
    save(dest / "HPC_COMPLETE.json", {"files": files, "selected_step": selection["step"],
                                      "provenance": provenance})
    print(json.dumps({"finished": str(dest), "selected_step": selection["step"]}), flush=True)


if __name__ == "__main__":
    main()
