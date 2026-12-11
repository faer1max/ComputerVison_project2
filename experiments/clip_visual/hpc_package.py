"""Pack fold B source features and masks from a strict relative path allowlist."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import tarfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/part3/clip_visual_hpc"
CACHE = Path("outputs/part3/clip_visual_frozen/prefix")
MANIFEST = Path("outputs/part3/dino_real_4060/manifest.json")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(name, paths):
    tar = OUT / (name + ".tar")
    pending = tar.with_suffix(".pending")
    with tarfile.open(pending, "w") as archive:
        for rel in sorted(set(paths)):
            path = (ROOT / rel).resolve(strict=True)
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ValueError(rel)
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    os.replace(pending, tar)
    return {"file":tar.name, "bytes":tar.stat().st_size, "sha256":digest(tar)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["bulk","code"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = []
    if args.kind == "bulk":
        parts = json.loads((ROOT / MANIFEST).read_text())["data"]
        rows = [row for cat in ("candle","cashew","chewinggum") for k in ("train","holdout") for row in parts[cat][k]]
        assert len(set(r["image"] for r in rows)) == len(rows) == 500
        for i in range(0, len(rows), 40):
            paths = []
            for row in rows[i:i+40]:
                paths.append(CACHE / (hashlib.sha256(row["image"].encode()).hexdigest()+".npy"))
                if row["label"] == "anomaly":
                    mask = Path(row["mask"])
                    assert not mask.is_absolute() and ".." not in mask.parts and mask.suffix.lower()==".png"
                    paths.append(Path("data/VisA")/mask)
            entry = pack(f"bulk_{i//40:02}", paths)
            inventory.append(entry)
            print(entry,flush=True)
        paths = [MANIFEST, CACHE / "metadata.json", Path("outputs/part3/clip_visual_frozen/run_manifest.json"),
                 Path("outputs/part3/clip_prompt_study/fraction_selection.json")]
        for cat in ("candle","cashew","chewinggum"):
            base = Path("outputs/course448/part2/full/clip")/cat/"test"
            pred = base/"predictions.csv"
            paths.append(pred)
            with (ROOT/pred).open(encoding="utf-8-sig",newline="") as f:
                row, = [r for r in csv.DictReader(f) if r["image"]==parts[cat]["train"][0]["image"]]
            paths.append(base/"maps"/PureWindowsPath(row["map_path"]).name)
        inventory.append(pack("baselines",paths))
    else:
        paths=[Path(p) for p in (
            "experiments/clip_visual/prepare.py","experiments/clip_visual/vision.py",
            "experiments/clip_visual/evaluation.py","experiments/clip_visual/run.py",
            "experiments/clip_visual/hpc_worker.py","experiments/clip_prompt_study/fit.py",
            "experiments/clip_prompt_study/clip_model.py","experiments/cross_category_study/dino_real_data.py",
            "experiments/cross_category_study/dino_real_metrics.py","part1/common.py",
            "experiment_protocol.json","part2/course_inputs.py",
            "external/AnomalyDINO/src/backbones.py","external/AnomalyDINO/src/utils.py")]
        lib = ROOT / "external/AnomalyCLIP/AnomalyCLIP_lib"
        paths.extend(p.relative_to(ROOT) for p in list(lib.glob("*.py")) + list(lib.glob("*.gz")))
        inventory.append(pack("worker_code",paths))
        model = OUT / "bundle.pt"
        inventory.append({"file":model.name, "bytes":model.stat().st_size, "sha256":digest(model)})
    (OUT / (args.kind+"_sha256.json")).write_text(json.dumps(inventory,indent=2))


if __name__ == "__main__":
    main()
