"""Build an allowlisted, project-relative input archive for the native D8 Slurm run."""
import csv
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/part3/native_d8_continuation/hpc"
CATEGORIES = {"capsules", "fryum", "pipe_fryum", "candle", "cashew", "chewinggum"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = ROOT / "data/VisA/split_csv/1cls.csv"
    paths = {split}
    with split.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            if row["object"] in CATEGORIES:
                for field in ("image", "mask"):
                    if row[field]:
                        paths.add(ROOT / "data/VisA" / row[field])
    for pattern in (
        "weights/dinov2_vits14_pretrain.pth", "outputs/part3/dino_real_4060/B/D8-101/step-180.pt",
        "outputs/part3/dino_real_4060/B/D8-101/selected.json", "outputs/part3/dino_real_4060/B/source_lock.json",
        "experiment_protocol.json", "part1/common.py",
        "part2/course_inputs.py", "part2/reference_selections.csv",
        "external/dinov2/**/*.py", "external/AnomalyDINO/src/*.py", "experiments/cross_category_study/*.py",
        "outputs/part3/d8_native_fryum_readout/test_decisions.csv", "outputs/part3/d8_native_fryum_readout/test_per_reference.csv",
        "outputs/part3/d8_native_fryum_readout/scores/*-holdout-42.csv",
    ):
        match = list(ROOT.glob(pattern))
        if not match:
            raise FileNotFoundError(pattern)
        paths.update(match)

    archive = OUT / "inputs.tar"
    with tarfile.open(archive.with_suffix(".building"), "w") as stream:
        for path in sorted(paths):
            stream.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
        # Carry only the original foreground mask. Native features are computed on the cluster.
        for path in sorted((ROOT / "outputs/part3/dino_real_4060/frozen_features").glob("*.npz")):
            if path.stem.endswith("-rot"):
                continue
            with np.load(path, allow_pickle=False) as cached:
                raw = io.BytesIO()
                np.savez(raw, foreground=cached["foreground"])
                member = tarfile.TarInfo(path.relative_to(ROOT).as_posix())
                member.size = raw.tell()
                raw.seek(0)
                stream.addfile(member, raw)
    archive.with_suffix(".building").replace(archive)
    with archive.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    (OUT / "inputs.sha256").write_bytes(f"{digest}  staging/inputs.tar\n".encode("ascii"))
    print(f"{archive} ({archive.stat().st_size:,} bytes, SHA256 {digest})")


if __name__ == "__main__":
    main()
