"""Submit the dependency chain, wait on Slurm's completion event, then fetch the results."""
import hashlib
import os
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/clip_visual"))
from hpc_access import run

REMOTE = "native_d8_B101_20261210"
OUT = ROOT / "outputs/part3/native_d8_continuation"
STAGING = OUT / "hpc"


def fetch(name):
    dst = STAGING / name
    if run("get", f"{REMOTE}/staging/{name}", dst.relative_to(ROOT).as_posix()):
        raise RuntimeError(f"Could not fetch {name}")
    return dst


def main():
    STAGING.mkdir(parents=True, exist_ok=True)
    rc = run("ssh", f"bash {REMOTE}/experiments/native_d8_continuation/submit.sh")
    if rc:
        raise RuntimeError(f"Slurm submission or execution ended with code {rc}; inspect the four job logs")
    archive = fetch("report.tar.gz")
    expected = fetch("report.sha256").read_text(encoding="ascii").split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Downloaded report checksum mismatch")
    with tarfile.open(archive, "r:gz") as bundle:
        items = bundle.getmembers()
        if "target/COMPLETE.json" not in {m.name for m in items}:
            raise ValueError("Missing completed target evaluation")
        for m in items:
            rel = PurePosixPath(m.name)
            if (not m.isfile() or not rel.parts or rel.parts[0] not in {"B", "C", "target"}
                    or ".." in rel.parts or ":" in m.name or "\\" in m.name
                    or rel.suffix not in {".json", ".csv", ".md"} or not 0 < m.size < 64 * 1024**2):
                raise ValueError(f"Unexpected report member {m.name!r}")
            dst = OUT.joinpath(*rel.parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".incoming")
            with bundle.extractfile(m) as src, tmp.open("wb") as sink:
                shutil.copyfileobj(src, sink)
            os.replace(tmp, dst)
    print(f"Verified results at {OUT / 'target/report.md'}", flush=True)


if __name__ == "__main__":
    main()
