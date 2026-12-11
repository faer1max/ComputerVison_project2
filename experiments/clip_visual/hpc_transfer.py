"""Upload only the 13 prepared B-fold cache archives and their checksum manifest."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import time
from hpc_access import run, ROOT

STAGE = ROOT / "outputs/part3/clip_visual_hpc"
REMOTE = "clip_visual_20261210"


def upload(index):
    file = STAGE / f"bulk_{index:02}.tar"
    for _ in range(300):
        if file.is_file():
            break
        time.sleep(2)
    with file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    for attempt in range(3):
        if not run("put", str(file.relative_to(ROOT)).replace("\\","/"), f"{REMOTE}/{file.name}.incoming"):
            cmd = (f"cd {REMOTE} && echo '{digest}  {file.name}.incoming' | sha256sum -c - "
                   f"&& tar -xf {file.name}.incoming && touch {file.stem}.ready")
            if not run("ssh", cmd):
                print(file.name,"verified and extracted",flush=True)
                return
    raise RuntimeError(f"Could not stage {file.name}")


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(upload,range(13)))
