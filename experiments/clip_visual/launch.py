"""Run smoke and full CLIP visual experiments and retain process logs across restarts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime


def run_stage(folder, runner, cache, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(runner), "--out", str(folder),
               "--cache", str(cache), "--microbatch", "1"]
    if smoke:
        command.append("--smoke")
    with (folder / "run.log").open("ab", buffering=0) as log:
        log.write(f"\n{datetime.now().isoformat()} starting {command}\n".encode())
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{folder.name} exited with {result.returncode}. See {folder / 'run.log'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prepared-externally", action="store_true",
                        help="Wait for the separately started cache preparation and smoke run.")
    parser.add_argument("--follow", action="store_true",
                        help="Wait for an active supervisor, then finish outstanding stages.")
    args = parser.parse_args()
    out = args.out.resolve()
    cache = out / "prefix"
    runner = Path(__file__).resolve().with_name("run.py")
    out.mkdir(parents=True, exist_ok=True)
    # OS-released handle avoids resuming the same checkpoint concurrently.
    import msvcrt
    with (out / "pipeline.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if not args.follow:
                    raise
                time.sleep(30)
        status = dict(started=datetime.now().isoformat(), pid=os.getpid(), complete=False)
        def publish():
            tmp = out / "pipeline.pending"
            tmp.write_text(json.dumps(status, indent=2), encoding="utf8")
            os.replace(tmp, out / "pipeline.json")
        try:
            if args.prepared_externally:
                status["stage"] = "awaiting_cache_and_smoke"
                publish()
                while not ((cache / "COMPLETE.json").exists() and (out / "smoke/COMPLETE.json").exists()):
                    time.sleep(15)
            elif not (cache / "COMPLETE.json").exists():
                raise RuntimeError("Complete prepare.py before launching the pipeline")
            for name, folder in (("smoke", out / "smoke"), ("full", out)):
                if (folder / "COMPLETE.json").exists():
                    continue
                status["stage"] = name
                publish()
                run_stage(folder, runner, cache, name == "smoke")
            subprocess.run([sys.executable, str(runner.with_name("report.py")), "--out", str(out)],
                           check=True)
            status["stage"] = "fixed180"
            publish()
            subprocess.run([sys.executable, str(runner.with_name("fixed180.py")), "--out", str(out)],
                           check=True)
            status["complete"] = True
        except Exception as exc:
            status["error"] = repr(exc)
            raise
        finally:
            status["finished"] = datetime.now().isoformat()
            publish()


if __name__ == "__main__":
    main()
