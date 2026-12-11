"""Supervise the detached local run and publish its process exit atomically."""
from __future__ import annotations

import json
import msvcrt
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main():
    out = Path(sys.argv[1]).resolve()
    forwarded = sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "supervisor.lock").open("a+b") as locked:
        if not locked.tell():
            locked.write(b"\0")
            locked.flush()
        locked.seek(0)
        msvcrt.locking(locked.fileno(), msvcrt.LK_NBLCK, 1)
        terminal = out / "RUN_EXIT.json"
        started = datetime.now().isoformat(timespec="seconds")
        if terminal.exists():
            os.replace(terminal, out / "PREVIOUS_EXIT.json")
        result = dict(started=started, supervisor_pid=os.getpid())
        try:
            with (out / "run.log").open("ab", buffering=0) as log:
                log.write(f"\n--- supervised run {started} ---\n".encode())
                result["exit_code"] = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).with_name("run_dino_real.py")), "--out", str(out), *forwarded],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                ).returncode
        except Exception as error:
            result.update(exit_code=1, launcher_error=repr(error))
        finally:
            result["finished"] = datetime.now().isoformat(timespec="seconds")
            pending = out / "RUN_EXIT.pending"
            pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
            os.replace(pending, terminal)
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
