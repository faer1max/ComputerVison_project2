"""Launch a built demo, exercise the HTTP API and check the recorded scores."""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "demo" / "examples"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_until_ready(port: int, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"demo exited early with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as response:
                if response.status == 200 and b"VisA" in response.read():
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(0.5)
    raise TimeoutError("demo did not answer on localhost")


def inspect(port: int, category: str, image: Path) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/inspect?category={category}",
        data=image.read_bytes(),
        headers={"Content-Type": "image/jpeg"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        assert response.status == 200, response.status
        return json.loads(response.read())


def check(result: dict, score: float, decision: str) -> None:
    # Allow small platform/linear-algebra drift from the recorded CPU scores.
    if abs(result["score"] - score) > 1e-2:
        raise AssertionError(f"score {result['score']:.9f} is far from recorded {score:.9f}")
    if result["decision"] != decision:
        raise AssertionError(f"decision {result['decision']} != {decision}")
    panel = base64.b64decode(result["panel"])
    if not panel.startswith(b"\x89PNG"):
        raise AssertionError("panel is not a PNG")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    if not args.executable.is_file():
        parser.error(f"{args.executable} does not exist")
    port = free_port()
    env = dict(os.environ, VISA_DEMO_QUIET="1", PYTHONUNBUFFERED="1")
    output: list[str] = []
    process = subprocess.Popen(
        [str(args.executable), "--no-browser", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    def drain() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            output.append(line.rstrip())

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        wait_until_ready(port, process, args.timeout)
        samples = {
            "sample-a.jpg": (0.067689, "OK"),
            "sample-b.jpg": (0.539979, "NG"),
        }
        for name, (score, decision) in samples.items():
            result = inspect(port, "cashew", SAMPLES / name)
            check(result, score, decision)
            print(f"{name}: {result['decision']} score={result['score']:.6f} threshold={result['threshold']:.6f}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/examples/candle/sample-a.jpg", timeout=10) as response:
            assert response.status == 200
        print("Smoke test passed.", flush=True)
        return 0
    except Exception:
        print("---- demo output ----", file=sys.stderr)
        print("\n".join(output[-80:]), file=sys.stderr)
        raise
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
