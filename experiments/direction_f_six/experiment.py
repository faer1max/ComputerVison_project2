"""Extend the frozen DINO/Qwen image and pixel review protocol to four more products."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "direction_f_dino"
sys.path.insert(0, str(ORIGINAL))
from run import FULL, SEEDS, evaluate, make_group, run_job, save

NEW = ("candle", "cashew", "chewinggum", "fryum")
OLD = ("capsules", "pipe_fryum")
OUT = HERE / "results"


def group_dirs(categories=NEW):
    for category in categories:
        base = ORIGINAL / "results" if category in OLD else OUT
        for seed in SEEDS:
            yield category, seed, base / f"{category}_{seed}"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare_queues():
    total = 0
    for category, seed, directory in group_dirs():
        group = make_group(category, seed)
        path = directory / "queue.json"
        if path.exists() and read(path) != group:
            raise ValueError(f"Inputs changed for {directory.name}")
        save(path, group)
        frame = pd.DataFrame(group["items"])
        routed = frame.review_image | frame.review_pixel
        total += int(routed.sum())
        print(directory.name, int(routed.sum()), flush=True)
    if total != 782:
        raise ValueError(f"Queue size differs from the preflight count: {total}")


def review_case(job, key):
    # Upstream request timeouts can arrive as an HTTP response after a successful connection.
    for attempt in range(3):
        try:
            return run_job(job, key)
        except RuntimeError as exc:
            if str(exc) != "Campus gateway HTTP 408" or attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def collect(args):
    key = (args.key_file.read_text(encoding="utf-8-sig").strip() if args.key_file
           else os.environ["CAMPUS_LLM_KEY"])
    if not key:
        raise ValueError("Empty gateway key")
    jobs = []
    for _, _, directory in group_dirs():
        group = read(directory / "queue.json")
        for row in group["items"]:
            if row["review_image"] or row["review_pixel"]:
                if not (directory / "reviews" / (row["id"] + ".json")).exists():
                    jobs.append((directory, group, row))
    print(f"Pending {len(jobs)} reviews", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        work = {pool.submit(review_case, job, key): (job[0].name, job[2]["id"]) for job in jobs}
        failures = []
        for future in as_completed(work):
            try:
                future.result()
            except Exception as exc:
                detail = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                failures.append((*work[future], detail))
    if failures:
        raise RuntimeError(f"Unfinished requests: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "review", "baseline", "evaluate"])
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_queues()
    elif args.action == "review":
        collect(args)
    else:
        baseline = args.action == "baseline"
        metrics = [evaluate(d, baseline) for _, _, d in group_dirs()]
        pd.json_normalize(metrics).to_csv(OUT / ("offline.csv" if baseline else "reviewed.csv"), index=False)
