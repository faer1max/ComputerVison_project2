"""Send only selected, label-blind inspection views to the campus vision endpoint."""
import argparse
import base64
import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from prepare import CELL, CROP, DATA, HERE, SIZE, groups, save

URL = os.environ.get("QWEN_API_BASE", "").rstrip("/") + "/chat/completions"
MODEL = "qwen3-vl-plus"


def rgb(path):
    with Image.open(DATA / path) as source:
        return source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)


def request_data(group, row):
    whole = row["review_image"]
    prompt_path = HERE / ("prompt.txt" if whole else "prompt_pixel.txt")
    prompt = prompt_path.read_text(encoding="utf8").format(category=group["category"],
                                                           x=row["x"], y=row["y"])
    x, y = row["x"], row["y"]
    query = rgb(row["image"])
    crop = query.crop((x, y, x+CROP, y+CROP)).resize((SIZE, SIZE), Image.Resampling.NEAREST)
    pen = ImageDraw.Draw(crop)
    for border in range(CELL*4, SIZE, CELL*4):
        pen.line((border, 0, border, SIZE-1), fill="cyan")
        pen.line((0, border, SIZE-1, border), fill="cyan")
    images = [rgb(path) for path in group["references"]]
    if whole:
        images.append(query)
    images.append(crop)
    # The campus endpoint has accepted numbered single-image collages in the reference experiments.
    sheet = Image.new("RGB", (2*SIZE, 2*(SIZE+24)), color="white")
    draw = ImageDraw.Draw(sheet)
    names = ["1  NORMAL REFERENCE", "2  NORMAL REFERENCE"]
    names += ["3  WHOLE QUERY", "4  QUERY CROP"] if whole else ["3  QUERY CROP"]
    for i, img in enumerate(images):
        left, top = (i%2)*SIZE, (i//2)*(SIZE+24)
        draw.text((left+6,top+3), names[i], fill="black",font_size=15)
        sheet.paste(img,(left,top+24))
    output = io.BytesIO()
    sheet.save(output, "JPEG", quality=95, subsampling=0)
    data = output.getvalue()
    prompt += "\nImages are numbered panels of one sheet, read left to right, top to bottom."
    content = [dict(type="text", text=prompt),
               dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," +
                                                     base64.b64encode(data).decode("ascii")))]
    identity = dict(model=MODEL, prompt=prompt, sheet_sha256=hashlib.sha256(data).hexdigest(),
                    temperature=0, max_tokens=380)
    return identity, dict(model=MODEL, temperature=0, max_tokens=380,
                          messages=[dict(role="user", content=content)])


def parse(raw, whole):
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])
    obj = json.loads(text)
    if (not isinstance(obj, dict) or not isinstance(obj.get("evidence"), str) or not obj["evidence"].strip()
            or not isinstance(obj.get("grid"), list) or len(obj["grid"]) != 4
            or any(not isinstance(r,str) or len(r) != 4 or set(r)-set("DNU") for r in obj["grid"])
            or whole and obj.get("decision") not in ("normal", "defect", "uncertain")):
        raise ValueError("Invalid inspection response")
    return obj


def run_job(job, key):
    directory, group, row = job
    identity, payload = request_data(group, row)
    path = directory / "reviews" / (row["id"] + ".json")
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf8"))
        if identity != stored["identity"]:
            raise ValueError(f"Cached input mismatch: {path}")
        parse(stored["raw"], row["review_image"])
        return
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(3):
            start = time.monotonic()
            try:
                response = session.post(URL, json=payload, headers={"Authorization":"Bearer " + key},
                                        allow_redirects=False, timeout=(8, 300))
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt+1))
                continue
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** (attempt+1))
                continue
            if response.status_code != 200:
                raise RuntimeError(f"Campus gateway HTTP {response.status_code}")
            record = response.json()
            raw = record["choices"][0]["message"]["content"]
            try:
                parsed = parse(raw, row["review_image"])
            except (ValueError, AttributeError):
                if attempt < 2:
                    continue
                raise
            save(path, dict(identity=identity, raw=raw, result=parsed, attempt=attempt+1,
                            model_returned=record.get("model"), usage=record.get("usage"),
                            seconds=round(time.monotonic()-start,3)))
            print(directory.name, row["id"], parsed.get("decision","crop"), flush=True)
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first", type=int)
    args = parser.parse_args()
    key = args.key_file.read_text(encoding="utf-8-sig").strip() if args.key_file else os.environ["CAMPUS_LLM_KEY"]
    if not key:
        raise ValueError("Empty campus credential")
    jobs = []
    for directory in groups():
        group = json.loads((directory / "queue.json").read_text(encoding="utf8"))
        jobs.extend((directory,group,row) for row in group["items"] if row["review_image"] or row["review_pixel"])
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_job,job,key):(job[0].name,job[2]["id"]) for job in jobs[:args.first]}
        for task in as_completed(pending):
            try:
                task.result()
            except Exception as error:
                detail = str(error) if isinstance(error, RuntimeError) else type(error).__name__
                failures.append((*pending[task],detail))
    if failures:
        raise RuntimeError(f"Unfinished reviews (cached successes can be reused): {failures}")


if __name__ == "__main__":
    main()
