"""Select from the published nested 8-shot normal-fit pools; no query images are sent."""
import os
import argparse
import base64
import csv
import hashlib
import io
import json
import random
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/VisA"
CATEGORIES = ("candle", "cashew", "chewinggum", "fryum")
SEEDS = (42, 43, 44)
MODEL = "qwen3-vl-plus"
URL = os.environ.get("QWEN_API_BASE", "").rstrip("/") + "/chat/completions"
LETTERS = "ABCDEFGH"
PROMPT = """All eight lettered panels are normal training photographs of the same product.
Choose a reference set for visual inspection. For each panel briefly describe the visible
pose/layout, lighting and occlusion. First choose the one clear image that best represents
the pool's common appearance. Then choose a complementary normal appearance among the
remaining panels to cover variation in product pose/layout or lighting. Consider object
appearance before background variation. Ignore the order of panels. Output only a JSON
object with keys observations (an object keyed A through H), first and second (one distinct
panel letter each), and reason (a short explanation)."""


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pools():
    refs = read_csv(ROOT / "part2/reference_selections.csv")
    normal = {r["image"] for r in read_csv(DATA / "split_csv/1cls.csv")
              if r["split"] == "train" and r["label"] == "normal"}
    held_out = {r["rel_path"] for r in read_csv(ROOT / "part3/direction_a/harvest_inventory.csv")}
    for category in CATEGORIES:
        for seed in SEEDS:
            group = [r for r in refs if r["category"] == category and int(r["seed"]) == seed]
            def prefix(k):
                rows = sorted((r for r in group if int(r["shot"]) == k), key=lambda r: int(r["rank"]))
                return [r["image"] for r in rows]
            images = prefix(8)
            assert len(set(images)) == 8 and set(images) <= normal - held_out
            assert prefix(1) == images[:1] and prefix(2) == images[:2]
            yield category, seed, images


def sheet(paths):
    grid = Image.new("RGB", (4 * 300, 2 * 326), "white")
    draw = ImageDraw.Draw(grid)
    for i, path in enumerate(paths):
        x, y = i % 4 * 300, i // 4 * 326
        with Image.open(DATA / path) as src:
            panel = ImageOps.contain(src.convert("RGB"), (300, 300))
        grid.paste(panel, (x + (300-panel.width)//2, y))
        draw.text((x+140, y+300), LETTERS[i], fill="black", font_size=22)
    buf = io.BytesIO()
    grid.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def parse(content):
    raw = content.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.splitlines()[1:-1])
    result = json.loads(raw)
    if (set(result["observations"]) != set(LETTERS)
            or {result["first"], result["second"]} - set(LETTERS)
            or result["first"] == result["second"]):
        raise ValueError("Invalid panel labels in response")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, required=True)
    args = parser.parse_args()
    token = args.key_file.read_text(encoding="utf-8-sig").strip()
    session = requests.Session()
    session.trust_env = False
    out = HERE / "picks"
    out.mkdir(exist_ok=True)
    for category, seed, images in pools():
        path = out / f"{category}_{seed}.json"
        display = images.copy()
        random.Random(f"panel-layout/{category}/{seed}").shuffle(display)
        data = sheet(display)
        identity = dict(model=MODEL, prompt=PROMPT, images=display, sheet_sha256=hashlib.sha256(data).hexdigest())
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf8"))
            if any(stored[k] != v for k, v in identity.items()):
                raise ValueError(f"Existing pick has different inputs: {path.name}")
            parse(json.dumps(stored["choice"]))
            continue
        payload = dict(model=MODEL, temperature=0, max_tokens=1200, messages=[dict(role="user", content=[
            dict(type="text", text=PROMPT),
            dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(data).decode()))
        ])])
        start = time.monotonic()
        response = session.post(URL, json=payload, headers={"Authorization": "Bearer " + token},
                                timeout=(10, 120), allow_redirects=False)
        if response.status_code != 200:
            try:
                detail = response.json()["error"]["message"]
            except (KeyError, ValueError, TypeError):
                detail = "Gateway did not return a structured error"
            raise RuntimeError(f"Gateway HTTP {response.status_code}: {str(detail).replace(token, '[redacted]')[:400]}")
        record = response.json()
        choice = parse(record["choices"][0]["message"]["content"])
        selected = [display[LETTERS.index(choice[key])] for key in ("first", "second")]
        result = dict(**identity, category=category, seed=seed, choice=choice, selected=selected,
                      returned_model=record.get("model"), usage=record.get("usage"),
                      elapsed_seconds=round(time.monotonic()-start, 2))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(path)
        print(category, seed, choice["first"], choice["second"], flush=True)


if __name__ == "__main__":
    main()
