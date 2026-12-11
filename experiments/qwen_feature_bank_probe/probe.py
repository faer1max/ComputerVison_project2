"""Probe only the course models and embeddings routes, without sharing dataset images."""
import os
import argparse
import base64
import io
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image, ImageDraw

BASE = os.environ.get("QWEN_API_BASE", "").rstrip("/")
VISION_MODEL = "qwen3-vl-embedding"


def synthetic_image(color):
    img = Image.new("RGB", (96, 96), "white")
    ImageDraw.Draw(img).rectangle((24, 24, 71, 71), fill=color)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_reply(response):
    try:
        body = response.json()
    except ValueError:
        return {"status": response.status_code, "format": "non-JSON"}, []
    # Only record structural properties. Error messages can echo entire request payloads.
    info = {"status": response.status_code}
    if isinstance(body, dict):
        error = body.get("error", {})
        if isinstance(error, dict) and isinstance(error.get("code"), str):
            code = error["code"]
            if re.fullmatch(r"[\w.-]{1,80}", code):
                info["error_code"] = code
        output = body.get("output", {})
        entries = body.get("data", output.get("embeddings") if isinstance(output, dict) else None)
        if isinstance(entries, list):
            vecs = [r.get("embedding") for r in entries if isinstance(r, dict)]
            if all(isinstance(v, list) and v and all(isinstance(n, (int, float)) and math.isfinite(n) for n in v) for v in vecs):
                info["vector_dimensions"] = [len(v) for v in vecs]
                return info, vecs
    return info, []


def cosine(x, y):
    return sum(i*j for i, j in zip(x, y)) / (math.dist(x, [0.0]*len(x)) * math.dist(y, [0.0]*len(y)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path, required=True)
    args = parser.parse_args()
    s = requests.Session()
    s.trust_env = False
    s.headers["Authorization"] = "Bearer " + args.key_file.read_text(encoding="utf-8-sig").strip()
    listed = s.get(BASE + "/models", timeout=20, allow_redirects=False)
    listed.raise_for_status()
    ids = {item["id"] for item in listed.json()["data"]}
    record = {"checked_utc": datetime.now(timezone.utc).isoformat(),
              "embedding_ids": sorted(name for name in ids if "embed" in name.lower()),
              "vision_embedding_listed": VISION_MODEL in ids, "requests": {}}

    def check(name, model, inp):
        response = s.post(BASE + "/embeddings", json={"model": model, "input": inp},
                          timeout=30, allow_redirects=False)
        info, vectors = parse_reply(response)
        record["requests"][name] = {"model": model, **info}
        return vectors

    check("text_control", "text-embedding-v4", "course embedding connectivity check")
    # Detect whether this specific proxy implements a native-format adapter at /embeddings.
    def image_input(color):
        return {"contents": [{"image": synthetic_image(color)}]}
    first = check("vision_native_payload_at_gateway", VISION_MODEL, image_input("red"))
    if len(first) == 1:
        repeat = check("repeat_red", VISION_MODEL, image_input("red"))
        blue = check("changed_blue", VISION_MODEL, image_input("blue"))
        if repeat and blue and len(first[0]) == len(repeat[0]) == len(blue[0]):
            record["cosine"] = {"red_repeat": cosine(first[0], repeat[0]), "red_blue": cosine(first[0], blue[0])}
    out = Path(__file__).resolve().with_name("gateway_check.json")
    out.write_text(json.dumps(record, indent=2), encoding="utf8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
