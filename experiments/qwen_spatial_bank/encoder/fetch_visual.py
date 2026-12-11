"""Fetch contiguous visual weights from the pinned public 2B checkpoint via HTTP Range."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time

import requests

HERE = Path(__file__).resolve().parent
REPO = "Qwen/Qwen3-VL-Embedding-2B"
REV = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}"
FILENAME = "model.safetensors"
CHUNK = 8 * 1024**2
MIRROR_REV = "df0de7617d1dcc3bc263f1ff3c3aa27e4172ba8f"
MIRROR_BASE = f"https://modelscope.cn/models/{REPO}/resolve/{MIRROR_REV}"
SOURCE_SHA = "c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1"
VISUAL_SHA = "7a76fc8b4eedecbc4d47d50c6f1ae7f83f918b46f86c1e35468a911ea228b63d"


def fetch_range(start, end, base=BASE):
    """Response must cover exactly the requested inclusive file offsets."""
    for attempt in range(4):
        try:
            r = requests.get(f"{base}/{FILENAME}", params={"download": "true", "part": f"{start}-{end}"},
                             headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(15, 90))
            with r:
                r.raise_for_status()
                if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                    raise ValueError(f"Expected byte range, got {r.status_code} {r.headers.get('Content-Range')}")
                data = r.content
            if len(data) != end-start+1:
                raise ValueError("Short byte range")
            return data
        except (requests.RequestException, ValueError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Cannot fetch {start}-{end}: {type(exc).__name__}") from None
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelscope", action="store_true", help="Use the verified, SHA-identical official mirror")
    parser.add_argument("--fill-only", action="store_true", help="Fill missing chunks in reverse order during a parallel download")
    parser.add_argument("--assemble-cached", action="store_true", help="Assemble complete cached chunks while another download finishes; retain chunks")
    args = parser.parse_args()
    base = MIRROR_BASE if args.modelscope else BASE
    for name in ("config.json", "preprocessor_config.json"):
        if args.fill_only or args.assemble_cached:
            continue
        r = requests.get(f"{BASE}/{name}", timeout=30)
        r.raise_for_status()
        r.json()
        (HERE / name).write_bytes(r.content)
    first = fetch_range(0, 7, base)
    size = struct.unpack("<Q", first)[0]
    if not 0 < size < 50_000_000:
        raise ValueError("Invalid safetensors header length")
    header = json.loads(fetch_range(8, 7+size, base))
    names = sorted((k for k in header if k.startswith("model.visual.")),
                   key=lambda k: header[k]["data_offsets"][0])
    if not names:
        raise ValueError("No model.visual keys")
    lo = header[names[0]]["data_offsets"][0]
    pos = lo
    out_hdr = {}
    for name in names:
        desc = header[name]
        start, end = desc["data_offsets"]
        if pos != start:
            raise ValueError("Visual tensor range is not contiguous")
        pos = end
        out_hdr[name.removeprefix("model.visual.")] = dict(desc, data_offsets=[start-lo, end-lo])
    data_start = 8+size+lo
    length = pos-lo
    print(f"Visual tower: {len(names)} tensors, {length:,} bytes", flush=True)
    parts = HERE / ".download_parts"
    parts.mkdir(exist_ok=True)
    offsets = list(range(0, length, CHUNK))

    def fetch_part(offset):
        n = min(CHUNK, length-offset)
        path = parts / f"{REV}_{offset}_{n}.part"
        if not path.exists() or path.stat().st_size != n:
            if args.assemble_cached:
                raise RuntimeError(f"Required cached part missing: {path.name}")
            data = fetch_range(data_start+offset, data_start+offset+n-1, base)
            tmp = path.with_suffix(".mirror" if args.modelscope else ".partial")
            tmp.write_bytes(data)
            tmp.replace(path)
        return path

    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(fetch_part, reversed(offsets) if args.fill_only else offsets))
    if args.fill_only:
        return
    out_file = HERE / "visual.safetensors"
    temp = out_file.with_suffix(".fast.tmp" if args.assemble_cached else ".tmp")
    encoded = json.dumps(out_hdr, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with temp.open("wb") as w:
        w.write(struct.pack("<Q", len(encoded)) + encoded)
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, w)
    with temp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != VISUAL_SHA:
        raise ValueError("Assembled visual weights differ from the validated checkpoint checksum")
    temp.replace(out_file)
    info = dict(repo=REPO, revision=REV, url=f"{BASE}/{FILENAME}", source_range_start=data_start,
                official_source_file_sha256=SOURCE_SHA, byte_identical_mirror_revision=MIRROR_REV,
                visual_bytes=length, tensor_count=len(names), visual_safetensors_sha256=digest,
                config_sha256=hashlib.sha256((HERE / "config.json").read_bytes()).hexdigest(),
                preprocessor_config_sha256=hashlib.sha256((HERE / "preprocessor_config.json").read_bytes()).hexdigest())
    (HERE / "provenance.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    if not args.assemble_cached:
        for path in paths:
            path.unlink()
        parts.rmdir()
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
