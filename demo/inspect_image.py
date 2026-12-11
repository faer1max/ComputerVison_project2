"""Run the six-product ECC inspection demo on localhost."""
import argparse
import base64
import json
import os
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
os.environ["CVPROJECT_OUTPUT_ROOT"] = str(HERE / "assets")
sys.path.insert(0, str(HERE.parent / "scripts"))
from part1_demo import REQUIRED_CATEGORIES, predict_image


class Inspector(BaseHTTPRequestHandler):
    def reply(self, status, mime, payload):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html; charset=utf-8", (HERE / "index.html").read_bytes())
        elif self.path in ("/examples/sample-a.jpg", "/examples/sample-b.jpg"):
            self.reply(200, "image/jpeg", (HERE / self.path[1:]).read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        route = urlsplit(self.path)
        if route.path != "/inspect":
            self.send_error(404)
            return
        category = parse_qs(route.query).get("category", [""])[0]
        if self.headers.get("Origin") not in (None, "http://" + self.headers.get("Host", "")):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if category not in REQUIRED_CATEGORIES or not 0 < size <= 16 * 1024 * 1024:
                raise ValueError("Select a supported product and an image up to 16 MiB.")
            with tempfile.TemporaryDirectory() as workspace:
                out = Path(workspace)
                source = out / "upload"
                source.write_bytes(self.rfile.read(size))
                with Image.open(source) as im:
                    if im.format not in ("JPEG", "PNG") or im.width * im.height > 25000000:
                        raise ValueError("Use a JPEG or PNG of at most 25 megapixels.")
                    im.verify()
                result = predict_image("template", category, source, out)
                result["panel"] = base64.b64encode((out / "prediction.png").read_bytes()).decode("ascii")
            self.reply(200, "application/json", json.dumps(result).encode())
        except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            self.reply(400, "text/plain; charset=utf-8", str(error).encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Inspector) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/ in your browser. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
