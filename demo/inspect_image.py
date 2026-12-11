"""Run the six-product fine-tuned DINOv2 inspection demo on localhost."""
import argparse
import base64
import json
import os
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, UnidentifiedImageError

# PyInstaller sets sys._MEIPASS to the bundle directory; a source checkout uses
# the directory that contains this file. Both layouts keep assets/ and
# examples/ next to the entry point.
HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "4")
from d8_detector import CALIBRATION, predict_image

EXAMPLES = {}
for category in CALIBRATION:
    folder = HERE / "examples"
    for name in ("sample-a.jpg", "sample-b.jpg"):
        path = folder / name if category == "cashew" else folder / category / name
        EXAMPLES[f"/examples/{category}/{name}"] = path
        if category == "cashew":
            EXAMPLES[f"/examples/{name}"] = path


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
        elif self.path in EXAMPLES:
            self.reply(200, "image/jpeg", EXAMPLES[self.path].read_bytes())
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
            if category not in CALIBRATION or not 0 < size <= 16 * 1024 * 1024:
                raise ValueError("Select a supported product and an image up to 16 MiB.")
            with tempfile.TemporaryDirectory() as workspace:
                out = Path(workspace)
                source = out / "upload"
                source.write_bytes(self.rfile.read(size))
                with Image.open(source) as im:
                    if im.format not in ("JPEG", "PNG") or im.width * im.height > 25000000:
                        raise ValueError("Use a JPEG or PNG of at most 25 megapixels.")
                    im.verify()
                result = predict_image(category, source, out)
                result["panel"] = base64.b64encode((out / "prediction.png").read_bytes()).decode("ascii")
            self.reply(200, "application/json", json.dumps(result).encode())
        except (ValueError, UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            self.reply(400, "text/plain; charset=utf-8", str(error).encode("utf-8"))

    def log_message(self, format, *args):
        if os.environ.get("VISA_DEMO_QUIET") != "1":
            super().log_message(format, *args)


def bind_server(preferred_port):
    """Return a server on localhost, moving to the next free port if needed."""
    last_error = None
    for port in range(preferred_port, preferred_port + 25):
        try:
            return HTTPServer(("127.0.0.1", port), Inspector)
        except OSError as error:
            last_error = error
    raise SystemExit(f"Could not bind a local port: {last_error}")


def open_browser(url):
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="first localhost port to try (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the inspection page automatically")
    args = parser.parse_args(argv)

    if os.name == "nt":
        try:
            os.system("title VisA Product Inspection Demo")
        except Exception:
            pass

    server = bind_server(args.port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"VisA inspection demo is running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, open_browser, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
