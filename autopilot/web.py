"""Serve the drag-and-drop page on this computer only: python -m autopilot.web"""
import argparse
import json
import threading
import webbrowser
from functools import lru_cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch

from .data import CLASSES, SIZE, to_tensor
from .model import load

PAGE = Path(__file__).parent / "page"
MODELS = ["exposure", "baseline"]  # the first one is the final model
FRAME = SIZE[0] * SIZE[1] * 4  # one RGBA frame
# "undrivable" is not sent: it is what remains of 255.
SENT = [CLASSES.index(c) for c in ("road", "lane", "movable", "my_car")]
GPU = threading.Lock()


@torch.inference_mode()
def probabilities(model, device, rgba):
    """RGBA bytes in, one byte for each pixel and sent class out (255 = sure)."""
    rgb = np.frombuffer(rgba, np.uint8).reshape(SIZE[1], SIZE[0], 4)[..., :3]
    out = model(to_tensor(rgb)[None].to(device))[0].softmax(0)[SENT]
    return (out * 255).round().byte().permute(1, 2, 0).cpu().numpy().tobytes()


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep the connection open between video frames
    # Windows can have wrong types for these in its registry.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".css": "text/css",
                      ".woff2": "font/woff2"}

    def __init__(self, *args, models, **kwargs):
        self.models = models
        super().__init__(*args, directory=str(PAGE), **kwargs)

    def reply(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        if urlsplit(self.path).path == "/models":
            return self.reply(200, json.dumps(self.models.names).encode(), "application/json")
        super().do_GET()

    def do_POST(self):
        url = urlsplit(self.path)
        name = parse_qs(url.query).get("model", [""])[0]
        if url.path != "/paint" or name not in self.models.names or self.headers.get("Content-Length") != str(FRAME):
            self.close_connection = True  # the body is not read
            return self.reply(400, b"Send one 512 x 384 RGBA frame and the name of a trained model.", "text/plain")
        frame = self.rfile.read(FRAME)
        with GPU:
            result = probabilities(self.models.get(name), self.models.device, frame)
        self.reply(200, result, "application/octet-stream")

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            pass  # the browser closed the page during a frame

    def log_message(self, *args):
        pass  # one line for each video frame is noise


class Models:
    def __init__(self, runs):
        self.runs = Path(runs)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.names = [n for n in MODELS if (self.runs / n / "last.pt").exists()]
        self.get = lru_cache(lambda name: load(self.runs / name / "last.pt", self.device))


def serve(runs, port):
    models = Models(runs)
    if not models.names:
        raise SystemExit(f"No trained model in {runs}. Train one first (see README.md).")
    models.get(models.names[0])
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, models=models))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    server = serve(a.runs, a.port)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"The page is at {url}\nKeep this window open. Press Ctrl+C to stop.")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
