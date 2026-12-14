"""Local blind face-box annotation server (stdlib only, 127.0.0.1 only).

Serves index.html, the frames in <data>/frames and reads/writes
<data>/labels/<annotator>/<frame_id>.json. It never runs or shows any model output.
Run: python tools/annotate/server.py [--port 8898] [--data downloads/det_annot]
"""

import argparse
import csv
import json
import os
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ANNOTATOR_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
FRAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_BODY = 1 << 20


def frame_ids(data):
    """Frame ids in annotation order (rows of frames.csv, falling back to frames/*.jpg)."""
    csv_path = data / "frames.csv"
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            return [r["frame_id"] for r in csv.DictReader(f)]
    return sorted(p.stem for p in (data / "frames").glob("*.jpg"))


def clean_label(obj, frame, annotator):
    """Validates a posted label and returns the dict to store; raises ValueError."""
    boxes = []
    for b in obj.get("boxes", []):
        x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
        if not (x2 > x1 and y2 > y1):
            raise ValueError("empty box")
        boxes.append(
            {
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                **{k: bool(b.get(k, False)) for k in FLAGS},
            }
        )
    return {
        "frame_id": frame,
        "annotator": annotator,
        "width": int(obj["width"]),
        "height": int(obj["height"]),
        "reviewed": bool(obj.get("reviewed", False)),
        "boxes": boxes,
    }


FLAGS = ("occluded", "profile", "too_small", "uncertain")


def make_handler(data):
    labels = data / "labels"
    ids = frame_ids(data)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, code, body=b"", ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def js(self, obj, code=200):
            self.send(code, json.dumps(obj).encode())

        def label_path(self, q):
            a = q.get("annotator", [""])[0]
            fr = q.get("frame", [""])[0]
            if not ANNOTATOR_RE.match(a) or fr not in ids:
                return None, a, fr
            return labels / a / f"{fr}.json", a, fr

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self.send(
                    200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
                )
            if u.path == "/api/frames":
                return self.js(ids)
            if u.path == "/api/progress":
                a = q.get("annotator", [""])[0]
                if not ANNOTATOR_RE.match(a):
                    return self.js({"error": "bad annotator"}, 400)
                done = []
                for p in (labels / a).glob("*.json"):
                    try:
                        if json.loads(p.read_text()).get("reviewed"):
                            done.append(p.stem)
                    except (OSError, ValueError):
                        pass
                return self.js({"reviewed": sorted(done)})
            if u.path == "/api/label":
                p, a, fr = self.label_path(q)
                if p is None:
                    return self.js({"error": "bad request"}, 400)
                if p.exists():
                    return self.send(200, p.read_bytes())
                return self.js({"frame_id": fr, "boxes": [], "reviewed": False})
            m = re.match(r"^/frames/([A-Za-z0-9_-]+)\.jpg$", u.path)
            if m and m.group(1) in ids:
                p = data / "frames" / f"{m.group(1)}.jpg"
                if p.exists():
                    return self.send(200, p.read_bytes(), "image/jpeg")
            self.send(404, b"not found", "text/plain")

        def do_PUT(self):
            u = urlparse(self.path)
            if u.path != "/api/label":
                return self.send(404, b"not found", "text/plain")
            p, a, fr = self.label_path(parse_qs(u.query))
            n = int(self.headers.get("Content-Length", 0))
            if p is None or n > MAX_BODY:
                return self.js({"error": "bad request"}, 400)
            try:
                lab = clean_label(json.loads(self.rfile.read(n)), fr, a)
            except (ValueError, KeyError, TypeError) as e:
                return self.js({"error": str(e)}, 400)
            p.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(lab, f, indent=1)
            os.replace(tmp, p)
            self.js({"ok": True})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8898)
    ap.add_argument("--data", default=str(HERE.parents[1] / "downloads/det_annot"))
    a = ap.parse_args()
    data = Path(a.data)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(data))
    print(f"annotation tool on http://127.0.0.1:{a.port}/  (data: {data})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
