"""Local cluster-review server (stdlib only, 127.0.0.1 only).

Shows track clusters from <data>/<class>/clusters.csv (made by analysis/track_cluster.py), lets the
user assign anonymous IDs, merge clusters, move tracks and flag tracks; autosaves the whole state to
<data>/<class>/labels.csv. Run: python tools/label_clusters/server.py [--port 8897] [--data downloads/labels]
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
CLASS_RE = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
ID_RE = re.compile(r"^[A-Z][0-9]{2,3}$")
CLUSTER_RE = re.compile(r"^[a-z][0-9]{1,6}$")
CROP_RE = re.compile(r"^[A-Za-z0-9_.-]+\.jpg$")
STATUSES = ("", "not_student", "unsure")
KEY = ("log_dir", "camera", "track_id")
LABEL_COLS = KEY + ("cluster", "identity", "status")
MAX_BODY = 8 << 20


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def track_key(r):
    return (r["log_dir"], r["camera"], str(r["track_id"]))


def crop_index(crop_dir):
    """Maps track prefix '<log_dir>__<camera>__<track_id>' to its sorted crop names (one listdir)."""
    idx = {}
    if Path(crop_dir).is_dir():
        for name in sorted(os.listdir(crop_dir)):
            if name.endswith(".jpg"):
                idx.setdefault(name.rsplit("__", 1)[0], []).append(name)
    return idx


def crop_files(crop_dir, r, k=8, index=None):
    prefix = f"{r['log_dir']}__{r['camera']}__{r['track_id']}"
    if index is None:
        index = crop_index(crop_dir)
    return index.get(prefix, [])[:k]


def glob_escape(s):
    return re.sub(r"([\[\]*?])", r"[\1]", s)


def load_state(data, cls):
    """Tracks from clusters.csv, overridden by labels.csv rows for the same track key.

    Labelled tracks keep their saved cluster/identity/status; tracks that appeared after a re-run of
    the clustering take their automatic cluster. Saved clusters are 's###', automatic ones 'c###'.
    """
    d = Path(data) / cls
    saved = {track_key(r): r for r in read_csv(d / "labels.csv")}
    cidx = crop_index(d / "crops")
    out = []
    for r in read_csv(d / "clusters.csv"):
        s = saved.get(track_key(r))
        out.append(
            {
                "log_dir": r["log_dir"],
                "camera": r["camera"],
                "track_id": int(r["track_id"]),
                "n_faces": int(r["n_faces"]),
                "cluster": s["cluster"] if s else r["cluster"],
                "identity": s["identity"] if s else "",
                "status": s["status"] if s else "",
                "crops": crop_files(d / "crops", r, index=cidx),
            }
        )
    return out


def save_labels(data, cls, rows):
    """Validates posted rows against clusters.csv and rewrites labels.csv atomically.

    Automatic cluster ids 'c###' are stored as 's###' so a later re-clustering cannot collide
    with saved ones. Raises ValueError on anything invalid. Returns the number of rows saved.
    """
    d = Path(data) / cls
    valid = {track_key(r) for r in read_csv(d / "clusters.csv")}
    clean, seen = [], set()
    for r in rows:
        k = track_key(r)
        if k not in valid or k in seen:
            raise ValueError(f"unknown or duplicate track {k}")
        seen.add(k)
        cl = re.sub(r"^c", "s", str(r["cluster"]))
        ident, st = str(r.get("identity", "")), str(r.get("status", ""))
        if not CLUSTER_RE.match(cl) or st not in STATUSES or (ident and not ID_RE.match(ident)):
            raise ValueError(f"bad value in {k}")
        if ident and not ident.startswith(cls):
            raise ValueError(f"identity {ident} must start with class {cls}")
        clean.append({"log_dir": k[0], "camera": k[1], "track_id": k[2], "cluster": cl,
                      "identity": ident, "status": st})
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLS)
        w.writeheader()
        w.writerows(clean)
    os.replace(tmp, d / "labels.csv")
    return len(clean)


def make_handler(data):
    data = Path(data)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, code, body=b"", ctype="application/json", cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def js(self, obj, code=200):
            self.send(code, json.dumps(obj).encode())

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/classes":
                return self.js(sorted(p.parent.name for p in data.glob("*/clusters.csv")))
            if u.path == "/api/state":
                c = q.get("cls", [""])[0]
                if not CLASS_RE.match(c) or not (data / c / "clusters.csv").exists():
                    return self.js({"error": "bad class"}, 400)
                return self.js(load_state(data, c))
            m = re.match(r"^/crops/([A-Za-z0-9_-]+)/([^/]+)$", u.path)
            if m and CROP_RE.match(m.group(2)):
                p = data / m.group(1) / "crops" / m.group(2)
                if p.is_file():
                    return self.send(200, p.read_bytes(), "image/jpeg", "max-age=86400")
            self.send(404, b"not found", "text/plain")

        def do_PUT(self):
            u = urlparse(self.path)
            c = parse_qs(u.query).get("cls", [""])[0]
            n = int(self.headers.get("Content-Length", 0))
            if u.path != "/api/labels" or not CLASS_RE.match(c) or n > MAX_BODY:
                return self.js({"error": "bad request"}, 400)
            try:
                k = save_labels(data, c, json.loads(self.rfile.read(n)))
            except (ValueError, KeyError, TypeError) as e:
                return self.js({"error": str(e)}, 400)
            self.js({"ok": True, "saved": k})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8897)
    ap.add_argument("--data", default=str(HERE.parents[1] / "downloads/labels"))
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.data))
    print(f"cluster review on http://127.0.0.1:{a.port}/  (data: {a.data})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
