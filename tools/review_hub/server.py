"""Review hub: one local page for every review task (stdlib only, 127.0.0.1 only).

  .venv/bin/python tools/review_hub/server.py [--port 8890]
Tab 1 (questions): cards built from downloads/review/questions.json (+ downloads/review/questions_*.json),
  made by scripts/make_review_questions.py. Answers autosave to downloads/review/answers.json.
Tab 2 (labelling): one cluster at a time for downloads/labels/<class>/; reads and writes the same
  clusters.csv / labels.csv as tools/label_clusters (its load_state / save_labels are reused).
Tab 3 (detection boxes): the 144-frame blind annotation set in downloads/det_annot/; same
  labels/<annotator>/<frame_id>.json files as tools/annotate (no model output is ever shown).
Images are served only from the allow-listed folders under downloads/ (ALLOWED_DIRS).
"""
import argparse
import importlib.util
import json
import os
import re
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALLOWED_DIRS = ("review", "results", "labels")
IMG_EXT = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"), "/det.js": ("det.js", "text/javascript; charset=utf-8")}
MAX_BODY = 1 << 20
LOCK = threading.Lock()


def _load_old():
    spec = importlib.util.spec_from_file_location("label_clusters_server", ROOT / "tools/label_clusters/server.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


OLD = _load_old()  # load_state, save_labels, CLASS_RE, ID_RE: same file formats as the old tool


def _load_annotate():
    spec = importlib.util.spec_from_file_location("annotate_server", ROOT / "tools/annotate/server.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ANN = _load_annotate()  # frame_ids, clean_label, ANNOTATOR_RE: same label files as tools/annotate (read by analysis/det_eval.py)


# ---------- images ----------
def safe_image(dl, rel):
    """Path of an image under one of the allow-listed folders of dl, else None (no traversal, no symlink escape)."""
    if not rel or "\0" in rel:
        return None
    try:
        p = (Path(dl) / rel).resolve()
    except (OSError, ValueError):
        return None
    if p.suffix.lower() not in IMG_EXT:
        return None
    for d in ALLOWED_DIRS:
        base = (Path(dl) / d).resolve()
        if base in p.parents:
            return p if p.is_file() else None
    return None


# ---------- questions and answers ----------
def load_questions(review):
    out = []
    for f in [Path(review) / "questions.json"] + sorted(Path(review).glob("questions_*.json")):
        if f.exists():
            out += json.loads(f.read_text())
    return out


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_answers(review):
    p = Path(review) / "answers.json"
    if not p.exists():
        return {}
    try:
        d = json.loads(p.read_text())
        if isinstance(d, dict):
            return d
    except ValueError:
        pass
    os.replace(p, p.with_name("answers.json.bad"))  # keep the broken file, start clean
    return {}


def save_answer(review, qid, answer, note):
    """Sets (or clears, when both are empty) one answer; returns the number of stored answers."""
    if not isinstance(qid, str) or not qid or len(qid) > 200:
        raise ValueError("bad id")
    answer, note = str(answer or ""), str(note or "")[:5000]
    with LOCK:
        a = load_answers(review)
        if answer or note:
            a[qid] = {"answer": answer, "note": note, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        else:
            a.pop(qid, None)
        _atomic_write(Path(review) / "answers.json", json.dumps(a, ensure_ascii=False, indent=1))
        return len(a)


# ---------- labelling ----------
def norm_cluster(c):
    return re.sub(r"^c", "s", c)


def _done(t):
    return bool(t["identity"] or t["status"])


def _state(data, cls):
    st = OLD.load_state(data, cls)
    for t in st:
        t["cluster"] = norm_cluster(t["cluster"])
    return st


def _save(data, cls, st):
    OLD.save_labels(data, cls, [{k: t[k] for k in ("log_dir", "camera", "track_id", "cluster", "identity", "status")}
                                for t in st])


def next_identity(st, cls):
    nums = [int(t["identity"][len(cls):]) for t in st if t["identity"].startswith(cls) and t["identity"][len(cls):].isdigit()]
    return f"{cls}{max(nums, default=0) + 1:02d}"


def clusters_of(st):
    cl = {}
    for t in st:
        cl.setdefault(t["cluster"], []).append(t)
    return cl


def queue(st):
    """Ids of clusters not yet fully labelled, biggest (most tracks) first."""
    todo = [(c, ts) for c, ts in clusters_of(st).items() if not all(_done(t) for t in ts)]
    todo.sort(key=lambda x: (-len(x[1]), x[0]))
    return [c for c, _ in todo]


def picker(st):
    """One face per assigned ID: first crop of the ID's track with most faces."""
    best = {}
    for t in st:
        if t["identity"] and t["crops"] and (t["identity"] not in best or t["n_faces"] > best[t["identity"]][0]["n_faces"]):
            best[t["identity"]] = (t, 0)
    n = {}
    for t in st:
        if t["identity"]:
            n[t["identity"]] = n.get(t["identity"], 0) + 1
    return [{"id": i, "crop": f"labels/{{cls}}/crops/{t['crops'][0]}", "tracks": n[i]} for i, (t, _) in sorted(best.items())]


def view(data, cls, cluster=None):
    st = _state(data, cls)
    cls_all = clusters_of(st)
    q = queue(st)
    total = len(cls_all)
    out = {"done": total - len(q), "total": total, "left": len(q), "cluster": None, "ids": [],
           "tracks_done": sum(_done(t) for t in st), "tracks_total": len(st)}
    cid = cluster if cluster in cls_all else (q[0] if q else None)
    if cid:
        ts = cls_all[cid]
        k = 4 if len(ts) <= 12 else 2 if len(ts) <= 30 else 1
        out["cluster"] = {"id": cid, "tracks": [
            {"log_dir": t["log_dir"], "camera": t["camera"], "track_id": t["track_id"], "n_faces": t["n_faces"],
             "identity": t["identity"], "status": t["status"],
             "crops": [f"labels/{cls}/crops/{c}" for c in _spread(t["crops"], k)]} for t in ts]}
    out["ids"] = [{**p, "crop": p["crop"].replace("{cls}", cls)} for p in picker(st)]
    return out


def _spread(items, k):
    if len(items) <= k:
        return items
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)] if k > 1 else items[:1]


def _undo_path(data, cls):
    return Path(data) / cls / "hub_undo.json"


def _push_undo(data, cls, action, cluster, old):
    p = _undo_path(data, cls)
    stack = json.loads(p.read_text()) if p.exists() else []
    stack.append({"action": action, "cluster": cluster, "old": old})
    _atomic_write(p, json.dumps(stack[-200:]))


def act(data, cls, action, cluster, identity=None, tracks=()):
    """Applies one labelling action to a cluster and saves labels.csv. Returns {"ok": True, "identity": ...}.

    action: new (next free ID), same (existing ID), split (tracks -> a new cluster), notstudent, skip.
    """
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    with LOCK:
        st = _state(data, cls)
        ts = clusters_of(st).get(cluster)
        if not ts:
            raise ValueError("unknown cluster")
        old = [{"key": [t["log_dir"], t["camera"], str(t["track_id"])], "cluster": t["cluster"],
                "identity": t["identity"], "status": t["status"]} for t in ts]
        res = {"ok": True}
        if action == "new":
            res["identity"] = ident = next_identity(st, cls)
            for t in ts:
                t["identity"], t["status"] = ident, ""
        elif action == "same":
            if identity not in {t["identity"] for t in st if t["identity"]}:
                raise ValueError("unknown ID")
            for t in ts:
                t["identity"], t["status"] = identity, ""
        elif action in ("notstudent", "skip"):
            for t in ts:
                t["identity"], t["status"] = "", "not_student" if action == "notstudent" else "unsure"
        elif action == "split":
            keys = {(k[0], k[1], str(k[2])) for k in tracks}
            sel = [t for t in ts if (t["log_dir"], t["camera"], str(t["track_id"])) in keys]
            if not sel or len(sel) >= len(ts):
                raise ValueError("choose some, not all, tracks")
            nums = [int(c[1:]) for c in clusters_of(st) if c[1:].isdigit()]
            new = f"s{max(nums, default=0) + 1:03d}"
            for t in sel:
                t["cluster"] = new
            old = [o for o in old if tuple(o["key"]) in {(t["log_dir"], t["camera"], str(t["track_id"])) for t in sel}]
            res["new_cluster"] = new
        else:
            raise ValueError("bad action")
        _save(data, cls, st)
        _push_undo(data, cls, action, cluster, old)
        return res


def back(data, cls):
    """Undoes the last action; returns the cluster to show again (or None)."""
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    with LOCK:
        p = _undo_path(data, cls)
        stack = json.loads(p.read_text()) if p.exists() else []
        if not stack:
            return None
        e = stack.pop()
        st = _state(data, cls)
        by = {(t["log_dir"], t["camera"], str(t["track_id"])): t for t in st}
        for o in e["old"]:
            t = by.get(tuple(o["key"]))
            if t:
                t["cluster"], t["identity"], t["status"] = o["cluster"], o["identity"], o["status"]
        _save(data, cls, st)
        _atomic_write(p, json.dumps(stack))
        return e["cluster"]


# ---------- detection annotation (tab 3) ----------
def det_progress(det, annotator):
    done = []
    for p in (Path(det) / "labels" / annotator).glob("*.json"):
        try:
            if json.loads(p.read_text()).get("reviewed"):
                done.append(p.stem)
        except (OSError, ValueError):
            pass
    return sorted(done)


def det_load(det, annotator, frame):
    p = Path(det) / "labels" / annotator / f"{frame}.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"frame_id": frame, "boxes": [], "reviewed": False}


def det_save(det, annotator, frame, obj):
    """Validates and writes one label file (same schema and path as tools/annotate); returns the stored dict."""
    lab = ANN.clean_label(obj, frame, annotator)
    _atomic_write(Path(det) / "labels" / annotator / f"{frame}.json", json.dumps(lab, indent=1))
    return lab


def class_list(data):
    return sorted(p.parent.name for p in Path(data).glob("*/clusters.csv"))


# ---------- http ----------
def make_handler(dl):
    dl = Path(dl)
    review, labels, det = dl / "review", dl / "labels", dl / "det_annot"
    det_ids = ANN.frame_ids(det) if det.is_dir() else []

    def det_args(q):
        a, fr = q.get("annotator", ""), q.get("frame", "")
        if not ANN.ANNOTATOR_RE.match(a) or fr not in det_ids:
            raise ValueError("bad annotator or frame")
        return a, fr

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body=b"", ctype="application/json", cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def js(self, obj, code=200):
            self.send(code, json.dumps(obj, ensure_ascii=False).encode())

        def body(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                raise ValueError("too big")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in STATIC:
                    name, ct = STATIC[u.path]
                    return self.send(200, (HERE / name).read_bytes(), ct)
                if u.path.startswith("/img/"):
                    p = safe_image(dl, unquote(u.path[5:]))
                    if p:
                        return self.send(200, p.read_bytes(), IMG_EXT[p.suffix.lower()], "max-age=3600")
                    return self.send(404, b"not found", "text/plain")
                if u.path == "/api/det/frames":
                    return self.js(det_ids)
                if u.path == "/api/det/progress":
                    if not ANN.ANNOTATOR_RE.match(q.get("annotator", "")):
                        raise ValueError("bad annotator")
                    return self.js({"reviewed": det_progress(det, q["annotator"])})
                if u.path == "/api/det/label":
                    return self.js(det_load(det, *det_args(q)))
                m = re.match(r"^/det/frames/([A-Za-z0-9_-]+)\.jpg$", u.path)
                if m and m.group(1) in det_ids and (det / "frames" / f"{m.group(1)}.jpg").is_file():
                    return self.send(200, (det / "frames" / f"{m.group(1)}.jpg").read_bytes(), "image/jpeg", "max-age=3600")
                if u.path.startswith("/det/"):
                    return self.send(404, b"not found", "text/plain")
                if u.path == "/api/questions":
                    return self.js(load_questions(review))
                if u.path == "/api/answers":
                    return self.js(load_answers(review))
                if u.path == "/api/label/classes":
                    return self.js(class_list(labels))
                if u.path == "/api/label/next":
                    c = q.get("cls", "")
                    if c not in class_list(labels):
                        return self.js({"error": "bad class"}, 400)
                    return self.js(view(labels, c, q.get("cluster")))
            except (ValueError, OSError) as e:
                return self.js({"error": str(e)}, 400)
            self.send(404, b"not found", "text/plain")

        def do_PUT(self):
            u = urlparse(self.path)
            try:
                b = self.body()
                if u.path == "/api/det/label":
                    a, fr = det_args({k: v[0] for k, v in parse_qs(u.query).items()})
                    det_save(det, a, fr, b)
                    return self.js({"ok": True})
                if u.path == "/api/answer":
                    n = save_answer(review, b.get("id"), b.get("answer"), b.get("note"))
                    return self.js({"ok": True, "n": n})
            except (ValueError, KeyError, TypeError, OSError, AttributeError) as e:
                return self.js({"error": str(e)}, 400)
            self.js({"error": "bad request"}, 400)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                b = self.body()
                c = b.get("cls", "")
                if c not in class_list(labels):
                    return self.js({"error": "bad class"}, 400)
                if u.path == "/api/label/act":
                    r = act(labels, c, b.get("action"), b.get("cluster"), b.get("identity"), b.get("tracks") or ())
                    return self.js(r)
                if u.path == "/api/label/back":
                    return self.js({"ok": True, "cluster": back(labels, c)})
            except (ValueError, KeyError, TypeError, OSError) as e:
                return self.js({"error": str(e)}, 400)
            self.js({"error": "bad request"}, 400)

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--downloads", default=str(ROOT / "downloads"))
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.downloads))
    print(f"review hub on http://127.0.0.1:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
