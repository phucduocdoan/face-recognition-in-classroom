"""Review hub: one local page for every review task (stdlib only, 127.0.0.1 only).

  .venv/bin/python tools/review_hub/server.py [--port 8890]
Tab 1 (questions): cards built from downloads/review/questions.json (+ downloads/review/questions_*.json),
  made by scripts/make_review_questions.py. Answers autosave to downloads/review/answers.json.
Tab 2 (labelling): one cluster at a time for downloads/labels/<class>/; reads and writes the same
  clusters.csv / labels.csv as tools/label_clusters (its load_state / save_labels are reused).
Tab 3 (detection boxes): the 144-frame annotation set in downloads/det_annot/; same labels/<annotator>/<frame_id>.json
  files as tools/annotate. Blind (no model output) unless the annotator name ends in "_assisted": then an unsaved frame
  starts from the SCRFD prefill plus the AI review, and each saved box records its origin.
Tab 2 also has a merge review ("Gộp người": one anchor ID with all its candidate IDs (cosine >= 0.55) per step,
  answers in labels/<class>/merge_answers.csv; the older one-pair API /api/label/merge still works) and a review view ("Đã gán": assigned IDs, unsure / not-student clusters; unlabel, merge, unsure with undo).
Tab 2 "Nhóm đề xuất" (/api/label/propose): groups of IDs that are probably one person (analysis/propose_persons.py),
  one group per step, confirmed / refused as one undo step; same merge_answers.csv.
Tab 2 "Ghép buổi" (/api/label/link): one question per ID absent from the class's first session, "which of the 5
  closest first-session IDs is this, or none?"; answers in labels/<class>/link_answers.csv, optional hint from
  labels/<class>/ai_trial/link_suggestions.csv.
Suggestions in tab 2: if downloads/labels/<class>/track_emb.npz exists (analysis.track_cluster --emb_only), the
  cluster view lists the 3 already-labelled IDs closest by cosine (numpy is imported only for this; no npz = no suggestions).
Tab 4 ("Lớp học"): are these sessions the same class? Frames from tools/class_overview.py (preview/classes/ only,
  served under /cls/); answers in labels/class_confirm.csv.
IDs that only ever show a side view (analysis/face_pose.py -> labels/<class>/face_pose*.csv) are left out of "Ghép
buổi" (test ID and candidates) and "Nhóm đề xuất" unless the page asks for all (all=1); nothing is deleted.
Images are served only from the allow-listed folders under downloads/ (ALLOWED_DIRS).
Requests must name Host 127.0.0.1:<port> or localhost:<port>; writes must be Content-Type application/json.
Writers take labels/<class>/.lock (flock), so tools/review_hub/auto_label.py cannot interleave with a save; still,
stop the hub before running it (an open page shows the old labels until reloaded).
"""
import argparse
import contextlib
import csv
import fcntl
import hashlib
import importlib.util
import io
import json
import math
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
LOCK = threading.RLock()
_HELD = set()  # lock files this process holds (only touched under LOCK)


@contextlib.contextmanager
def locked(data, cls):
    """One writer of a class at a time: threads of this process (LOCK) and other processes such as auto_label.py
    (flock on <data>/<cls>/.lock). Reentrant."""
    with LOCK:
        p = Path(data) / cls / ".lock"
        if p in _HELD or not p.parent.is_dir():
            yield
            return
        with open(p, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            _HELD.add(p)
            try:
                yield
            finally:
                _HELD.discard(p)


def static_version():
    """Short hash of the page files: put in the script/css URLs of index.html (so a changed file is never served from
    the browser cache) and in /api/version (so a tab opened before an update can tell it is stale)."""
    h = hashlib.md5()
    for name, _ in STATIC.values():
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:10]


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


def _class_dates(cls):
    """Sessions of a class, earliest first (analysis/track_cluster.CLASSES; imports cv2/pandas, so only when asked)."""
    spec = importlib.util.spec_from_file_location("track_cluster", ROOT / "analysis/track_cluster.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if cls not in m.CLASSES:
        raise ValueError(f"class {cls} has no sessions in analysis/track_cluster.CLASSES")
    return sorted(m.CLASSES[cls])


def _load_propose():
    spec = importlib.util.spec_from_file_location("propose_persons", ROOT / "analysis/propose_persons.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # imports numpy: only loaded when proposals are asked for
    return m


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


# ---------- class confirmation ("Lớp học") ----------
CONFIRM_COLS = ("item", "answer", "sessions_excluded", "note", "time")
CLASS_ANSWERS = ("yes", "no", "unsure")
SESSION_ANSWERS = ("X", "Y", "Z", "W", "class_1", "none", "unsure")
CLASS1 = "2025-07-15_evening"  # the paper's class
FRAME_RE = re.compile(r"[A-Za-z0-9_-]+\.jpg")


def safe_frame(dl, name):
    """A frame directly inside dl/preview/classes, else None (no sub-path, no traversal, no symlink escape)."""
    if not FRAME_RE.fullmatch(name):
        return None
    base = (Path(dl) / "preview" / "classes").resolve()
    p = (base / name).resolve()
    return p if p.parent == base and p.suffix == ".jpg" and p.is_file() else None


def _class_sessions():
    spec = importlib.util.spec_from_file_location("class_overview", ROOT / "tools/class_overview.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.CLASSES


def load_confirm(labels):
    p = Path(labels) / "class_confirm.csv"
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8") as f:
        return {r["item"]: r for r in csv.DictReader(f)}


def confirm_view(dl):
    """One question per proposed class (X, Y, Z, W), then one per remaining session."""
    dl = Path(dl)
    mf = dl / "preview" / "classes" / "frames.json"
    if not mf.exists():
        return {"cameras": [], "items": []}
    man = json.loads(mf.read_text())
    frames, cameras = man["sessions"], man["cameras"]
    rp = dl / "results" / "recurrence" / "recurrence_assignment.csv"
    rec = {}
    if rp.exists():
        with open(rp, newline="", encoding="utf-8") as f:
            rec = {r["session"]: {c: float(r[c]) for c in ("X", "Y", "Z", "W", "class_1") if r.get(c)} for r in csv.DictReader(f)}
    classes = dict(_class_sessions())
    enroll = {c: next(s for s, role in ss if role == "enroll") for c, ss in classes.items()}
    enroll["class_1"] = CLASS1

    def row(session, role, pct=None):
        cams = frames.get(session, {})
        return {"session": session, "role": role, "rec": pct, "cams": [cams.get(serial) for serial, _ in cameras]}

    saved = load_confirm(dl / "labels")
    items = []
    for c, sessions in classes.items():
        items.append({"item": c, "type": "class", "options": list(CLASS_ANSWERS),
                      "rows": [row(s, role, None if role == "enroll" else rec.get(s, {}).get(c)) for s, role in sessions]})
    used = {s for ss in classes.values() for s, _ in ss} | {CLASS1}
    for s in sorted(set(frames) - used):
        pct = rec.get(s, {})
        best = max(pct, key=pct.get) if pct else None
        items.append({"item": s, "type": "session", "options": list(SESSION_ANSWERS), "rec": pct, "best": best,
                      "rows": ([row(enroll[best], "mốc " + best)] if best else []) + [row(s, "buổi cần hỏi")],
                      "others": [row(enroll[c], "mốc " + c) for c in ("X", "Y", "Z", "W", "class_1") if c != best]})
    for it in items:
        a = saved.get(it["item"], {})
        it.update(answer=a.get("answer", ""), note=a.get("note", ""),
                  excluded=[x for x in a.get("sessions_excluded", "").split(";") if x])
    return {"cameras": [label for _, label in cameras], "items": items}


def save_confirm(dl, item, answer, excluded=(), note=""):
    """Overwrites the row of one item in labels/class_confirm.csv (removes it when everything is empty)."""
    items = {it["item"]: it for it in confirm_view(dl)["items"]}
    it = items.get(item) if isinstance(item, str) else None
    if it is None:
        raise ValueError("bad item")
    answer, note = str(answer or ""), str(note or "")[:5000]
    if answer and answer not in it["options"]:
        raise ValueError("bad answer")
    sessions = [r["session"] for r in it["rows"]] if it["type"] == "class" else []
    excluded = list(excluded or ())
    if any(x not in sessions for x in excluded):
        raise ValueError("bad session")
    labels = Path(dl) / "labels"
    with LOCK:
        rows = load_confirm(labels)
        if answer or note or excluded:
            rows[item] = {"item": item, "answer": answer, "sessions_excluded": ";".join(s for s in sessions if s in excluded),
                          "note": note, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        else:
            rows.pop(item, None)
        buf = io.StringIO()
        w = csv.DictWriter(buf, CONFIRM_COLS)
        w.writeheader()
        # page order first, then rows of items the page no longer lists (kept, never dropped)
        w.writerows([rows[k] for k in items if k in rows] + [r for k, r in rows.items() if k not in items])
        _atomic_write(labels / "class_confirm.csv", buf.getvalue())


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
    with os.fdopen(fd, "wb" if isinstance(text, bytes) else "w") as f:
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
    _EMB.pop((str(data), cls), None)  # identity means are rebuilt on the next view
    OLD.save_labels(data, cls, [{k: t[k] for k in ("log_dir", "camera", "track_id", "cluster", "identity", "status")}
                                for t in st])


def next_identity(st, cls):
    nums = [int(t["identity"][len(cls):]) for t in st if t["identity"].startswith(cls) and t["identity"][len(cls):].isdigit()]
    return f"{cls}{max(nums, default=0) + 1:02d}"


def retired_ids(data, cls):
    """IDs named in merge_answers.csv, as next_identity rows: a merged-away number is never given out again."""
    return ([{"identity": r[k]} for r in load_merge_answers(data, cls).values() for k in ("id_a", "id_b")]
            + [{"identity": r[k]} for r in load_link_answers(data, cls).values() for k in ("test_id", "cand_id")])


def clusters_of(st):
    cl = {}
    for t in st:
        cl.setdefault(t["cluster"], []).append(t)
    return cl


MIN_TRACKS = 3  # clusters with fewer tracks are not asked (unless a split made or changed them)


def _orig_sizes(data, cls):
    """{cluster id: track count} as clustered automatically (clusters.csv), ids normalised like the hub's."""
    n = {}
    for r in OLD.read_csv(Path(data) / cls / "clusters.csv"):
        c = norm_cluster(r["cluster"])
        n[c] = n.get(c, 0) + 1
    return n


def _asked(c, ts, orig):
    """A cluster is asked when it has >= MIN_TRACKS tracks, or a split created it or changed its size."""
    return len(ts) >= MIN_TRACKS or orig.get(c) != len(ts)


def queue(st, orig=None):
    """Ids of clusters to ask: not yet fully labelled, big enough (see _asked), biggest (most tracks) first.
    orig=None asks every unlabelled cluster."""
    todo = [(c, ts) for c, ts in clusters_of(st).items()
            if not all(_done(t) for t in ts) and (orig is None or _asked(c, ts, orig))]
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


_EMB = {}  # (data, cls) -> (signature, {track key: unit vector} or None, {identity: [sum vector, n]})


def _sig(*paths):
    out = []
    for p in paths:
        try:
            s = Path(p).stat()
            out.append((s.st_mtime_ns, s.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def _identity_sums(data, cls, st):
    """(track embeddings, per-identity [sum of track embeddings, count]); cached, rebuilt when labels.csv or
    track_emb.npz changes (so after every save) or after _save/back. Embeddings is None without a usable npz."""
    npz, lab = Path(data) / cls / "track_emb.npz", Path(data) / cls / "labels.csv"
    key, sig = (str(data), cls), _sig(npz, lab)
    hit = _EMB.get(key)
    if hit and hit[0] == sig:
        return hit[1], hit[2]
    emb, sums = None, {}
    try:
        import numpy as np
        with np.load(npz, allow_pickle=False) as z:
            emb = {(str(a), str(b), int(c)): v for a, b, c, v in zip(z["log_dir"], z["camera"], z["track_id"], z["emb"])}
        for t in st:
            v = emb.get((t["log_dir"], t["camera"], t["track_id"]))
            if t["identity"] and v is not None:
                s = sums.setdefault(t["identity"], [np.zeros_like(v), 0])
                s[0] = s[0] + v
                s[1] += 1
    except Exception:  # no npz, no numpy or a broken file: no suggestions, never an error
        emb, sums = None, {}
    _EMB[key] = (sig, emb, sums)
    return emb, sums


def _rank(data, cls, st, ts):
    """([(cosine, identity, tracks)] best first, ids of ts's tracks that have an embedding): every already-labelled
    ID against the mean of the tracks ts. The tracks ts are left out of every identity mean. ([], set()) when
    nothing can be ranked (no npz, no numpy, nobody labelled, no embedding for ts)."""
    emb, sums = _identity_sums(data, cls, st)
    if not emb or not sums:
        return [], set()
    import numpy as np
    own = [(t, emb[(t["log_dir"], t["camera"], t["track_id"])]) for t in ts if (t["log_dir"], t["camera"], t["track_id"]) in emb]
    if not own:
        return [], set()
    m = np.sum([v for _, v in own], 0)
    if not np.linalg.norm(m):
        return [], set()
    m = m / np.linalg.norm(m)
    own_keys = {id(t) for t, _ in own}
    res = []
    for ident, (s, cnt) in sums.items():
        for t, v in own:
            if t["identity"] == ident:
                s, cnt = s - v, cnt - 1
        norm = np.linalg.norm(s)
        if cnt > 0 and norm > 1e-9:
            res.append((float(m @ (s / norm)), ident, cnt))
    res.sort(key=lambda r: -r[0])
    return res, own_keys


def suggest(data, cls, st, ts, n=3, k=4):
    """The n already-labelled IDs whose mean embedding is closest (cosine) to the mean of the cluster's tracks ts.
    Each: {"id", "score", "tracks", "crops", "sessions"}: up to k crops from different tracks, round-robin over
    sessions; sessions = [{"log_dir", "crops"}] up to 4 crops per session (for the early "is this X?" question).
    Returns [] when nothing can be suggested."""
    res, own_keys = _rank(data, cls, st, ts)
    out = []
    for score, ident, cnt in res[:n]:
        by = {}
        for t in sorted((t for t in st if t["identity"] == ident and t["crops"] and id(t) not in own_keys),
                        key=lambda t: -t["n_faces"]):
            by.setdefault(t["log_dir"], []).append(t)
        sess = [{"log_dir": s, "crops": [f"labels/{cls}/crops/{t['crops'][0]}" for t in by[s][:4]]} for s in sorted(by)]
        pick, lists = [], [list(by[s]) for s in sorted(by)]
        while len(pick) < k and any(lists):
            for lst in lists:
                if lst and len(pick) < k:
                    pick.append(lst.pop(0))
        out.append({"id": ident, "score": round(score, 3), "tracks": cnt,
                    "crops": [f"labels/{cls}/crops/{t['crops'][0]}" for t in pick],
                    "sessions": sess})
    return out


def ranked_ids(data, cls, st, ts, exclude=None):
    """The picker list (one face per assigned ID, see picker) sorted by cosine to the tracks ts, best first; each item
    has "score" (None when it cannot be ranked: those come last, by ID). Without embeddings: plain ID order."""
    res, _ = _rank(data, cls, st, ts)
    sc = {i: round(s, 3) for s, i, _ in res}
    out = [{**p, "crop": p["crop"].replace("{cls}", cls), "score": sc.get(p["id"])} for p in picker(st) if p["id"] != exclude]
    out.sort(key=lambda p: (p["score"] is None, -(p["score"] or 0), p["id"]))
    return out


def view(data, cls, cluster=None, skip=()):
    """skip: cluster ids the user put off ("Để sau"); the default cluster is the first queued one not in skip
    (if every queued one is skipped, the queue restarts). Nothing is written."""
    st = _state(data, cls)
    cls_all = clusters_of(st)
    orig = _orig_sizes(data, cls)
    q = queue(st, orig)
    total = len(cls_all)
    undone = sum(not all(_done(t) for t in ts) for ts in cls_all.values())
    out = {"done": total - undone, "total": total, "left": len(q), "small": undone - len(q), "cluster": None, "ids": [],
           "tracks_done": sum(_done(t) for t in st), "tracks_total": len(st)}
    skip = list(skip)
    fresh = [c for c in q if c not in skip]
    if not fresh and skip:  # everything was put off: start over, but not on the one just put off
        fresh = [c for c in q if c != skip[-1]] or q
    cid = cluster if cluster in cls_all else (fresh[0] if fresh else None)
    if cid:
        ts = cls_all[cid]
        k = 4 if len(ts) <= 12 else 2 if len(ts) <= 30 else 1
        out["cluster"] = {"id": cid, "done": all(_done(t) for t in ts), "tracks": [_track_json(cls, t, k) for t in ts]}
    order = [c for c, _ in sorted(cls_all.items(), key=lambda x: (-len(x[1]), x[0]))]
    out["order"], out["queue"] = order, q  # all clusters (biggest first) and the asked ones, same sort
    out["pos"] = order.index(cid) + 1 if cid else 0
    out["suggest"] = suggest(data, cls, st, cls_all[cid]) if cid else []
    out["ids"] = ranked_ids(data, cls, st, cls_all[cid]) if cid else ranked_ids(data, cls, st, [])
    return out


def _track_json(cls, t, k):
    return {"log_dir": t["log_dir"], "camera": t["camera"], "track_id": t["track_id"], "n_faces": t["n_faces"],
            "identity": t["identity"], "status": t["status"],
            "crops": [f"labels/{cls}/crops/{c}" for c in _spread(t["crops"], k)]}


def _best_crop(cls, ts):
    best = max((t for t in ts if t["crops"]), key=lambda t: t["n_faces"], default=None)
    return f"labels/{cls}/crops/{best['crops'][0]}" if best else None


def assigned(data, cls):
    """Review lists: {"people": [{id, tracks, sessions, crop}], "flagged": [{cluster, status, tracks, sessions, crop}]}.
    flagged = tracks marked unsure / not_student, grouped by cluster. Nothing is written."""
    st = _state(data, cls)
    people, flagged = {}, {}
    for t in st:
        if t["identity"]:
            people.setdefault(t["identity"], []).append(t)
        elif t["status"]:
            flagged.setdefault((t["cluster"], t["status"]), []).append(t)

    def card(ts):
        return {"tracks": len(ts), "sessions": sorted({t["log_dir"] for t in ts}), "crop": _best_crop(cls, ts)}
    return {"people": [{"id": i, **card(ts)} for i, ts in sorted(people.items())],
            "flagged": [{"cluster": c, "status": s, **card(ts)} for (s, c), ts in sorted((k[::-1], v) for k, v in flagged.items())]}


def person(data, cls, identity, k=3):
    """All tracks of one ID (same track format as view's cluster), for the review page."""
    st = _state(data, cls)
    mine = [t for t in st if t["identity"] == identity]
    return {"id": identity, "tracks": [_track_json(cls, t, k) for t in mine],
            "ids": ranked_ids(data, cls, st, mine, exclude=identity)}  # merge picker: other IDs, closest first


def _spread(items, k):
    if len(items) <= k:
        return items
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)] if k > 1 else items[:1]


def _undo_path(data, cls):
    return Path(data) / cls / "hub_undo.json"


def _push_undo(data, cls, action, cluster, old, prev=None, link_prev=None):
    """prev = what _record_answers returned, when the step also wrote merge answers: undo puts those rows back."""
    p = _undo_path(data, cls)
    stack = json.loads(p.read_text()) if p.exists() else []
    stack.append({"action": action, "cluster": cluster, "old": old, **({"prev": prev} if prev is not None else {}),
                  **({"link_prev": link_prev} if link_prev is not None else {})})
    _atomic_write(p, json.dumps(stack[-200:]))


def act(data, cls, action, cluster, identity=None, tracks=()):
    """Applies one labelling action to a cluster and saves labels.csv. Returns {"ok": True, "identity": ...}.

    action: new (next free ID), same (existing ID), split (tracks -> a new cluster), notstudent, skip,
    unlabel (clears ID and status of the whole cluster).
    """
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    with locked(data, cls):
        st = _state(data, cls)
        ts = clusters_of(st).get(cluster)
        if not ts:
            raise ValueError("unknown cluster")
        old = [{"key": [t["log_dir"], t["camera"], str(t["track_id"])], "cluster": t["cluster"],
                "identity": t["identity"], "status": t["status"]} for t in ts]
        res = {"ok": True}
        if action == "new":
            res["identity"] = ident = next_identity(st + retired_ids(data, cls), cls)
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
        elif action == "unlabel":  # back to unlabelled (the cluster is asked again)
            for t in ts:
                t["identity"], t["status"] = "", ""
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


def _tk(t):
    return (t["log_dir"], t["camera"], str(t["track_id"]))


def act_person(data, cls, op, identity, tracks=(), target=None, _collect=None):
    """Fixes one assigned ID. op: unlabel (tracks of this ID -> unlabelled; tracks that are only part of their
    cluster move to a new cluster so the rest keep their ID when the cluster is asked again), merge (every track of
    identity gets the existing ID target), unsure (every track of identity -> unsure). Undo: back().
    _collect: a list; when given no undo step is pushed, the old values are appended to it (the caller pushes one
    undo step for several operations, see merge_group_answer)."""
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    with locked(data, cls):
        st = _state(data, cls)
        mine = [t for t in st if identity and t["identity"] == identity]
        if not mine:
            raise ValueError("unknown ID")
        res = {"ok": True}
        if op == "unlabel":
            keys = {(k[0], k[1], str(k[2])) for k in tracks}
            sel = [t for t in mine if _tk(t) in keys]
            if not sel or len(sel) != len(keys):
                raise ValueError("tracks are not all of this ID")
            changed = sel
        elif op in ("merge", "unsure"):
            if op == "merge" and (target == identity or target not in {t["identity"] for t in st if t["identity"]}):
                raise ValueError("unknown target ID")
            changed = mine
        else:
            raise ValueError("bad action")
        old = [{"key": list(_tk(t)), "cluster": t["cluster"], "identity": t["identity"], "status": t["status"]} for t in changed]
        first = changed[0]["cluster"]
        if op == "unlabel":
            by = {}
            for t in changed:
                by.setdefault(t["cluster"], []).append(t)
            for c, g in by.items():
                whole = len(g) == len(clusters_of(st)[c])
                if not whole:
                    nums = [int(x[1:]) for x in clusters_of(st) if x[1:].isdigit()]
                    new = f"s{max(nums, default=0) + 1:03d}"
                    for t in g:
                        t["cluster"] = new
                    res.setdefault("new_clusters", []).append(new)
                for t in g:
                    t["identity"], t["status"] = "", ""
        elif op == "merge":
            for t in changed:
                t["identity"] = target
        else:
            for t in changed:
                t["identity"], t["status"] = "", "unsure"
        _save(data, cls, st)
        if _collect is None:
            _push_undo(data, cls, "person_" + op, first, old)
        else:
            _collect.extend(old)
        return res


def back(data, cls, expect=None):
    """Undoes the last action; returns the cluster to show again (or None)."""
    return _back(data, cls, expect)[0]


# action kind -> the view it was made in, for the refusal message
VIEW_OF = {**dict.fromkeys(("new", "same", "split", "notstudent", "skip", "unlabel"), "Hỏi có/không"),
           **dict.fromkeys(("person_unlabel", "person_merge", "person_unsure"), "Đã gán"),
           **dict.fromkeys(("group", "pair_yes", "pair_no", "pair_unsure"), "Gộp người"), "proposal": "Nhóm đề xuất",
           **dict.fromkeys(("link", "link_none", "link_unsure", "link_later"), "Ghép buổi")}


def _back(data, cls, expect=None):
    """(cluster, action) of the undone step, (None, None) when there is nothing to undo. Merge answers written by the
    step are put back as they were (none before: removed, so the pair is asked again).
    expect: action kinds the calling view may undo; the one stack is shared by all views, so a top step of another
    kind is refused (ValueError, nothing changed)."""
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    with locked(data, cls):
        p = _undo_path(data, cls)
        stack = json.loads(p.read_text()) if p.exists() else []
        if not stack:
            return None, None
        e = stack.pop()
        if expect is not None and (not isinstance(expect, list) or e["action"] not in expect):
            raise ValueError(f"Bước gần nhất làm ở mục \"{VIEW_OF.get(e['action'], e['action'])}\": sang mục đó để hoàn tác. "
                             "Chưa thay đổi gì.")
        st = _state(data, cls)
        by = {(t["log_dir"], t["camera"], str(t["track_id"])): t for t in st}
        for o in e["old"]:
            t = by.get(tuple(o["key"]))
            if t:
                t["cluster"], t["identity"], t["status"] = o["cluster"], o["identity"], o["status"]
        _save(data, cls, st)
        _atomic_write(p, json.dumps(stack))
        if "link_prev" in e:
            _restore_link(data, cls, *e["link_prev"])
        if "prev" in e:
            _restore_answers(data, cls, e["prev"])
        else:  # steps written before "prev" was kept
            for pr in ([e["pair"]] if e.get("pair") else []) + (e.get("pairs") or []):
                _drop_answer(data, cls, pr)
        return e["cluster"], e["action"]


# ---------- merge review ("Gộp người") ----------
MERGE_MIN = 0.55  # candidate pairs: cosine of the two identity means >= this (the "hơi giống" cut of the page)
CLASH_FRAMES = 3  # two IDs with tracks sharing >= this many frames of one clip cannot be one person
ANSWERS = ("yes", "no", "unsure")
ANS_COLS = ("id_a", "id_b", "answer", "cosine", "time")
_FRAMES = {}  # clip csv path -> (signature, {track_id: set of frames})


def _pair(a, b):
    return tuple(sorted((a, b)))


def load_merge_answers(data, cls):
    """{(id_a, id_b) sorted: row} from merge_answers.csv (empty when the file does not exist)."""
    return {_pair(r["id_a"], r["id_b"]): r for r in OLD.read_csv(Path(data) / cls / "merge_answers.csv")}


def _write_merge_answers(data, cls, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, ANS_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows([{k: r[k] for k in ANS_COLS} for r in rows.values()])
    _atomic_write(Path(data) / cls / "merge_answers.csv", buf.getvalue())


def _record_answer(data, cls, a, b, answer, cosine):
    with LOCK:
        rows = load_merge_answers(data, cls)
        rows[_pair(a, b)] = {"id_a": min(a, b), "id_b": max(a, b), "answer": answer,
                             "cosine": "" if cosine is None else f"{cosine:.4f}", "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write_merge_answers(data, cls, rows)


def _record_answers(data, cls, items):
    """items: [(id_a, id_b, answer, cosine)], one file write for all of them. Returns [[[id_a, id_b], row before or
    None], ...] for the undo step."""
    with locked(data, cls):
        rows = load_merge_answers(data, cls)
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        prev = []
        for a, b, answer, cosine in items:
            prev.append([list(_pair(a, b)), rows.get(_pair(a, b))])
            rows[_pair(a, b)] = {"id_a": min(a, b), "id_b": max(a, b), "answer": answer,
                                 "cosine": "" if cosine is None else f"{cosine:.4f}", "time": now}
        _write_merge_answers(data, cls, rows)
        return prev


def _restore_answers(data, cls, prev):  # caller holds the lock
    rows = load_merge_answers(data, cls)
    for pair, row in reversed(prev):
        if row is None:
            rows.pop(_pair(*pair), None)
        else:
            rows[_pair(*pair)] = row
    _write_merge_answers(data, cls, rows)


@contextlib.contextmanager
def _all_or_nothing(data, cls):
    """A multi-step operation under the class lock: on any error labels, answers and the undo stack are put back."""
    with locked(data, cls):
        files = [Path(data) / cls / n for n in ("labels.csv", "merge_answers.csv", "link_answers.csv", "hub_undo.json")]
        read = lambda p: p.read_bytes() if p.exists() else None
        before = [read(p) for p in files]
        try:
            yield
        except BaseException:
            for p, b in zip(files, before):
                if read(p) != b:
                    p.unlink() if b is None else _atomic_write(p, b)
            _EMB.pop((str(data), cls), None)
            raise


def _answered_keys(rows):
    """(rep, keys): the rule that maps old answers through merges. Every "yes" row joins its two IDs into one
    person (union-find, smallest ID is the representative), so an ID that was merged away is the same person as the
    ID it went into. A pair of current IDs (A, B) counts as answered when some row, with its two IDs mapped to their
    persons, has the same two persons: an answer about A and B stays valid for any merged ID containing them.
    Merges made outside the merge review (tab "Đã gán") write no row and are not followed."""
    parent = {}

    def rep(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for r in rows.values():
        if r["answer"] == "yes":
            ra, rb = rep(r["id_a"]), rep(r["id_b"])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return rep, {_pair(rep(r["id_a"]), rep(r["id_b"])) for r in rows.values()}


def _drop_answer(data, cls, pair):  # caller holds LOCK
    rows = load_merge_answers(data, cls)
    if rows.pop(_pair(*pair), None) is not None:
        _write_merge_answers(data, cls, rows)


def _unit_means(data, cls, st):
    """{identity: L2-normalised mean of its track embeddings} (same cache as the suggestions); {} without an npz."""
    emb, sums = _identity_sums(data, cls, st)
    if not emb:
        return {}
    import numpy as np
    out = {}
    for i, (s, n) in sums.items():
        norm = np.linalg.norm(s)
        if n > 0 and norm > 1e-9:
            out[i] = s / norm
    return out


def _clip_frames(logs, log_dir, camera):
    """{track_id: set of frame numbers} of one clip, from its logs csv (cached; {} when the csv is missing)."""
    p = Path(logs) / log_dir / f"{camera}.csv"
    sig = _sig(p)
    hit = _FRAMES.get(str(p))
    if hit and hit[0] == sig:
        return hit[1]
    fr = {}
    try:
        for r in OLD.read_csv(p):
            fr.setdefault(int(r["track_id"]), set()).add(int(r["frame"]))
    except (KeyError, ValueError):
        fr = {}
    _FRAMES[str(p)] = (sig, fr)
    return fr


def _clash(logs, ta, tb):
    """True when a track of ta and a track of tb are in the same clip (same session and camera, so the same time
    axis) and share >= CLASH_FRAMES frames: two faces in one frame are two people. Different cameras are never
    compared (their views overlap, one person can be on two cameras at once)."""
    if logs is None:
        return False
    cams = {(t["log_dir"], t["camera"]) for t in ta} & {(t["log_dir"], t["camera"]) for t in tb}
    for ld, cam in sorted(cams):
        fr = _clip_frames(logs, ld, cam)
        ids_a = {t["track_id"] for t in ta if (t["log_dir"], t["camera"]) == (ld, cam)}
        ids_b = {t["track_id"] for t in tb if (t["log_dir"], t["camera"]) == (ld, cam)}
        if any(len(fr.get(x, set()) & fr.get(y, set())) >= CLASH_FRAMES for x in ids_a for y in ids_b):
            return True
    return False


def _sim_ctx(data, cls, st):
    """(ids, S, tracks by ID): S[i][j] = cosine of the means of ids[i], ids[j]; None with fewer than 2 IDs with vectors."""
    means = _unit_means(data, cls, st)
    ids = sorted(means)
    if len(ids) < 2:
        return None
    import numpy as np
    M = np.stack([means[i] for i in ids])
    tr = {}
    for t in st:
        if t["identity"] in means:
            tr.setdefault(t["identity"], []).append(t)
    return ids, M @ M.T, tr


def merge_thr(v, default=MERGE_MIN):
    """Cut for the group view: float, default MERGE_MIN (or default), clamped to [0.3, 0.9]; junk gives the default."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return default if x != x else min(0.9, max(0.3, x))


def merge_candidates(data, cls, st=None, logs=None, thr=MERGE_MIN):
    """Pairs of labelled IDs whose mean embeddings have cosine >= thr (default MERGE_MIN) and that have no answer yet (answers are
    mapped through earlier merges, see _answered_keys):
    [{"id_a", "id_b", "cosine", "tracks_a", "tracks_b", "clash"}], same-clip clashes last, then highest cosine first.
    Recomputed from labels.csv on every call, so a pair involving a merged ID comes back with the new mean."""
    st = _state(data, cls) if st is None else st
    ctx = _sim_ctx(data, cls, st)
    if ctx is None:
        return []
    import numpy as np
    ids, S, tr = ctx
    rep, keys = _answered_keys(load_merge_answers(data, cls))
    out = []
    for i, j in zip(*np.where(np.triu(S >= thr, 1))):
        a, b = ids[i], ids[j]
        if _pair(rep(a), rep(b)) not in keys:
            out.append({"id_a": a, "id_b": b, "cosine": float(S[i, j]), "tracks_a": len(tr[a]), "tracks_b": len(tr[b]),
                        "clash": _clash(logs, tr[a], tr[b])})
    out.sort(key=lambda p: (p["clash"], -p["cosine"], p["id_a"], p["id_b"]))
    return out


def merge_direction(p):
    """(drop, keep): the ID with fewer tracks goes into the one with more; a tie keeps the lower ID."""
    return (p["id_b"], p["id_a"]) if p["tracks_a"] >= p["tracks_b"] else (p["id_a"], p["id_b"])


def _person_rows(cls, ts, k=4):
    by = {}
    for t in ts:
        by.setdefault(t["log_dir"], []).append(t)
    return [{"log_dir": ld, "tracks": len(l),
             "crops": [f"labels/{cls}/crops/{t['crops'][0]}" for t in sorted((t for t in l if t["crops"]), key=lambda t: -t["n_faces"])[:k]]}
            for ld, l in sorted(by.items())]


def merge_view(data, cls, skip=(), logs=None):
    """{"answered", "left", "n", "skipped", "pair"}: the first candidate not in skip ("A|B" strings put off with "Để sau";
    if all are put off the queue restarts, not on the last one) with both people's session rows (up to 4 crops each,
    biggest tracks first). Nothing is written. n = answered + left."""
    st = _state(data, cls)
    cands = merge_candidates(data, cls, st, logs)
    key = lambda p: p["id_a"] + "|" + p["id_b"]
    skip = list(skip)
    fresh = [p for p in cands if key(p) not in skip]
    if not fresh and skip:
        fresh = [p for p in cands if key(p) != skip[-1]] or cands
    answered = len(load_merge_answers(data, cls))
    out = {"answered": answered, "left": len(cands), "n": answered + len(cands),
           "skipped": sum(key(p) in skip for p in cands), "pair": None}
    if fresh:
        p = fresh[0]
        drop, keep = merge_direction(p)
        out["pair"] = {**p, "cosine": round(p["cosine"], 3), "drop": drop, "keep": keep,
                       "people": [{"id": i, "tracks": p["tracks_" + s], "sessions": _person_rows(cls, [t for t in st if t["identity"] == i])}
                                  for i, s in ((p["id_a"], "a"), (p["id_b"], "b"))]}
    return out


def merge_answer(data, cls, a, b, answer):
    """Records one answer (yes = merge, no = different people, unsure) for the pair a, b; yes merges the ID with fewer
    tracks into the other (act_person merge). Every answer is one undo step (back() also removes the answer)."""
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    if answer not in ANSWERS:
        raise ValueError("bad answer")
    with _all_or_nothing(data, cls):
        return _merge_answer(data, cls, a, b, answer)


def _merge_answer(data, cls, a, b, answer):
    st = _state(data, cls)
    ids = {t["identity"] for t in st if t["identity"]}
    if a == b or a not in ids or b not in ids:
        raise ValueError("unknown ID")
    a, b = _pair(a, b)
    means = _unit_means(data, cls, st)
    cos = float(means[a] @ means[b]) if a in means and b in means else None
    res, old = {"ok": True}, []
    if answer == "yes":
        n = {i: sum(t["identity"] == i for t in st) for i in (a, b)}
        drop, keep = merge_direction({"id_a": a, "id_b": b, "tracks_a": n[a], "tracks_b": n[b]})
        act_person(data, cls, "merge", drop, target=keep, _collect=old)
        res.update(drop=drop, keep=keep)
    prev = _record_answers(data, cls, [(a, b, answer, cos)])
    _push_undo(data, cls, "pair_" + answer, old[0]["cluster"] if old else a + "|" + b, old, prev)
    return res


# ---------- merge review, group version ("Gộp người": one anchor ID, all its candidates at once) ----------
def _group_stats(cands, ntr):
    """(counts, anchors_left): counts = {id: number of unanswered non-clash candidate pairs}; anchors_left = how many
    groups the greedy plan needs (pick the ID with most candidates, drop its pairs, repeat; ignores the recompute
    after merges, so it is an estimate). Clash pairs are not counted: they are recorded as "no" with the group."""
    pairs = {(p["id_a"], p["id_b"]) for p in cands if not p["clash"]}
    counts = {}
    for a, b in pairs:
        counts[a] = counts.get(a, 0) + 1
        counts[b] = counts.get(b, 0) + 1
    left, work = 0, set(pairs)
    while work:
        c = {}
        for a, b in work:
            c[a] = c.get(a, 0) + 1
            c[b] = c.get(b, 0) + 1
        best = min(c, key=lambda i: (-c[i], -ntr.get(i, 0), i))
        work = {p for p in work if best not in p}
        left += 1
    return counts, left


def merge_group(data, cls, skip=(), logs=None, thr=MERGE_MIN):
    """The group view. {"answered", "anchors_left", "pairs_left", "ids_now", "skipped", "group"}.
    group = {"anchor": person, "cands": [...], "rel": [...]} or None. The anchor is the ID with the most unanswered
    non-clash candidates (ties: more tracks, then ID), not in skip (anchor IDs put off with "Để sau"; if all are put
    off the queue restarts, not on the last one). Each candidate: id, cosine (anchor vs ID), clash (same clip, same
    time as the anchor: cannot be one person), tracks, sessions (+ crops); sorted by cosine, clash ones last.
    rel = pairs of candidates that are similar (cosine >= thr) or clash with each other: {a, b, cosine, clash}.
    thr = cut (merge_thr clamps it); answers already recorded stay valid at any thr. Nothing is written."""
    thr = merge_thr(thr)
    st = _state(data, cls)
    cands = merge_candidates(data, cls, st, logs, thr)
    ntr = {}
    for t in st:
        if t["identity"]:
            ntr[t["identity"]] = ntr.get(t["identity"], 0) + 1
    counts, anchors_left = _group_stats(cands, ntr)
    skip = list(skip)
    order = sorted(counts, key=lambda i: (-counts[i], -ntr.get(i, 0), i))
    fresh = [i for i in order if i not in skip]
    if not fresh and skip:
        fresh = [i for i in order if i != skip[-1]] or order
    out = {"answered": len(load_merge_answers(data, cls)), "anchors_left": anchors_left,
           "pairs_left": sum(counts.values()) // 2, "ids_now": len(ntr),
           "skipped": sum(i in skip for i in order), "group": None}
    if not fresh:
        return out
    anchor = fresh[0]
    mine = {}
    for p in cands:
        if anchor in (p["id_a"], p["id_b"]):
            o = p["id_b"] if p["id_a"] == anchor else p["id_a"]
            mine[o] = {"id": o, "cosine": round(p["cosine"], 3), "clash": p["clash"], "tracks": ntr[o]}
    lst = sorted(mine.values(), key=lambda c: (c["clash"], -c["cosine"], c["id"]))
    ids, S, tr = _sim_ctx(data, cls, st)
    ix = {i: n for n, i in enumerate(ids)}
    rel = []
    for n, x in enumerate(lst):
        for y in lst[n + 1:]:
            cos, clash = float(S[ix[x["id"]], ix[y["id"]]]), _clash(logs, tr[x["id"]], tr[y["id"]])
            if cos >= thr or clash:
                rel.append({"a": x["id"], "b": y["id"], "cosine": round(cos, 3), "clash": clash})
    person = lambda i: {"id": i, "tracks": ntr[i], "sessions": _person_rows(cls, [t for t in st if t["identity"] == i])}
    out["group"] = {"anchor": person(anchor), "cands": [{**c, "sessions": person(c["id"])["sessions"]} for c in lst], "rel": rel}
    return out


def merge_group_answer(data, cls, anchor, same=(), mode="confirm", shown=None, logs=None, thr=MERGE_MIN):
    """Confirms one group as ONE undo step. same = candidate IDs ticked as the same person as anchor; they are merged
    into the ID with the most tracks among anchor + same (tie: lower ID) and every ticked pair is recorded "yes"
    (anchor, id). Every other candidate of the anchor that was shown (shown = IDs the page listed; default: all
    current candidates) is recorded "no"; clash candidates are always "no". mode "unsure": same must be empty,
    the non-clash shown candidates are recorded "unsure" (clash ones "no"). Raises ValueError (nothing saved) for an
    unknown anchor, a ticked ID that is not a shown candidate, a ticked clash with the anchor, or two ticked IDs that
    clash with each other (same clip, same time)."""
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    if mode not in ("confirm", "unsure"):
        raise ValueError("bad mode")
    with _all_or_nothing(data, cls):
        return _merge_group_answer(data, cls, anchor, same, mode, shown, logs, thr)


def _merge_group_answer(data, cls, anchor, same, mode, shown, logs, thr):
    st = _state(data, cls)
    ids = {t["identity"] for t in st if t["identity"]}
    if anchor not in ids:
        raise ValueError("unknown ID")
    cur = {}
    for p in merge_candidates(data, cls, st, logs, merge_thr(thr)):
        if anchor in (p["id_a"], p["id_b"]):
            cur[p["id_b"] if p["id_a"] == anchor else p["id_a"]] = p
    same = list(dict.fromkeys(same or ()))
    shown = set(cur) if shown is None else set(shown) & set(cur)
    if mode == "unsure" and same:
        raise ValueError("unsure takes no ticked IDs")
    for s in same:
        if s not in cur or s not in shown:
            raise ValueError(f"{s} is not a candidate of {anchor}")
        if cur[s]["clash"]:
            raise ValueError(f"{s} is in the same clip at the same time as {anchor}: not one person")
    if same:
        _, _, tr = _sim_ctx(data, cls, st)
        for n, x in enumerate(same):
            for y in same[n + 1:]:
                if _clash(logs, tr[x], tr[y]):
                    raise ValueError(f"{x} and {y} are in the same clip at the same time: not one person")
    ntr = {i: sum(t["identity"] == i for t in st) for i in [anchor] + same}
    keep = min(ntr, key=lambda i: (-ntr[i], i))
    old, items = [], []
    for o in sorted(shown):
        p = cur[o]
        ans = "no" if p["clash"] else "yes" if o in same else "unsure" if mode == "unsure" else "no"
        items.append((anchor, o, ans, p["cosine"]))
    dropped = [i for i in [anchor] + same if i != keep]
    for d in dropped:
        act_person(data, cls, "merge", d, target=keep, _collect=old)
    prev = _record_answers(data, cls, items)
    _push_undo(data, cls, "group", anchor, old, prev)
    n = lambda k: sum(a == k for _, _, a, _ in items)
    return {"ok": True, "keep": keep, "dropped": dropped, "yes": n("yes"), "no": n("no"), "unsure": n("unsure")}


# ---------- proposed person groups ("Nhóm đề xuất") ----------
PROPOSE_THR = 0.45  # default average-cosine cut of the proposals
SURE_MIN, DOUBT_MIN = 0.60, 0.45  # lowest member-pair cosine for "rất chắc" / below it "đáng ngờ"
TAGS = ("sure", "normal", "doubtful")  # also the order the groups are asked in


def mixed_clusters(results, cls):
    """ArcFace clusters (hub ids s###) that AdaFace splits, from <results>/cluster_agree_<cls>/: split_clusters.csv
    (X), else w_ids.csv kind "mixed" (W), else the "Possible mixed clusters" line of README.md (Y, Z). Empty without
    hints."""
    d = Path(results) / f"cluster_agree_{cls}"
    if (d / "split_clusters.csv").is_file():
        ids = [r["cluster"] for r in OLD.read_csv(d / "split_clusters.csv")]
    elif (d / "w_ids.csv").is_file():
        ids = [r["arc"] for r in OLD.read_csv(d / "w_ids.csv") if r["kind"] == "mixed"]
    elif (d / "README.md").is_file():
        m = re.search(r"^Possible mixed clusters[^:]*:(.*)$", (d / "README.md").read_text(encoding="utf-8"), re.M)
        ids = re.findall(r"\b[cs]\d+", m.group(1)) if m else []
    else:
        ids = []
    return {norm_cluster(c) for c in ids}


def proposals(data, cls, logs=None, thr=None, st=None, hide=()):
    """{"thr", "ids_now", "persons_after", "n_groups", "groups"}: groups (size >= 2) of current IDs, see
    analysis/propose_persons.py; biggest first, then highest mean internal cosine. persons_after = IDs left if every
    group is accepted (IDs without an embedding stay alone). "tags" = number of groups per tag. Order: tag (TAGS),
    then size, then mean. group["tag"]: "doubtful" when a member has tracks in a cluster AdaFace splits (mixed_clusters,
    results/ next to labels/) or the lowest member-pair cosine is < DOUBT_MIN ("why" lists which); else "sure" at >=
    SURE_MIN, else "normal" (clashing IDs are never grouped). A tag only ranks and warns, it changes no label.
    group = {"key": "A|B|..", "tag", "why", "mean", "min" (internal cosines),
    "members": [{"id", "cosine" (to the group mean), "tracks", "sessions": [log_dir]}]}. "no" answers block a merge,
    mapped through earlier merges (_answered_keys). IDs in hide are left out before grouping. Nothing is written."""
    thr = merge_thr(thr, PROPOSE_THR)
    st = _state(data, cls) if st is None else st
    ids_now = len({t["identity"] for t in st if t["identity"]})
    out = {"thr": thr, "ids_now": ids_now, "persons_after": ids_now, "n_groups": 0, "tags": dict.fromkeys(TAGS, 0),
           "groups": []}
    ctx = _sim_ctx(data, cls, st)
    if ctx is None:
        return out
    import numpy as np
    ids, S, tr = ctx
    keep = [n for n, i in enumerate(ids) if i not in hide]
    ids, S = [ids[n] for n in keep], S[np.ix_(keep, keep)]
    means = _unit_means(data, cls, st)
    rows = load_merge_answers(data, cls)
    rep, _ = _answered_keys(rows)
    no = {_pair(rep(r["id_a"]), rep(r["id_b"])) for r in rows.values() if r["answer"] == "no"}
    clashes = {}

    def cannot(i, j):
        if (i, j) not in clashes:
            clashes[i, j] = _pair(rep(ids[i]), rep(ids[j])) in no or _clash(logs, tr[ids[i]], tr[ids[j]])
        return clashes[i, j]

    mixed = mixed_clusters(Path(data).parent / "results", cls)
    split_ids = {t["identity"] for t in st if t["identity"] and t["cluster"] in mixed}
    for g in _load_propose().agglomerate(S, thr, lambda a, b: any(cannot(min(i, j), max(i, j)) for i in a for j in b)):
        if len(g) < 2:
            continue
        g = sorted(g)
        m = np.sum([means[ids[i]] for i in g], 0)
        m = m / (np.linalg.norm(m) or 1)
        inner = [float(S[i, j]) for n, i in enumerate(g) for j in g[n + 1:]]
        members = [{"id": ids[i], "cosine": round(float(means[ids[i]] @ m), 3), "tracks": len(tr[ids[i]]),
                    "sessions": sorted({t["log_dir"] for t in tr[ids[i]]})} for i in g]
        members.sort(key=lambda p: (-p["tracks"], p["id"]))
        low, bad = min(inner), [ids[i] for i in g if ids[i] in split_ids]
        why = ([f"AdaFace tách {', '.join(bad)}"] if bad else []) + (
            [f"có cặp chỉ giống {math.floor(low * 100) / 100:.2f}"] if low < DOUBT_MIN else [])
        tag = "doubtful" if why else "sure" if low >= SURE_MIN else "normal"
        out["tags"][tag] += 1
        out["groups"].append({"key": "|".join(ids[i] for i in g), "tag": tag, "why": why, "mean": round(sum(inner) / len(inner), 3),
                              "min": round(min(inner), 3), "members": members})
    out["groups"].sort(key=lambda g: (TAGS.index(g["tag"]), -len(g["members"]), -g["mean"], g["key"]))
    out["n_groups"] = len(out["groups"])
    out["persons_after"] = ids_now - sum(len(g["members"]) - 1 for g in out["groups"])
    return out


def propose_view(data, cls, skip=(), logs=None, thr=None, show_all=False):
    """proposals() with only the first group not in skip (group keys put off with "Để sau"; all put off: the queue
    restarts, not on the last one) as "group", its members' sessions with crops; "skipped" = groups passed over;
    "hidden" = profile-only IDs (left out unless show_all)."""
    st = _state(data, cls)
    prof = profile_only(data, cls, st)
    out = proposals(data, cls, logs, thr, st, () if show_all else prof)
    out["hidden"] = len(prof)
    groups = out.pop("groups")
    skip = list(skip)
    fresh = [g for g in groups if g["key"] not in skip]
    out["skipped"] = len(groups) - len(fresh)
    if not fresh and groups:
        fresh, out["skipped"] = [g for g in groups if g["key"] != skip[-1]] or groups, 0
    out["group"] = None
    if fresh:
        out["group"] = {**fresh[0], "members": [{**p, "sessions": _person_rows(cls, [t for t in st if t["identity"] == p["id"]])}
                                                for p in fresh[0]["members"]]}
    return out


def propose_answer(data, cls, members, same=(), mode="confirm", logs=None):
    """One proposed group, one undo step. mode "confirm": the IDs in same (a subset of members) are one person and are
    merged into the one with most tracks (tie: lower ID); "yes" is recorded for each against the kept ID and "no" for
    every other member against the kept ID. mode "none": "no" for every pair of members. Raises ValueError (nothing
    saved) for unknown IDs, an empty tick list, or ticked IDs that clash or were already answered "no"."""
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    if mode not in ("confirm", "none"):
        raise ValueError("bad mode")
    with _all_or_nothing(data, cls):
        return _propose_answer(data, cls, members, same, mode, logs)


def _propose_answer(data, cls, members, same, mode, logs):
    st = _state(data, cls)
    tr = {}
    for t in st:
        if t["identity"]:
            tr.setdefault(t["identity"], []).append(t)
    members, same = list(dict.fromkeys(members)), list(dict.fromkeys(same or ()))
    if len(members) < 2 or any(m not in tr for m in members):
        raise ValueError("unknown ID")
    means = _unit_means(data, cls, st)
    cos = lambda a, b: float(means[a] @ means[b]) if a in means and b in means else None
    old, keep, dropped = [], None, []
    if mode == "none":
        if same:
            raise ValueError("none takes no ticked IDs")
        items = [(a, b, "no", cos(a, b)) for n, a in enumerate(members) for b in members[n + 1:]]
    else:
        if not same or any(s not in members for s in same):
            raise ValueError("tick members of this group")
        rows = load_merge_answers(data, cls)
        rep, _ = _answered_keys(rows)
        no = {_pair(rep(r["id_a"]), rep(r["id_b"])) for r in rows.values() if r["answer"] == "no"}
        for n, a in enumerate(same):
            for b in same[n + 1:]:
                if _pair(rep(a), rep(b)) in no:
                    raise ValueError(f"{a} and {b} were already answered as different people")
                if _clash(logs, tr[a], tr[b]):
                    raise ValueError(f"{a} and {b} are in the same clip at the same time: not one person")
        keep = min(same, key=lambda i: (-len(tr[i]), i))
        dropped = [i for i in same if i != keep]
        items = [(keep, m, "yes" if m in same else "no", cos(keep, m)) for m in members if m != keep]
    for d in dropped:
        act_person(data, cls, "merge", d, target=keep, _collect=old)
    prev = _record_answers(data, cls, items)
    _push_undo(data, cls, "proposal", keep or members[0], old, prev)
    return {"ok": True, "keep": keep, "dropped": dropped, "yes": sum(i[2] == "yes" for i in items),
            "no": sum(i[2] == "no" for i in items)}


# ---------- profile-only IDs ----------
MIN_FRONTAL = 2  # fewer frontal faces than this = profile only (analysis/face_pose.py)


def profile_only(data, cls, st):
    """Current IDs that only show a side view; empty without labels/<class>/face_pose.csv. With face_pose_tracks.csv
    the frontal faces are summed over the ID's current tracks (merges are followed; an ID with a track that was never
    measured is not flagged), else the per-ID rows of face_pose.csv are used."""
    d = Path(data) / cls
    if not (d / "face_pose.csv").is_file():
        return set()
    if not (d / "face_pose_tracks.csv").is_file():
        return {r["id"] for r in OLD.read_csv(d / "face_pose.csv") if int(r["n_frontal"]) < MIN_FRONTAL}
    n = {(r["log_dir"], r["camera"], r["track_id"]): int(r["n_frontal"]) for r in OLD.read_csv(d / "face_pose_tracks.csv")}
    frontal, unknown = {}, set()
    for t in st:
        if t["identity"]:
            if _tk(t) not in n:
                unknown.add(t["identity"])
            frontal[t["identity"]] = frontal.get(t["identity"], 0) + n.get(_tk(t), 0)
    return {i for i, k in frontal.items() if k < MIN_FRONTAL and i not in unknown}


# ---------- cross-session linking ("Ghép buổi") ----------
# Test ID = an ID with no track in the class's earliest session (enrolment), enrolment ID = one with a track there.
LINK_COLS = ("test_id", "answer", "cand_id", "ts")
LINK_ANSWERS = ("link", "none", "unsure", "later")
LINK_TOP = 5


def load_link_answers(data, cls):
    """{test_id: row} of link_answers.csv, in file order (a re-answered "later" moves to the end)."""
    return {r["test_id"]: r for r in OLD.read_csv(Path(data) / cls / "link_answers.csv")}


def _write_link_answers(data, cls, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, LINK_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows([{k: r[k] for k in LINK_COLS} for r in rows.values()])
    _atomic_write(Path(data) / cls / "link_answers.csv", buf.getvalue())


def _restore_link(data, cls, test_id, row):  # caller holds the lock
    rows = load_link_answers(data, cls)
    rows.pop(test_id, None)
    if row is not None:
        rows[test_id] = row
    _write_link_answers(data, cls, rows)


def link_candidates(data, cls, st=None, logs=None, enrol=None, hide=()):
    """{test_id: {"sessions": [log_dir], "cands": [(cosine, enrolment id)]}} for every test ID in labels.csv
    (answered or not): the LINK_TOP enrolment IDs by cosine of the ID mean embeddings, without those in the same clip
    at the same time (_clash). cands is empty when the test ID has no embedding. IDs in hide are neither test IDs nor
    candidates. Also used by
    analysis/link_candidates.py. Nothing is written."""
    st = _state(data, cls) if st is None else st
    enrol = enrol or _class_dates(cls)[0]
    tr = {}
    for t in st:
        if t["identity"]:
            tr.setdefault(t["identity"], []).append(t)
    means = _unit_means(data, cls, st)
    base = [i for i, ts in tr.items() if any(t["log_dir"] == enrol for t in ts)]
    out = {}
    test = sorted(set(tr) - set(base) - set(hide))
    base = [i for i in base if i not in hide]
    for i in test:
        cands = []
        if i in means:
            for cos, c in sorted(((float(means[i] @ means[c]), c) for c in base if c in means), key=lambda x: (-x[0], x[1])):
                if not _clash(logs, tr[i], tr[c]):
                    cands.append((cos, c))
                    if len(cands) == LINK_TOP:
                        break
        out[i] = {"sessions": sorted({t["log_dir"] for t in tr[i]}), "cands": cands}
    return out


def _link_queue(data, cls, st, logs, hide=()):
    """(candidates, answers, answered test ids, open test ids in asking order): never answered first by top-1 cosine
    (none last), then the "later" ones, oldest first. A "link" row counts only while its test ID is gone."""
    cands = link_candidates(data, cls, st, logs, hide=hide)
    rows = load_link_answers(data, cls)
    done = {i for i, r in rows.items() if r["answer"] in ("none", "unsure") or (r["answer"] == "link" and i not in cands)}
    later = [i for i, r in rows.items() if r["answer"] == "later" and i in cands]
    new = sorted((i for i in cands if i not in done and i not in later),
                 key=lambda i: (not cands[i]["cands"], -(cands[i]["cands"] or [(0,)])[0][0], i))
    return cands, rows, done, new + later


def _ai_hint(data, cls, test_id, cand_ids):
    """The suggestion of ai_trial/link_suggestions.csv for one test ID, or None. "row" = 1-based candidate row."""
    for r in OLD.read_csv(Path(data) / cls / "ai_trial" / "link_suggestions.csv"):
        if (r.get("test_id") or "").strip() == test_id:
            choice = (r.get("ai_choice") or "").strip()
            if not choice:
                return None
            if choice.upper() in ("NONE", "UNSURE"):
                choice = choice.upper()
            return {"choice": choice, "row": cand_ids.index(choice) + 1 if choice in cand_ids else None,
                    "confidence": (r.get("confidence") or "").strip(), "reason": (r.get("reason") or "").strip()}
    return None


def link_view(data, cls, logs=None, show_all=False):
    """{"hidden": profile-only IDs (left out unless show_all), "answered", "total", "remaining": {test session: open test IDs}, "question"}; question = {"test", "cands",
    "ai"} or None. Nothing is written."""
    st = _state(data, cls)
    prof = profile_only(data, cls, st)
    cands, rows, done, todo = _link_queue(data, cls, st, logs, () if show_all else prof)
    out = {"hidden": len(prof), "answered": len(done), "total": len(done) + len(todo),
           "remaining": {s: sum(s in cands[i]["sessions"] for i in todo) for s in _class_dates(cls)[1:]},
           "question": None}
    if todo:
        i = todo[0]
        person_ = lambda pid, k: {"id": pid, "tracks": sum(t["identity"] == pid for t in st),
                                  "sessions": _person_rows(cls, [t for t in st if t["identity"] == pid], k)}
        no = {_pair(r["id_a"], r["id_b"]) for r in load_merge_answers(data, cls).values() if r["answer"] == "no"}
        out["question"] = {
            "test": person_(i, 8),
            "cands": [{**person_(c, 6), "cosine": round(cos, 3), "said_no": _pair(i, c) in no} for cos, c in cands[i]["cands"]],
            "later": i in rows, "ai": _ai_hint(data, cls, i, [c for _, c in cands[i]["cands"]])}
    return out


def link_answer(data, cls, test_id, answer, cand_id=None, logs=None, show_all=False):
    """One answer, one undo step. "link": every track of test_id is renamed to the candidate cand_id (act_person
    merge); none / unsure / later only go to link_answers.csv (as does the link, for the progress count)."""
    if not OLD.CLASS_RE.match(cls):
        raise ValueError("bad class")
    if answer not in LINK_ANSWERS:
        raise ValueError("bad answer")
    with _all_or_nothing(data, cls):
        st = _state(data, cls)
        cands, rows, done, todo = _link_queue(data, cls, st, logs, () if show_all else profile_only(data, cls, st))
        if test_id not in todo:
            raise ValueError("not an open test ID (answered already? reload the page)")
        if answer == "link" and cand_id not in [c for _, c in cands[test_id]["cands"]]:
            raise ValueError("not a candidate of this test ID")
        cand = cand_id if answer == "link" else ""
        old = []
        if answer == "link":
            act_person(data, cls, "merge", test_id, target=cand, _collect=old)
        before = rows.pop(test_id, None)
        rows[test_id] = {"test_id": test_id, "answer": answer, "cand_id": cand, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write_link_answers(data, cls, rows)
        _push_undo(data, cls, "link" if answer == "link" else "link_" + answer, old[0]["cluster"] if old else test_id,
                   old, link_prev=[test_id, before])
        return {"ok": True, "test_id": test_id, "answer": answer, "cand_id": cand}


# ---------- detection annotation (tab 3) ----------
# Annotators whose name ends in "_assisted" start from the SCRFD prefill and the AI review
# (analysis/det_prefill.py); everyone else is blind and never sees model output.
DET_FLAGS = ANN.FLAGS


def det_assisted(annotator):
    return annotator.endswith("_assisted")


def _read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def det_assist(det, frame):
    """(prefill boxes, AI-false ids, AI-missed boxes with ids m1.., AI flags by id, verdict) of one frame.
    A frame without a readable AI review is "check"."""
    pre = _read_json(Path(det) / "prefill" / f"{frame}.json", {}).get("boxes", [])
    rev = _read_json(Path(det) / "ai_review" / f"{frame}.json", {})
    false = {f"p{int(n)}" for n in rev.get("false", [])}
    missed = []
    for i, m in enumerate(rev.get("missed", []), 1):
        x1, y1, x2, y2 = m["box"]
        missed.append({"id": f"m{i}", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "note": str(m.get("note", ""))})
    flags = {f"p{int(n)}": [f for f in v if f in DET_FLAGS] for n, v in rev.get("flags", {}).items()}
    return pre, false, missed, flags, "ok" if rev.get("verdict") == "ok" else "check"


def det_order(det, ids):
    """Assisted order: frames the AI marked "check" first (frame order kept inside each group)."""
    v = {f: det_assist(det, f)[4] for f in ids}
    return {"ids": sorted(ids, key=lambda f: v[f] != "check"), "check": [f for f in ids if v[f] == "check"]}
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
    lab = json.loads(p.read_text()) if p.exists() else None
    if not det_assisted(annotator):
        return lab or {"frame_id": frame, "boxes": [], "reviewed": False}
    pre, false, missed, flags, verdict = det_assist(det, frame)
    if lab is None:
        lab = {"frame_id": frame, "reviewed": False, "boxes": [
            {**{k: b[k] for k in ("x1", "y1", "x2", "y2")}, **{f: f in flags.get(b["id"], ()) for f in DET_FLAGS},
             "src": b["id"]} for b in pre]}
    for b in lab["boxes"]:
        b["ai_false"] = b.get("src") in false
    seen = {b.get("src") for b in lab["boxes"]} | set(lab.get("rejected", []))
    lab["suggestions"] = [m for m in missed if m["id"] not in seen]
    lab["verdict"] = verdict
    return lab


def det_save(det, annotator, frame, obj):
    """Validates and writes one label file (same schema and path as tools/annotate); returns the stored dict."""
    lab = ANN.clean_label(obj, frame, annotator)
    if det_assisted(annotator):
        pre, _, missed, _, _ = det_assist(det, frame)
        pre = {b["id"]: b for b in pre}
        ai = {m["id"] for m in missed}
        used = set()
        for b, raw in zip(lab["boxes"], obj.get("boxes", [])):
            src = raw.get("src")
            if src in used or not (src in pre or src in ai):
                b["origin"] = "user_added"
                continue
            used.add(src)
            b["src"] = src
            if src in ai:
                b["origin"] = "ai_accepted"
            else:
                same = all(abs(b[k] - pre[src][k]) <= 0.5 for k in ("x1", "y1", "x2", "y2"))
                b["origin"] = "prefill_kept" if same else "prefill_moved"
        lab["assisted"] = True
        lab["rejected"] = sorted({r for r in obj.get("rejected", []) if r in ai} - used)
    _atomic_write(Path(det) / "labels" / annotator / f"{frame}.json", json.dumps(lab, indent=1))
    return lab


def class_list(data):
    return sorted(p.parent.name for p in Path(data).glob("*/clusters.csv"))


# ---------- http ----------
def make_handler(dl):
    dl = Path(dl)
    review, labels, det = dl / "review", dl / "labels", dl / "det_annot"
    det_ids = ANN.frame_ids(det) if det.is_dir() else []
    logs = dl / "logs"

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

        def local_host(self):
            """Only our own address: a web page that points its domain name at 127.0.0.1 is refused."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]  # any port: SSH/VS Code tunnels change it
            return host in ("127.0.0.1", "localhost")

        def may_write(self):
            """Local Host and a JSON body (another site's page cannot send that without a preflight, never answered).
            Otherwise replies with the error."""
            if not self.local_host():
                code, msg = 403, "bad host"
            elif self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                code, msg = 415, "Content-Type must be application/json"
            else:
                return True
            n = self.headers.get("Content-Length", "0")
            self.rfile.read(min(int(n), MAX_BODY) if n.isdigit() else 0)
            self.js({"error": msg}, code)
            return False

        def body(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                raise ValueError("too big")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if not self.local_host():
                return self.js({"error": "bad host"}, 403)
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in STATIC:
                    name, ct = STATIC[u.path]
                    body = (HERE / name).read_bytes()
                    if name == "index.html":
                        body = body.replace(b"__V__", static_version().encode())
                    return self.send(200, body, ct)
                if u.path == "/api/version":
                    return self.js({"v": static_version()})
                if u.path.startswith("/img/"):
                    p = safe_image(dl, unquote(u.path[5:]))
                    if p:
                        return self.send(200, p.read_bytes(), IMG_EXT[p.suffix.lower()], "max-age=3600")
                    return self.send(404, b"not found", "text/plain")
                if u.path.startswith("/cls/"):
                    p = safe_frame(dl, unquote(u.path[5:]))
                    if p:
                        return self.send(200, p.read_bytes(), "image/jpeg", "max-age=3600")
                    return self.send(404, b"not found", "text/plain")
                if u.path == "/api/classes":
                    return self.js(confirm_view(dl))
                if u.path == "/api/det/frames":
                    return self.js(det_ids)
                if u.path == "/api/det/assist":
                    a = q.get("annotator", "")
                    if not ANN.ANNOTATOR_RE.match(a):
                        raise ValueError("bad annotator")
                    if not det_assisted(a):
                        return self.js({"assisted": False, "ids": det_ids, "check": []})
                    return self.js({"assisted": True, **det_order(det, det_ids)})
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
                if u.path in ("/api/label/assigned", "/api/label/person"):
                    c = q.get("cls", "")
                    if c not in class_list(labels):
                        return self.js({"error": "bad class"}, 400)
                    if u.path.endswith("assigned"):
                        return self.js(assigned(labels, c))
                    return self.js(person(labels, c, q.get("id", "")))
                if u.path == "/api/label/merge":
                    c = q.get("cls", "")
                    if c not in class_list(labels):
                        return self.js({"error": "bad class"}, 400)
                    return self.js(merge_view(labels, c, [s for s in q.get("skip", "").split(",") if s], logs))
                if u.path == "/api/label/merge_group":
                    c = q.get("cls", "")
                    if c not in class_list(labels):
                        return self.js({"error": "bad class"}, 400)
                    return self.js(merge_group(labels, c, [s for s in q.get("skip", "").split(",") if s], logs, q.get("thr")))
                if u.path == "/api/label/propose":
                    c = q.get("cls", "")
                    if c not in class_list(labels):
                        return self.js({"error": "bad class"}, 400)
                    return self.js(propose_view(labels, c, [s for s in q.get("skip", "").split(",") if s], logs, q.get("thr"),
                                                q.get("all") == "1"))
                if u.path == "/api/label/link":
                    c = q.get("cls", "")
                    if c not in class_list(labels):
                        return self.js({"error": "bad class"}, 400)
                    return self.js(link_view(labels, c, logs, q.get("all") == "1"))
                if u.path == "/api/label/next":
                    c = q.get("cls", "")
                    if c not in class_list(labels):
                        return self.js({"error": "bad class"}, 400)
                    return self.js(view(labels, c, q.get("cluster"), [s for s in q.get("skip", "").split(",") if s]))
            except (ValueError, OSError) as e:
                return self.js({"error": str(e)}, 400)
            self.send(404, b"not found", "text/plain")

        def do_PUT(self):
            if not self.may_write():
                return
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
            if not self.may_write():
                return
            u = urlparse(self.path)
            try:
                b = self.body()
                if u.path == "/api/classes":
                    save_confirm(dl, b.get("item"), b.get("answer"), b.get("excluded") or (), b.get("note"))
                    return self.js({"ok": True})
                c = b.get("cls", "")
                if c not in class_list(labels):
                    return self.js({"error": "bad class"}, 400)
                if u.path == "/api/label/act":
                    r = act(labels, c, b.get("action"), b.get("cluster"), b.get("identity"), b.get("tracks") or ())
                    return self.js(r)
                if u.path == "/api/label/person":
                    return self.js(act_person(labels, c, b.get("op"), b.get("identity"), b.get("tracks") or (), b.get("target")))
                if u.path == "/api/label/merge":
                    return self.js(merge_answer(labels, c, b.get("a"), b.get("b"), b.get("answer")))
                if u.path == "/api/label/merge_group":
                    return self.js(merge_group_answer(labels, c, b.get("anchor"), b.get("same") or (), b.get("mode") or "confirm",
                                                      b.get("shown"), logs, b.get("thr", {k: v[0] for k, v in parse_qs(u.query).items()}.get("thr"))))
                if u.path == "/api/label/propose":
                    return self.js(propose_answer(labels, c, b.get("members") or (), b.get("same") or (), b.get("mode") or "confirm", logs))
                if u.path == "/api/label/link":
                    return self.js(link_answer(labels, c, b.get("test_id"), b.get("answer"), b.get("cand_id"), logs, b.get("all") is True))
                if u.path == "/api/label/back":
                    cl, action = _back(labels, c, b.get("expect"))
                    return self.js({"ok": True, "cluster": cl, "action": action})
            except (ValueError, KeyError, TypeError, OSError) as e:
                return self.js({"error": str(e)}, 400)
            self.js({"error": "bad request"}, 400)

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--downloads", "--data", dest="downloads", default=str(ROOT / "downloads"),
                    help="data root holding review/, labels/, det_annot/ (default: downloads/)")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.downloads))
    print(f"review hub on http://127.0.0.1:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
