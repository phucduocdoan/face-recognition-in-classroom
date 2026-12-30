"""Offline replay of the attendance decisions on extract.py logs against a gallery.

Per face: top-K search, then core.decision.decide with (tau, delta, rho). Per rule, accepted
faces become observations for the confirmation functions in core.confirmation:
  B0  cosine top-1 with threshold tau (delta = rho = 0), first accepted face confirms
  B1  + margin delta (rho = 0), first accepted face confirms
  B2  + top-K vote rho, first accepted face confirms          (n_min = 1, min_gap = 0)
  B3  B2 decision, labels carried along tracks, confirmed at d_min seconds on screen
  B4  B2 decision, n_min accepted faces at least min_gap seconds apart
  FAD track confirmation of Fadhilla et al. (2026, notes/fadhilla_method.md): top-1 cosine >= tau
      (no margin, no vote) on frames sampled every sample_interval seconds; a student is present
      when the same identity is matched at least `hits` times on one track (counts are per
      track, never pooled across tracks or cameras)
The search runs once per (log, K); acceptance is a vectorized comparison on the cached
(candidate, score, second_score, vote_ratio) that decide() returns, so grids are cheap.
Confirmation is per session: the union of the cameras of that session (log time + offset_sec).

Example:
  python -m analysis.replay --logs downloads/logs --index g.index --labels g.pkl --rule B2 \
      --tau .62 --delta .2 --rho .8 --top_k 200 --out out.csv
"""

import argparse
import hashlib
import itertools
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from analysis.logio import list_logs, load_log
from config.settings import PRESETS
from core.confirmation import Observation, confirm_by_recognitions, confirm_by_track_time
from core import decision
from core.decision import UNKNOWN, VOTE_NORMS, decide

RULES = ("B0", "B1", "B2", "B3", "B4", "FAD")
# Parameters that matter for each rule; the others are blanked so grids do not repeat points.
RULE_PARAMS = {
    "B0": ("top_k", "tau"),
    "B1": ("top_k", "tau", "delta"),
    "B2": ("top_k", "tau", "delta", "rho"),
    "B3": ("top_k", "tau", "delta", "rho", "d_min"),
    "B4": ("top_k", "tau", "delta", "rho", "n_min", "min_gap"),
    "FAD": ("top_k", "tau", "hits", "sample_interval"),
}
# Rules whose decision uses the vote ratio; only for these the vote_norm column can be "candidate"
# (it is "k" for B0, B1 and FAD, which ignore the vote).
VOTE_RULES = ("B2", "B3", "B4")
PARAM_NAMES = ("top_k", "tau", "delta", "rho", "d_min", "n_min", "min_gap", "hits", "sample_interval")


class Gallery:
    """FAISS inner-product index plus one label per vector."""

    def __init__(self, index, labels):
        if index.ntotal != len(labels):
            raise ValueError(f"{index.ntotal} vectors but {len(labels)} labels")
        self.index, self.labels = index, np.asarray([str(x) for x in labels], dtype=object)
        self.prototypes = False  # True for prototype_gallery (FAD variant)
        self._label_counts = None
        self._fingerprint = None

    @property
    def fingerprint(self):
        """sha1 of the vectors and labels (part of the key of the stats cache)."""
        if self._fingerprint is None:
            h = hashlib.sha1(np.ascontiguousarray(self.index.reconstruct_n(0, self.index.ntotal)))
            h.update("\0".join(self.labels).encode())
            self._fingerprint = h.hexdigest()
        return self._fingerprint

    @property
    def label_counts(self):
        """{label: number of gallery vectors}, for the vote normalised by the candidate's size."""
        if self._label_counts is None:
            labels, counts = np.unique(self.labels.astype(str), return_counts=True)
            self._label_counts = dict(zip(labels.tolist(), counts.tolist()))
        return self._label_counts

    @classmethod
    def from_files(cls, index_path, labels_path):
        with open(labels_path, "rb") as f:
            labels = pickle.load(f)
        return cls(faiss.read_index(str(index_path)), labels)

    @classmethod
    def from_arrays(cls, embeddings, labels):
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        return cls(index, labels)

    def search(self, queries, k, batch=4096):
        """(scores, labels) of the top-k neighbors, shapes (n, k); padding gets UNKNOWN."""
        scores, labels = [], []
        for i in range(0, len(queries), batch):
            d, idx = self.index.search(np.ascontiguousarray(queries[i : i + batch], np.float32), k)
            scores.append(d)
            lab = np.where(idx >= 0, self.labels[np.clip(idx, 0, None)], UNKNOWN)
            labels.append(lab)
        if not scores:
            return np.empty((0, k), np.float32), np.empty((0, k), object)
        return np.concatenate(scores), np.concatenate(labels)


def prototype_gallery(gallery):
    """One L2-normalised mean embedding per identity (Fadhilla et al. match against prototypes)."""
    vecs = gallery.index.reconstruct_n(0, gallery.index.ntotal)
    labs = sorted(set(gallery.labels))
    protos = np.stack([vecs[gallery.labels == lab].mean(axis=0) for lab in labs])
    g = Gallery.from_arrays(protos, labs)
    g.prototypes = True
    return g


def face_stats(gallery, embeddings, k, vote_norm="k"):
    """decide() fields for every face, independent of tau, delta, rho.

    Calling decide with thresholds that always pass keeps candidate, score, second_score and
    vote_ratio, so acceptance later is score >= tau and score - second >= delta and vote >= rho.
    vote_norm "candidate": the vote is count / min(K, vectors of the candidate in the gallery).
    """
    return _decide_rows(gallery, *gallery.search(embeddings, k), vote_norm)


def _decide_rows(gallery, scores, labels, vote_norm):
    counts = gallery.label_counts if vote_norm == "candidate" else None
    cand, top, second, vote = [], [], [], []
    for s_row, l_row in zip(scores, labels):
        d = decide(list(zip(l_row, s_row)), -np.inf, -np.inf, 0.0, vote_norm, counts)
        cand.append(d.candidate)
        top.append(d.score)
        second.append(d.second_score)
        vote.append(d.vote_ratio)
    return dict(
        cand=np.asarray(cand, dtype=object),
        score=np.asarray(top),
        second=np.asarray(second),
        vote=np.asarray(vote),
    )


def cached_face_stats(gallery, embeddings, k, vote_norm="k"):
    """face_stats, saved under $REPLAY_STATS_CACHE (if set) so that later replay calls on the same
    gallery, faces and K skip the search and decide(). The saved arrays are the computed ones, bit for
    bit. A miss searches once and saves every vote_norm. The key covers the gallery vectors and labels,
    the face embeddings, K, vote_norm, core/decision.py and the faiss version."""
    root = os.environ.get("REPLAY_STATS_CACHE")
    if not root:
        return face_stats(gallery, embeddings, k, vote_norm)
    h = hashlib.sha1(np.ascontiguousarray(embeddings))
    h.update(repr((embeddings.shape, str(embeddings.dtype), int(k), gallery.fingerprint, faiss.__version__)).encode())
    h.update(Path(decision.__file__).read_bytes())
    paths = {v: Path(root) / f"{h.hexdigest()}_{v}.npz" for v in VOTE_NORMS}
    if paths[vote_norm].exists():
        with np.load(paths[vote_norm]) as z:
            return {**{n: z[n] for n in z.files}, "cand": z["cand"].astype(object)}
    scores, labels = gallery.search(embeddings, k)
    Path(root).mkdir(parents=True, exist_ok=True)
    out = {}
    for v, path in paths.items():
        out[v] = _decide_rows(gallery, scores, labels, v)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **{**out[v], "cand": out[v]["cand"].astype(str)})
        os.replace(tmp, path)
    return out[vote_norm]


def accepted_mask(stats, tau, delta, rho):
    """Same acceptance test as decide(), on cached stats."""
    return (
        (stats["cand"] != UNKNOWN)
        & (stats["score"] >= tau)
        & (stats["score"] - stats["second"] >= delta)
        & (stats["vote"] >= rho)
    )


def norm_params(rule, p):
    """Effective decision parameters of a rule (B0: delta = rho = 0, B1: rho = 0)."""
    tau, delta, rho = p["tau"], p["delta"], p["rho"]
    if rule in ("B0", "FAD"):  # FAD accepts on the top-1 cosine only
        delta, rho = 0.0, 0.0
    elif rule == "B1":
        rho = 0.0
    return tau, delta, rho


def vote_norm_of(rule, p):
    """Vote normalisation of a rule's point: p["vote_norm"] (default "k") for the rules that use the
    vote, "k" for the others (their column must not claim a variant that changes nothing)."""
    v = p.get("vote_norm") or "k"
    if v not in VOTE_NORMS:
        raise ValueError(f"vote_norm must be one of {VOTE_NORMS}, not {v!r}")
    return v if rule in VOTE_RULES else "k"


def point_stats(lg, rule, p):
    """Neighbor stats of a log for one point. A LogData whose stats() takes only K (subclasses of the
    exploratory lanes) is called the old way for the default vote_norm."""
    v = vote_norm_of(rule, p)
    return lg.stats(int(p["top_k"])) if v == "k" else lg.stats(int(p["top_k"]), v)


class LogData:
    """One camera log with its faces filtered and a lazy per-K cache of neighbor stats."""

    def __init__(self, gallery, log_dir, camera, offset=0.0, keep_unaligned=False):
        faces, emb, meta = load_log(log_dir, camera)
        self.camera = camera
        self.offset = float(offset)
        self.n_total = len(faces)
        # every logged frame (also those whose faces are all unaligned), clip clock without offset
        self.frame_times = np.unique(faces["time_sec"].to_numpy(float))
        keep = np.ones(len(faces), bool) if keep_unaligned else faces["aligned"].to_numpy() == 1
        self.faces = faces[keep].reset_index(drop=True)
        self.rows = np.flatnonzero(keep)  # row numbers in the camera's csv/npy
        self.emb = emb[keep]
        self.clip_time = self.faces["time_sec"].to_numpy(float)
        self.time = self.clip_time + offset
        self.track = self.faces["track_id"].to_numpy(int)
        fps = float(meta.get("video_fps") or 25.0)
        self.interval = float(meta.get("frame_skip_recognition", 5)) / fps
        self.gallery, self._stats = gallery, {}

    def stats(self, k, vote_norm="k"):
        key = k if vote_norm == "k" else (k, vote_norm)  # the key of the default stays k
        if key not in self._stats:
            self._stats[key] = cached_face_stats(self.gallery, self.emb, k, vote_norm)
        return self._stats[key]


def sampled_mask(lg, interval):
    """Faces of the frames Fadhilla et al. would process: one frame at each instant 0, interval,
    2*interval ... of the clip clock (log time_sec, offset not added). For each instant the logged
    frame nearest to it (earlier one on a tie) is taken, with all its faces; frames are chosen among
    all logged frames, before unaligned faces are dropped, so a frame whose faces are all unaligned
    is sampled and matches nothing. An instant whose nearest logged frame is more than half a
    recognition interval away had no face logged and gives nothing. interval <= 0 keeps all faces."""
    if not interval or interval <= 0:
        return np.ones(len(lg.time), bool)
    ft = lg.frame_times
    if not len(ft):
        return np.zeros(len(lg.time), bool)
    inst = np.arange(0.0, ft[-1] + interval, interval)
    hi = np.clip(np.searchsorted(ft, inst), 0, len(ft) - 1)
    lo = np.clip(hi - 1, 0, len(ft) - 1)
    near = np.where(np.abs(ft[lo] - inst) <= np.abs(ft[hi] - inst), lo, hi)
    tol = lg.interval / 2 + 1e-6
    chosen = np.unique(ft[near[np.abs(ft[near] - inst) <= tol]])
    return np.isin(lg.clip_time, chosen)


def observations(logs, rule, p):
    """Observations of the given logs for one rule; B3 keeps rejected faces (label UNKNOWN)."""
    out, acc_total, labels = [], 0, set()
    for lg in logs:
        st = point_stats(lg, rule, p)
        tau, delta, rho = norm_params(rule, p)
        mask = accepted_mask(st, tau, delta, rho)
        if rule == "FAD":
            mask = mask & sampled_mask(lg, float(p["sample_interval"]))
        acc_total += int(mask.sum())
        labels.update(st["cand"][mask])
        take = np.ones(len(mask), bool) if rule == "B3" else mask
        for i in np.flatnonzero(take):
            out.append(
                Observation(
                    float(lg.time[i]),
                    lg.camera,
                    int(lg.track[i]),
                    str(st["cand"][i]) if mask[i] else UNKNOWN,
                )
            )
    return out, acc_total, labels


def accepted_faces(lg, session, rule, p):
    """The faces a rule accepts in one log: one row per face with its candidate identity.

    Columns: session, camera, row (csv row), frame, track_id, time (log time + offset), label,
    score, second_score, vote_ratio, rule, top_k, tau, delta, rho, vote_norm ("k" or "candidate"),
    hits, sample_interval, fad_prototypes (the last three only for rule FAD, NaN otherwise, so that FAD variants stay
    apart). Used to trace a confirmation back to the faces (and tracks) that caused it.
    """
    st = point_stats(lg, rule, p)
    tau, delta, rho = norm_params(rule, p)
    m = accepted_mask(st, tau, delta, rho)
    if rule == "FAD":
        m = m & sampled_mask(lg, float(p["sample_interval"]))
    f = lg.faces[m]
    fad = rule == "FAD"
    return pd.DataFrame(
        dict(
            session=session,
            camera=lg.camera,
            row=lg.rows[m],
            frame=f["frame"].to_numpy(),
            track_id=lg.track[m],
            time=lg.time[m],
            label=st["cand"][m],
            score=st["score"][m],
            second_score=st["second"][m],
            vote_ratio=st["vote"][m],
            rule=rule,
            top_k=int(p["top_k"]),
            tau=tau,
            delta=delta,
            rho=rho,
            vote_norm=vote_norm_of(rule, p),
            hits=float(p["hits"]) if fad else np.nan,
            sample_interval=float(p["sample_interval"]) if fad else np.nan,
            fad_prototypes=float(bool(getattr(lg.gallery, "prototypes", False))) if fad else np.nan,
        )
    )


def confirm_by_track_hits(observations, hits):
    """Present students and the time of the hit that confirmed them (Fadhilla et al.).

    A student is confirmed when one track has `hits` accepted matches of that identity (not
    necessarily consecutive). Counts are kept per (camera, track, identity), so matches on
    different tracks or cameras never add up. Untracked faces (track_id < 0) cannot confirm.
    """
    counts, out = {}, {}
    for o in sorted(observations, key=lambda o: o.time):
        if o.label == UNKNOWN or o.track_id < 0 or o.label in out:
            continue
        key = (o.camera, o.track_id, o.label)
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= hits:
            out[o.label] = o.time
    return out


def confirm(rule, obs, p, interval):
    """Confirmed identities and their confirmation time (rule B3 returns on-screen seconds
    instead of a time, so its time is taken as the first accepted-or-carried observation)."""
    if rule in ("B0", "B1", "B2"):
        return confirm_by_recognitions(obs, 1, 0.0)
    if rule == "B4":
        return confirm_by_recognitions(obs, int(p["n_min"]), float(p["min_gap"]))
    if rule == "FAD":
        return confirm_by_track_hits(obs, int(p["hits"]))
    on_screen = confirm_by_track_time(obs, float(p["d_min"]), interval)
    return {lab: _b3_confirm_time(obs, lab, float(p["d_min"]), interval) for lab in on_screen}


def _b3_confirm_time(obs, label, d_min, interval):
    """Time at which the merged on-screen time of 'label' reaches d_min (observations in time
    order, labels carried along tracks, same rules as confirm_by_track_time)."""
    obs = sorted(obs, key=lambda o: o.time)
    lo, hi = 0, len(obs)
    # confirm_by_track_time is monotone in the observation prefix, so bisect on it
    while lo < hi:
        mid = (lo + hi) // 2
        if label in confirm_by_track_time(obs[: mid + 1], d_min, interval):
            hi = mid
        else:
            lo = mid + 1
    return obs[lo].time + min(interval, max(0.0, d_min))


def result_row(session, camera, rule, p, logs, negative, obs_interval):
    obs, n_acc, ids = observations(logs, rule, p)
    conf = confirm(rule, obs, p, obs_interval)
    faces = sum(len(lg.faces) for lg in logs)
    times = sorted(conf.values())
    row = dict(
        session=session,
        camera=camera,
        rule=rule,
        negative=negative,
        **{k: (p.get(k) if k in RULE_PARAMS[rule] else np.nan) for k in PARAM_NAMES},
        vote_norm=vote_norm_of(rule, p),
        faces=faces,
        faces_unaligned_dropped=sum(lg.n_total - len(lg.faces) for lg in logs),
        accepted_faces=n_acc,
        accepted_identities=len(ids),
        confirmed=len(conf),
        confirmed_ids=";".join(sorted(conf)),
        ttc_median=float(np.median(times)) if times else np.nan,
        ttc_by_id=";".join(f"{k}@{v:.2f}" for k, v in sorted(conf.items(), key=lambda kv: kv[1])),
    )
    row["fpir"] = n_acc / faces if negative and faces else np.nan
    row["false_attendance"] = len(conf) if negative else np.nan
    return row


def param_points(rules, grid):
    """Distinct parameter dicts per rule from a dict of value lists (blanks for unused ones)."""
    seen, points = set(), []
    for rule in rules:
        used = RULE_PARAMS[rule]
        axes = [grid[k] if k in used else [None] for k in PARAM_NAMES]
        # vote_norm axis (only the vote rules have more than "k"); the key is left out of the point when
        # it is "k", so the points of the default rule are the dicts they always were
        norms = list(dict.fromkeys(grid.get("vote_norm") or ["k"])) if rule in VOTE_RULES else ["k"]
        for vals in itertools.product(*axes):
            for vn in norms:
                if vn not in VOTE_NORMS:
                    raise ValueError(f"vote_norm must be one of {VOTE_NORMS}, not {vn!r}")
                key = (rule, vals, vn)
                if key not in seen:
                    seen.add(key)
                    points.append((rule, {**dict(zip(PARAM_NAMES, vals)), **({} if vn == "k" else {"vote_norm": vn})}))
    return points


def replay(gallery, entries, points, keep_unaligned=False, interval=None, accepted_out=None):
    """Replays points = [(rule, params)] on entries = [dict(log_dir, camera, session, offset_sec,
    negative)]. Returns a DataFrame with one row per camera and one 'ALL' row per session.
    If accepted_out is a list, the accepted_faces table of every (camera, point) is appended."""
    sessions = {}
    for e in entries:
        sessions.setdefault(e["session"], []).append(e)
    rows = []
    for session, items in sessions.items():
        logs = [
            LogData(gallery, e["log_dir"], e["camera"], e.get("offset_sec", 0.0), keep_unaligned)
            for e in items
        ]
        negative = bool(items[0].get("negative", False))
        for rule, p in points:
            for lg in logs:
                rows.append(
                    result_row(session, lg.camera, rule, p, [lg], negative, interval or lg.interval)
                )
                if accepted_out is not None:
                    accepted_out.append(accepted_faces(lg, session, rule, p))
            rows.append(
                result_row(
                    session,
                    "ALL",
                    rule,
                    p,
                    logs,
                    negative,
                    interval or max(lg.interval for lg in logs),
                )
            )
    return pd.DataFrame(rows)


def read_entries(logs_dir=None, mapping=None, negative=False):
    """Entries from a mapping CSV (log_dir, camera, session[, offset_sec, negative]) or from
    every log under logs_dir (session = its directory)."""
    if mapping:
        df = pd.read_csv(mapping)
        base = Path(mapping).parent
        entries = []
        for r in df.to_dict("records"):
            d = Path(r["log_dir"])
            d = d if d.exists() or d.is_absolute() else base / d
            neg = (
                bool(r["negative"]) if "negative" in r and not pd.isna(r["negative"]) else negative
            )
            off = (
                float(r["offset_sec"])
                if "offset_sec" in r and not pd.isna(r["offset_sec"])
                else 0.0
            )
            entries.append(
                dict(
                    log_dir=d,
                    camera=str(r["camera"]),
                    session=str(r["session"]),
                    offset_sec=off,
                    negative=neg,
                )
            )
        return entries
    return [
        dict(log_dir=d, camera=c, session=str(d), offset_sec=0.0, negative=negative)
        for d, c in list_logs(logs_dir)
    ]


def _floats(text, cast=float):
    return [cast(x) for x in str(text).split(",") if x != ""]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--logs", help="directory searched for extract.py logs")
    ap.add_argument(
        "--mapping",
        help="CSV with columns log_dir, camera, session "
        "[, offset_sec, negative]; overrides --logs",
    )
    ap.add_argument("--index", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument(
        "--preset",
        help="comma list of presets (%s); one search per log serves all of them. "
        "Default paper_b2 if no rule/tau" % ", ".join(sorted(PRESETS)),
    )
    ap.add_argument(
        "--rule",
        help="comma list of B0..B4, FAD. With one preset (or none) it replaces the preset's rule; "
        "next to several presets it adds these rules with the default parameters (paper_b2 values) "
        "so that e.g. --preset paper_b0,paper_b1,paper_b2 --rule FAD runs B0, B1, B2 and FAD",
    )
    for name in ("tau", "delta", "rho", "top_k", "d_min", "n_min", "min_gap", "hits", "sample_interval"):
        ap.add_argument(f"--{name}", help="value or comma list (grid)")
    ap.add_argument(
        "--vote_norm",
        help="k (count / K, default) or candidate (count / min(K, vectors of the candidate)); "
        "comma list for a grid. Only B2, B3, B4 use the vote. Written to the vote_norm column",
    )
    ap.add_argument(
        "--fad_prototypes",
        action="store_true",
        help="FAD only: match against one mean embedding per identity (the paper's prototypes) "
        "instead of every gallery vector; B0..B4 are unaffected",
    )
    ap.add_argument(
        "--negative",
        action="store_true",
        help="treat all sessions as negative (no gallery identity present)",
    )
    ap.add_argument(
        "--keep_unaligned",
        action="store_true",
        help="keep faces that were not aligned (the paper drops them)",
    )
    ap.add_argument("--interval", type=float, help="seconds covered by one B3 observation")
    ap.add_argument(
        "--dump_accepted",
        help="also write the accepted faces (one row per face, see accepted_faces) to this CSV",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not (a.logs or a.mapping):
        ap.error("give --logs or --mapping")

    presets = [x for x in (a.preset or "paper_b2").split(",") if x]
    for x in presets:
        if x not in PRESETS:
            ap.error(f"unknown preset {x!r}; choose from {sorted(PRESETS)}")
    grid0 = {
        "top_k": [200],
        "tau": [0.62],
        "delta": [0.20],
        "rho": [0.8],
        "d_min": [1.0],
        "n_min": [1],
        "min_gap": [0.0],
        "hits": [3],  # FAD: paper value (confirm hits)
        "sample_interval": [5.0],  # FAD: paper value (seconds; 0 = every logged frame)
        "vote_norm": ["k"],
    }
    overrides = {}
    for name in PARAM_NAMES:
        v = getattr(a, name)
        if v is not None:
            overrides[name] = _floats(v, int if name in ("top_k", "n_min", "hits") else float)
    if a.vote_norm:
        overrides["vote_norm"] = _floats(a.vote_norm, str)
        bad = [x for x in overrides["vote_norm"] if x not in VOTE_NORMS]
        if bad:
            ap.error(f"--vote_norm must be {VOTE_NORMS}, not {bad}")
    # (rules, grid) per group; the points of all groups are concatenated and de-duplicated
    groups = []
    if a.rule and len(presets) == 1:
        base = PRESETS[presets[0]]
        groups.append((a.rule.upper().split(","), {**grid0, **{k: [v] for k, v in base.items() if k != "rule"}}))
    else:
        for x in presets:
            base = PRESETS[x]
            groups.append(([base["rule"]], {**grid0, **{k: [v] for k, v in base.items() if k != "rule"}}))
        if a.rule:
            groups.append((a.rule.upper().split(","), dict(grid0, **{k: [v] for k, v in PRESETS["paper_b2"].items() if k != "rule"})))
    points, seen = [], set()
    for rules, grid in groups:
        for rule, p in param_points(rules, {**grid, **overrides}):
            key = (rule, tuple(p.items()))
            if key not in seen:
                seen.add(key)
                points.append((rule, p))
    rules = sorted({r for r, _ in points})
    entries = read_entries(a.logs, a.mapping, a.negative)
    gallery = Gallery.from_files(a.index, a.labels)
    if a.fad_prototypes:
        if rules != ["FAD"]:
            ap.error("--fad_prototypes needs --rule FAD alone (B0..B4 use every gallery vector)")
        gallery = prototype_gallery(gallery)
    acc = [] if a.dump_accepted else None
    df = replay(gallery, entries, points, a.keep_unaligned, a.interval, acc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    if acc is not None:
        Path(a.dump_accepted).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(acc, ignore_index=True).to_csv(a.dump_accepted, index=False)
    print(f"{len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
