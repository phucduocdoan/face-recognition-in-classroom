"""Offline replay of the attendance decisions on extract.py logs against a gallery.

Per face: top-K search, then core.decision.decide with (tau, delta, rho). Per rule, accepted
faces become observations for the confirmation functions in core.confirmation:
  B0  cosine top-1 with threshold tau (delta = rho = 0), first accepted face confirms
  B1  + margin delta (rho = 0), first accepted face confirms
  B2  + top-K vote rho, first accepted face confirms          (n_min = 1, min_gap = 0)
  B3  B2 decision, labels carried along tracks, confirmed at d_min seconds on screen
  B4  B2 decision, n_min accepted faces at least min_gap seconds apart
The search runs once per (log, K); acceptance is a vectorized comparison on the cached
(candidate, score, second_score, vote_ratio) that decide() returns, so grids are cheap.
Confirmation is per session: the union of the cameras of that session (log time + offset_sec).

Example:
  python -m analysis.replay --logs downloads/logs --index g.index --labels g.pkl --rule B2 \
      --tau .62 --delta .2 --rho .8 --top_k 200 --out out.csv
"""

import argparse
import itertools
import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from analysis.logio import list_logs, load_log
from config.settings import PRESETS
from core.confirmation import Observation, confirm_by_recognitions, confirm_by_track_time
from core.decision import UNKNOWN, decide

RULES = ("B0", "B1", "B2", "B3", "B4")
# Parameters that matter for each rule; the others are blanked so grids do not repeat points.
RULE_PARAMS = {
    "B0": ("top_k", "tau"),
    "B1": ("top_k", "tau", "delta"),
    "B2": ("top_k", "tau", "delta", "rho"),
    "B3": ("top_k", "tau", "delta", "rho", "d_min"),
    "B4": ("top_k", "tau", "delta", "rho", "n_min", "min_gap"),
}
PARAM_NAMES = ("top_k", "tau", "delta", "rho", "d_min", "n_min", "min_gap")


class Gallery:
    """FAISS inner-product index plus one label per vector."""

    def __init__(self, index, labels):
        if index.ntotal != len(labels):
            raise ValueError(f"{index.ntotal} vectors but {len(labels)} labels")
        self.index, self.labels = index, np.asarray([str(x) for x in labels], dtype=object)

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


def face_stats(gallery, embeddings, k):
    """decide() fields for every face, independent of tau, delta, rho.

    Calling decide with thresholds that always pass keeps candidate, score, second_score and
    vote_ratio, so acceptance later is score >= tau and score - second >= delta and vote >= rho.
    """
    scores, labels = gallery.search(embeddings, k)
    cand, top, second, vote = [], [], [], []
    for s_row, l_row in zip(scores, labels):
        d = decide(list(zip(l_row, s_row)), -np.inf, -np.inf, 0.0)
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
    if rule == "B0":
        delta, rho = 0.0, 0.0
    elif rule == "B1":
        rho = 0.0
    return tau, delta, rho


class LogData:
    """One camera log with its faces filtered and a lazy per-K cache of neighbor stats."""

    def __init__(self, gallery, log_dir, camera, offset=0.0, keep_unaligned=False):
        faces, emb, meta = load_log(log_dir, camera)
        self.camera = camera
        self.n_total = len(faces)
        keep = np.ones(len(faces), bool) if keep_unaligned else faces["aligned"].to_numpy() == 1
        self.faces = faces[keep].reset_index(drop=True)
        self.rows = np.flatnonzero(keep)  # row numbers in the camera's csv/npy
        self.emb = emb[keep]
        self.time = self.faces["time_sec"].to_numpy(float) + offset
        self.track = self.faces["track_id"].to_numpy(int)
        fps = float(meta.get("video_fps") or 25.0)
        self.interval = float(meta.get("frame_skip_recognition", 5)) / fps
        self.gallery, self._stats = gallery, {}

    def stats(self, k):
        if k not in self._stats:
            self._stats[k] = face_stats(self.gallery, self.emb, k)
        return self._stats[k]


def observations(logs, rule, p):
    """Observations of the given logs for one rule; B3 keeps rejected faces (label UNKNOWN)."""
    out, acc_total, labels = [], 0, set()
    for lg in logs:
        st = lg.stats(int(p["top_k"]))
        tau, delta, rho = norm_params(rule, p)
        mask = accepted_mask(st, tau, delta, rho)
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
    score, second_score, vote_ratio, rule, top_k, tau, delta, rho. Used to trace a confirmation
    back to the faces (and tracks) that caused it.
    """
    st = lg.stats(int(p["top_k"]))
    tau, delta, rho = norm_params(rule, p)
    m = accepted_mask(st, tau, delta, rho)
    f = lg.faces[m]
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
        )
    )


def confirm(rule, obs, p, interval):
    """Confirmed identities and their confirmation time (rule B3 returns on-screen seconds
    instead of a time, so its time is taken as the first accepted-or-carried observation)."""
    if rule in ("B0", "B1", "B2"):
        return confirm_by_recognitions(obs, 1, 0.0)
    if rule == "B4":
        return confirm_by_recognitions(obs, int(p["n_min"]), float(p["min_gap"]))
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
        for vals in itertools.product(*axes):
            key = (rule, vals)
            if key not in seen:
                seen.add(key)
                points.append((rule, dict(zip(PARAM_NAMES, vals))))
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
    ap.add_argument("--preset", choices=sorted(PRESETS), help="default paper_b2 if no rule/tau")
    ap.add_argument("--rule", help="comma list of B0..B4")
    for name in ("tau", "delta", "rho", "top_k", "d_min", "n_min", "min_gap"):
        ap.add_argument(f"--{name}", help="value or comma list (grid)")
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

    base = dict(PRESETS[a.preset or "paper_b2"])
    grid = {
        "top_k": [200],
        "tau": [0.62],
        "delta": [0.20],
        "rho": [0.8],
        "d_min": [1.0],
        "n_min": [1],
        "min_gap": [0.0],
    }
    grid.update({k: [v] for k, v in base.items() if k != "rule"})
    rules = [base["rule"]]
    if a.rule:
        rules = a.rule.upper().split(",")
    for name in PARAM_NAMES:
        v = getattr(a, name)
        if v is not None:
            grid[name] = _floats(v, int if name in ("top_k", "n_min") else float)
    entries = read_entries(a.logs, a.mapping, a.negative)
    gallery = Gallery.from_files(a.index, a.labels)
    acc = [] if a.dump_accepted else None
    df = replay(gallery, entries, param_points(rules, grid), a.keep_unaligned, a.interval, acc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    if acc is not None:
        Path(a.dump_accepted).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(acc, ignore_index=True).to_csv(a.dump_accepted, index=False)
    print(f"{len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
