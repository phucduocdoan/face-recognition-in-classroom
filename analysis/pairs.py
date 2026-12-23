"""Label-free face-verification benchmark built from tracker output (reviewer R2.4).

Genuine pair: two faces of one track, at least --min_dt seconds apart.
Impostor pair: faces from two sessions that cannot share a person: different class_label, or the
same generic label (default 'other_class') in different sessions. Two tracks of one session are
never an impostor pair (an ID switch may make them the same person).

Camera strata use the physical camera (column camera of pairs.csv and of each face, "cam"):
camera_serial of --cameras_index (downloads/logs/index.csv) overridden by --overrides
(docs/camera_overrides.csv), shown as camera_name where known. The clip file stem stays in the
face key (camera_a, camera_b). Clips whose camera is unidentified get no camera stratum.

Uncertainty (--n_boot, CLI default 1000): percentile 95% intervals for TAR@FAR 1e-3 and EER from
a cluster bootstrap over tracks. Tracks are drawn with replacement; a genuine pair is weighted by
its track's multiplicity, an impostor pair by the product of its two. There are no identity
labels, so one person's many tracks count as independent and the intervals are optimistically
narrow. Pair sampling noise is not included. Draws (boot.csv) are aligned across embedders that
score the same pairs, so differences can be taken draw by draw.

Index CSV (downloads/logs/index.csv): one row per log directory with columns
  log_dir      directory of <camera>.csv/.npy/.json (absolute, or relative to --logs / cwd)
  class_label  e.g. class_1, other_class
  session      session id, e.g. '2025-07-15 evening'; if missing it is built from
               date + start_time (morning <12h, afternoon <17h, else evening)
  camera       optional; if filled the row applies to that camera only
Logs without an index row are skipped (counted in summary.json).

Comparing embedders: pairs.csv stores each face as the key (log_dir relative to --logs, camera,
frame, track_id). Row order differs between embedders unless detection is identical, so extract
the other embedding set into a second root with the same relative layout and run
  python -m analysis.pairs --logs ROOT2 --index_csv ... --out_dir OUT2 --pairs_in OUT1/pairs.csv
which re-scores exactly those pairs (pairs with a missing key are dropped and counted).

Outputs in out_dir: pairs.csv (keys + cosine), metrics.csv (TAR@FAR, EER per stratum),
roc.csv, contamination.csv, summary.json.

Noise: a tracker ID switch makes a "genuine" pair of two people. contamination.csv gives the
share of genuine pairs with cosine < --low_cos per camera (a different-person pair is almost
always below it; for reference the share of impostor pairs below it is also given).
--drop_low_genuine removes those pairs before the metrics. Off by default: it deletes the
hardest true genuine pairs too, so it makes every embedder look better (optimistic bound).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.logio import list_logs, load_log

FARS = (1e-2, 1e-3, 1e-4)
KEY = ["dir", "camera", "frame", "track_id"]
SIZE_BINS = (0, 20, 30, 40, 60, 1e9)
UNKNOWN_CAM = "UNIDENTIFIED"
BOOT_FAR = 1e-3


# ---------------------------------------------------------------- index


def _block(t):
    h = int(str(t).split(":")[0])
    return "morning" if h < 12 else "afternoon" if h < 17 else "evening"


def read_index(path):
    """Returns the index DataFrame with columns log_dir, camera, class_label, session."""
    df = pd.read_csv(path)
    if "session" not in df:
        df["session"] = df["date"].astype(str) + " " + df["start_time"].map(_block)
    if "camera" not in df:
        df["camera"] = np.nan
    return df[["log_dir", "camera", "class_label", "session"]]


def _lookup(index, root):
    """Maps resolved log dir -> list of index rows."""
    out = {}
    for r in index.itertuples():
        p = Path(r.log_dir)
        for c in ([p] if p.is_absolute() else [Path(root) / p, p]):
            out.setdefault(str(c.resolve()), []).append(r)
    return out


def read_cameras(cameras_index=None, overrides=None):
    """Maps (log dir name, clip stem) -> physical camera. Missing files are skipped."""
    serial, names = {}, {}
    for path in (cameras_index, overrides):  # overrides come last and win
        if not path or not Path(path).exists():
            continue
        for r in pd.read_csv(path).to_dict("records"):
            s = r.get("camera_serial")
            if pd.isna(s):
                continue
            serial[(Path(r["log_dir"]).name, r["camera"])] = s
            n = r.get("camera_name")
            if s != UNKNOWN_CAM and isinstance(n, str) and n != "unknown":
                names[s] = n
    return {k: names.get(s, s) for k, s in serial.items()}


# ---------------------------------------------------------------- collecting faces


def collect(root, index, rng=None, faces_per_track=10, aligned_only=False, need=None, cams=None):
    """Reads logs and keeps a subset of faces.

    Sampling mode (need=None): up to faces_per_track random faces per track.
    Keyed mode: need = DataFrame of KEY rows; only those faces are kept.
    Returns (faces DataFrame, embeddings, n_logs_skipped).
    """
    look = _lookup(index, root)
    root = Path(root).resolve()
    parts, embs, skipped = [], [], 0
    for log_dir, camera in list_logs(root):
        rows = [
            r
            for r in look.get(str(Path(log_dir).resolve()), [])
            if pd.isna(r.camera) or r.camera == camera
        ]
        if not rows:
            skipped += 1
            continue
        rel = str(Path(log_dir).resolve().relative_to(root))
        faces, emb, _ = load_log(log_dir, camera)
        faces = faces.reset_index(drop=True)
        faces["dir"] = rel
        faces["row"] = np.arange(len(faces))
        faces = faces.drop_duplicates(["frame", "track_id"])  # keys must be unique
        if aligned_only:
            faces = faces[faces["aligned"] == 1]
        if need is not None:
            n = need[(need["dir"] == rel) & (need["camera"] == camera)][["frame", "track_id"]]
            faces = faces.merge(n.drop_duplicates(), on=["frame", "track_id"])
        else:
            rank = pd.Series(rng.random(len(faces)), index=faces.index)
            rank = rank.groupby(faces["track_id"]).rank(method="first")
            faces = faces[rank.to_numpy() <= faces_per_track]
        if faces.empty:
            continue
        faces["class_label"] = rows[0].class_label
        faces["session"] = rows[0].session
        faces["cam"] = (cams or {}).get((Path(log_dir).name, camera), camera.split("__")[0])
        faces["h"] = faces["y2"] - faces["y1"]
        parts.append(faces[KEY + ["time_sec", "h", "class_label", "session", "cam"]])
        embs.append(emb[faces["row"].to_numpy()])
    if not parts:
        return pd.DataFrame(columns=KEY), np.empty((0, 512), np.float32), skipped
    return pd.concat(parts, ignore_index=True), np.concatenate(embs), skipped


# ---------------------------------------------------------------- pair sampling


def genuine_pairs(faces, rng, min_dt=2.0, per_track=10):
    """Returns (i, j) position arrays: pairs inside one track at least min_dt s apart."""
    ii, jj = [], []
    for _, g in faces.groupby(["dir", "camera", "track_id"]):
        pos = g.index.to_numpy()
        t = g["time_sec"].to_numpy()
        a, b = np.triu_indices(len(pos), 1)
        ok = np.abs(t[a] - t[b]) >= min_dt
        a, b = a[ok], b[ok]
        if len(a) > per_track:
            k = rng.permutation(len(a))[:per_track]
            a, b = a[k], b[k]
        ii.extend(pos[a])
        jj.extend(pos[b])
    return np.asarray(ii, int), np.asarray(jj, int)


def impostor_pairs(faces, rng, n, generic=("other_class",), pool=None, max_rounds=50):
    """Random pairs from different classes (or generic label, different session), no repeats."""
    pool = np.arange(len(faces)) if pool is None else np.asarray(pool)
    if len(pool) < 2 or n <= 0:
        return np.empty(0, int), np.empty(0, int)
    ses = faces["session"].astype("category").cat.codes.to_numpy()
    cls = faces["class_label"].to_numpy()
    gen = np.isin(cls, generic)
    got = set()
    for _ in range(max_rounds):
        a = pool[rng.integers(0, len(pool), 2 * n)]
        b = pool[rng.integers(0, len(pool), 2 * n)]
        ok = (ses[a] != ses[b]) & ((cls[a] != cls[b]) | gen[a])
        for x, y in zip(a[ok], b[ok]):
            got.add((min(x, y), max(x, y)))
            if len(got) >= n:
                break
        if len(got) >= n:
            break
    arr = np.asarray(sorted(got), int).reshape(-1, 2)
    arr = arr[rng.permutation(len(arr))]
    return arr[:, 0], arr[:, 1]


# ---------------------------------------------------------------- metrics


def tar_at_far(gen, imp, far):
    """TAR at the threshold where at most far*n_imp impostors score above it."""
    n = len(imp)
    if n == 0 or len(gen) == 0:
        return np.nan
    k = int(np.floor(far * n))
    if k >= n:
        return 1.0
    thr = np.sort(imp)[::-1][k]
    return float(np.mean(gen > thr))


def eer(gen, imp):
    """Equal error rate (mean of FAR and FRR at the closest threshold)."""
    if len(gen) == 0 or len(imp) == 0:
        return np.nan
    thr = np.unique(np.concatenate([gen, imp]))
    imp_s, gen_s = np.sort(imp), np.sort(gen)
    far = 1 - np.searchsorted(imp_s, thr, "left") / len(imp)
    frr = np.searchsorted(gen_s, thr, "left") / len(gen)
    i = np.argmin(np.abs(far - frr))
    return float((far[i] + frr[i]) / 2)


def roc_points(gen, imp, n_points=200):
    """(far, tar, threshold) at n_points FAR values spaced geometrically from 1/n_imp to 1."""
    if len(gen) == 0 or len(imp) == 0:
        return []
    imp_s = np.sort(imp)[::-1]
    out = []
    for far in np.unique(np.geomspace(1 / len(imp), 1, n_points)):
        k = min(int(np.floor(far * len(imp))), len(imp) - 1)
        thr = imp_s[k]
        out.append((far, float(np.mean(gen > thr)), float(thr)))
    return out


def metric_row(stratum, gen, imp):
    """One metrics.csv row: counts, TAR@FAR (+ whether the FAR is resolvable), EER."""
    row = {"stratum": stratum, "n_genuine": len(gen), "n_impostor": len(imp)}
    for far in FARS:
        row[f"tar@{far:g}"] = tar_at_far(gen, imp, far)
        row[f"resolvable@{far:g}"] = bool(far * len(imp) >= 10)
    row["eer"] = eer(gen, imp)
    return row


def _strata(pairs):
    """(name, genuine pairs, impostor pairs) for all, per camera and per face height."""
    gen_p = pairs[pairs["label"] == 1]
    imp_g = pairs[(pairs["label"] == 0) & (pairs["scope"] == "global")]
    strata = [("all", gen_p, imp_g)]
    for cam, g in gen_p[gen_p["camera"] != UNKNOWN_CAM].groupby("camera"):
        imp_c = pairs[(pairs["label"] == 0) & (pairs["scope"] == "cam") & (pairs["camera"] == cam)]
        strata.append((f"camera={cam}", g, imp_c))
    for lo, hi in zip(SIZE_BINS[:-1], SIZE_BINS[1:]):
        name = f"height={lo:g}-{hi:g}" if hi < 1e8 else f"height>={lo:g}"
        sel = lambda d: d[(d["min_h"] >= lo) & (d["min_h"] < hi)]
        strata.append((name, sel(gen_p), sel(imp_g)))
    return strata


def weighted_metrics(gen, imp, far=BOOT_FAR):
    """Returns f(w_gen, w_imp) -> (TAR@FAR, EER) with integer pair weights; scores sorted once."""
    og, oi = np.argsort(gen, kind="stable"), np.argsort(imp, kind="stable")
    g, i = gen[og], imp[oi]
    thr = np.unique(np.concatenate([g, i]))
    i_below, g_below = np.searchsorted(i, thr, "left"), np.searchsorted(g, thr, "left")

    def f(w_gen, w_imp):
        cg = np.concatenate([[0], np.cumsum(w_gen[og])])
        ci = np.concatenate([[0], np.cumsum(w_imp[oi])])
        ng, ni = cg[-1], ci[-1]
        if ng == 0 or ni == 0:
            return np.nan, np.nan
        # impostor weight above the threshold must be at most floor(far * ni)
        k = np.floor(far * ni)
        j = np.searchsorted(ci, ni - k, "left") - 1
        tar = 1.0 if k >= ni else (ng - cg[np.searchsorted(g, i[j], "right")]) / ng
        fa, fr = 1 - ci[i_below] / ni, cg[g_below] / ng
        m = np.argmin(np.abs(fa - fr))
        return float(tar), float((fa[m] + fr[m]) / 2)

    return f


def bootstrap(pairs, n_boot=1000, seed=0, drop_low_genuine=False, low_cos=0.2):
    """Track-cluster bootstrap. Returns DataFrame stratum, draw, tar (at BOOT_FAR), eer."""
    if drop_low_genuine:
        pairs = pairs[(pairs["label"] == 0) | (pairs["cos"] >= low_cos)]
    pairs = pairs.reset_index(drop=True)
    cols = [[f"{c}_{s}" for c in ("dir", "camera", "track_id")] for s in "ab"]
    both = pd.concat([pairs[c].set_axis(["d", "c", "t"], axis=1) for c in cols])
    codes = both.groupby(["d", "c", "t"]).ngroup().to_numpy()
    ta, tb = codes[: len(pairs)], codes[len(pairs) :]
    n_tracks = codes.max() + 1
    strata = []
    for name, g, i in _strata(pairs):
        if len(g) and len(i):
            f = weighted_metrics(g["cos"].to_numpy(), i["cos"].to_numpy())
            strata.append((name, f, ta[g.index], ta[i.index], tb[i.index]))
    rng = np.random.default_rng(seed)
    out = []
    for draw in range(n_boot):
        m = np.bincount(rng.integers(0, n_tracks, n_tracks), minlength=n_tracks)
        for name, f, g, ia, ib in strata:
            out.append((name, draw, *f(m[g], m[ia] * m[ib])))
    return pd.DataFrame(out, columns=["stratum", "draw", "tar", "eer"])


def intervals(boot):
    """95% percentile intervals per stratum from bootstrap draws."""
    q = boot.groupby("stratum")[["tar", "eer"]].quantile([0.025, 0.975]).unstack()
    names = {"tar": f"tar@{BOOT_FAR:g}", "eer": "eer"}
    q.columns = [f"{names[m]}_{'lo' if p < 0.5 else 'hi'}" for m, p in q.columns]
    return q.reset_index()


def evaluate(pairs, low_cos=0.2, drop_low_genuine=False):
    """pairs: DataFrame with label (1 genuine / 0 impostor), cos, camera, min_h, scope.

    scope 'global' impostors serve overall and size strata; scope 'cam' impostors (both faces
    of the pair from the camera in column camera) serve the camera strata.
    Returns (metrics, roc, contamination) DataFrames.
    """
    gen_all = pairs[pairs["label"] == 1]
    gen_cam = gen_all[gen_all["camera"] != UNKNOWN_CAM]
    contam = []
    for cam, g in [("all", gen_all), *gen_cam.groupby("camera")]:
        imp = pairs[
            (pairs["label"] == 0)
            & (
                pairs["scope"] == "global"
                if cam == "all"
                else (pairs["camera"] == cam) & (pairs["scope"] == "cam")
            )
        ]
        contam.append(
            {
                "camera": cam,
                "n_genuine": len(g),
                "genuine_below_low_cos": float(np.mean(g["cos"] < low_cos)) if len(g) else np.nan,
                "impostor_below_low_cos": (
                    float(np.mean(imp["cos"] < low_cos)) if len(imp) else np.nan
                ),
                "low_cos": low_cos,
            }
        )
    if drop_low_genuine:
        pairs = pairs[(pairs["label"] == 0) | (pairs["cos"] >= low_cos)]
    metrics, roc = [], []
    for name, g, i in _strata(pairs):
        g, i = g["cos"].to_numpy(), i["cos"].to_numpy()
        metrics.append(metric_row(name, g, i))
        roc += [
            {"stratum": name, "far": f, "tar": t, "threshold": th} for f, t, th in roc_points(g, i)
        ]
    return pd.DataFrame(metrics), pd.DataFrame(roc), pd.DataFrame(contam)


# ---------------------------------------------------------------- build / score


def _keys(faces, pos, suffix):
    d = faces.loc[pos, KEY].reset_index(drop=True)
    d.columns = [f"{c}_{suffix}" for c in KEY]
    return d


def build_pairs(
    faces, rng, min_dt=2.0, genuine_per_track=10, n_impostor=200000, generic=("other_class",)
):
    """Samples pairs. Returns DataFrame: keys a/b, label, scope, camera, dt, min_h, classes."""
    parts = []

    def add(i, j, label, scope, camera):
        d = pd.concat([_keys(faces, i, "a"), _keys(faces, j, "b")], axis=1)
        d["label"], d["scope"], d["camera"] = label, scope, camera
        d["dt"] = np.abs(faces.loc[i, "time_sec"].to_numpy() - faces.loc[j, "time_sec"].to_numpy())
        d["min_h"] = np.minimum(faces.loc[i, "h"].to_numpy(), faces.loc[j, "h"].to_numpy())
        d["sess_a"], d["sess_b"] = (
            faces.loc[i, "session"].to_numpy(),
            faces.loc[j, "session"].to_numpy(),
        )
        parts.append(d)

    gi, gj = genuine_pairs(faces, rng, min_dt, genuine_per_track)
    add(gi, gj, 1, "global", faces.loc[gi, "cam"].to_numpy())
    ii, jj = impostor_pairs(faces, rng, n_impostor, generic)
    add(ii, jj, 0, "global", "any")
    for cam in sorted(set(faces["cam"]) - {UNKNOWN_CAM}):
        ci, cj = impostor_pairs(
            faces, rng, n_impostor, generic, pool=np.flatnonzero(faces["cam"] == cam)
        )
        add(ci, cj, 0, "cam", cam)
    return pd.concat(parts, ignore_index=True)


def score_pairs(pairs, faces, emb):
    """Adds column cos; drops pairs whose faces are not in faces. Returns (pairs, n_dropped)."""
    idx = pd.MultiIndex.from_frame(faces[KEY])
    ia = idx.get_indexer(pd.MultiIndex.from_frame(pairs[[f"{c}_a" for c in KEY]]))
    ib = idx.get_indexer(pd.MultiIndex.from_frame(pairs[[f"{c}_b" for c in KEY]]))
    ok = (ia >= 0) & (ib >= 0)
    out = pairs[ok].copy()
    out["cos"] = np.einsum("ij,ij->i", emb[ia[ok]], emb[ib[ok]])
    return out.reset_index(drop=True), int((~ok).sum())


def run(
    logs,
    index_csv,
    out_dir,
    seed=0,
    min_dt=2.0,
    faces_per_track=10,
    genuine_per_track=10,
    n_impostor=200000,
    low_cos=0.2,
    drop_low_genuine=False,
    pairs_in=None,
    aligned_only=False,
    generic=("other_class",),
    cameras_index=None,
    overrides=None,
    n_boot=0,
):
    """Full pipeline; writes the output files and returns the summary dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    index = read_index(index_csv)
    cams = read_cameras(cameras_index, overrides)
    if pairs_in:
        pairs = pd.read_csv(pairs_in)
        need = pd.concat([pairs[[f"{c}_{s}" for c in KEY]].set_axis(KEY, axis=1) for s in "ab"])
        faces, emb, skipped = collect(logs, index, aligned_only=aligned_only, need=need, cams=cams)
    else:
        faces, emb, skipped = collect(logs, index, rng, faces_per_track, aligned_only, cams=cams)
        pairs = build_pairs(faces, rng, min_dt, genuine_per_track, n_impostor, generic)
    pairs, dropped = score_pairs(pairs, faces, emb)
    pairs.to_csv(out_dir / "pairs.csv", index=False)
    metrics, roc, contam = evaluate(pairs, low_cos, drop_low_genuine)
    if n_boot:
        boot = bootstrap(pairs, n_boot, seed, drop_low_genuine, low_cos)
        boot.to_csv(out_dir / "boot.csv", index=False)
        metrics = metrics.merge(intervals(boot), on="stratum", how="left")
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    roc.to_csv(out_dir / "roc.csv", index=False)
    contam.to_csv(out_dir / "contamination.csv", index=False)
    summary = {
        "seed": seed,
        "n_faces": len(faces),
        "logs_without_index_row": skipped,
        "pairs_dropped_missing_keys": dropped,
        "n_genuine": int((pairs["label"] == 1).sum()),
        "n_impostor_global": int(((pairs["label"] == 0) & (pairs["scope"] == "global")).sum()),
        "drop_low_genuine": drop_low_genuine,
        "low_cos": low_cos,
        "min_dt": min_dt,
        "n_boot": n_boot,
        "pairs_in": str(pairs_in) if pairs_in else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--logs", required=True, help="root with extract.py logs")
    ap.add_argument("--index_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_dt", type=float, default=2.0, help="seconds between genuine faces")
    ap.add_argument("--faces_per_track", type=int, default=10)
    ap.add_argument("--genuine_per_track", type=int, default=10)
    ap.add_argument(
        "--n_impostor",
        type=int,
        default=200000,
        help="impostor pairs for the global set and for each camera",
    )
    ap.add_argument("--low_cos", type=float, default=0.2)
    ap.add_argument(
        "--drop_low_genuine",
        action="store_true",
        help="drop genuine pairs with cosine < low_cos (optimistic; see docstring)",
    )
    ap.add_argument("--aligned_only", action="store_true")
    ap.add_argument("--generic_labels", nargs="*", default=["other_class"])
    ap.add_argument("--pairs_in", default=None, help="pairs.csv of another run to re-score")
    ap.add_argument("--cameras_index", default="downloads/logs/index.csv")
    ap.add_argument("--overrides", default="docs/camera_overrides.csv")
    ap.add_argument("--n_boot", type=int, default=1000, help="track bootstrap draws (0: none)")
    a = ap.parse_args()
    print(
        json.dumps(
            run(
                a.logs,
                a.index_csv,
                a.out_dir,
                a.seed,
                a.min_dt,
                a.faces_per_track,
                a.genuine_per_track,
                a.n_impostor,
                a.low_cos,
                a.drop_low_genuine,
                a.pairs_in,
                a.aligned_only,
                tuple(a.generic_labels),
                a.cameras_index,
                a.overrides,
                a.n_boot,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
