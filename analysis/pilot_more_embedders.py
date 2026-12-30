"""Embedders B, C, F, G, H, I on the class_1 15/07 evening pilot only (response letter R1.7, R1.11). EXPLORATORY.

v1 Table 4 models with weights but no stored embeddings. Stages (repo root, one at a time):
  crops                    align once (same FaceAligner and read_boxes as scripts/reembed.py) the faces the
                           pilot needs: all rows of the 6 calibration/test clips, and of the gallery clips only
                           the rows that are gallery vectors. Temporary cache below --out (face images: delete).
  embed --model B          embed the cached crops with one model: logs of the 6 clips to
                           downloads/logs_emb/<model>/ (reembed.py format), gallery to --out/gallery_B.npz
  verify                   embed the cache with D and compare with the stored D logs and gallery
  calibrate --models B ..  scripts/calibrate_baselines.py procedure, vote candidate (tables) and k (sweep)
  replay --models B ..     two-outcome tables, absent / LOO runs, statistics (analysis/pilot_funnel.py)
  roc --models D B ..      threshold sweep, copy of stage_roc of the pilot_rules lane

No X/Y/Z/W log is read.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SESSION = "2025-07-15_evening"
RES = ROOT / "downloads/results"
OUT = RES / "pilot_more_embedders"
OLD_CAL = RES / "baseline_calib_ungated"
GS = RES / "gallery_source"
TEST = ("T07", "T06", "T02")
SESS = ("calib", *TEST)
NEW = ("B", "C", "F", "G", "H", "I")


def gallery_rows(crop_map):
    """Gallery vectors of the ungated recalibration: mapped, aligned crops -> (clip, row, label), grouped by
    clip in order of first appearance (the order of calibrate_baselines.stage_gallery)."""
    ok = crop_map[crop_map.mapped & (crop_map.aligned == 1)]
    order = {c: i for i, c in enumerate(dict.fromkeys(ok["clip"]))}
    ok = ok.iloc[np.argsort(ok["clip"].map(order).to_numpy(), kind="stable")]
    return ok[["clip", "row", "label"]].astype({"row": int, "label": str}).reset_index(drop=True)


def thresholds_text(chosen):
    """File read by pilot_funnel.read_thresholds, from {'B0': point, 'B2': point}."""
    b0, b2 = chosen["B0"], chosen["B2"]
    return f"tau: {b2['tau']}\ndelta: {b2['delta']}\nrho: {b2['rho']}\ntop_k: 200\ntau_b0: {b0['tau']}\n"


def oracle_tau(passed_scores, n_faces, target):
    """Lowest tau with at most target * n_faces false accepts (accept: score >= tau); -1 = any tau."""
    v = np.sort(passed_scores)[::-1]
    k = int(np.floor(target * n_faces))
    return float(np.nextafter(v[k], np.inf)) if len(v) > k else -1.0


def log_dir(model):
    """Stored logs of a model on the pilot evening; A's are the extract.py logs."""
    if model == "A":
        return ROOT / "downloads/logs" / SESSION
    return ROOT / "downloads/logs_emb" / model_tag(model) / SESSION


def check_new(model):
    """embed writes logs: refuse anything that could overwrite the stored A, D, E, Q logs."""
    if model not in NEW:
        raise SystemExit(f"embed only writes {', '.join(NEW)}, not {model!r}")


def eval_clips():
    from reconstruct_gallery import SPLIT_OF

    return list(SPLIT_OF)


def index_rows():
    idx = pd.read_csv(ROOT / "downloads/logs/index.csv")
    idx = idx[idx.log_dir.map(lambda p: Path(p).name) == SESSION]
    return dict(zip(idx.camera, idx.video_path))


def model_tag(model):
    from reembed import resolve_embedder

    return resolve_embedder(model)[1]


# ------------------------------------------------------------------ crops / embed
def stage_crops(a):
    from core.aligner import FaceAligner
    from reembed import read_boxes

    cache = a.out / "tmp_crops"
    cache.mkdir(parents=True, exist_ok=True)
    gal = gallery_rows(pd.read_csv(OLD_CAL / "crop_row_map.csv", dtype={"label": str}))
    videos = index_rows()
    aligner = FaceAligner(enabled=True, device=a.device)
    for clip in dict.fromkeys([*gal["clip"], *eval_clips()]):
        dst = cache / f"{clip}.npz"
        if dst.exists():
            continue
        faces = pd.read_csv(ROOT / "downloads/logs" / SESSION / f"{clip}.csv")
        want = faces if clip in eval_clips() else faces.loc[sorted(set(gal.row[gal["clip"] == clip]))]
        boxes = {int(f): (g.index.to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy())
                 for f, g in want.groupby("frame", sort=True)}
        rows, imgs, flags = [], [], []
        for r, im, fl in read_boxes(ROOT / videos[clip], boxes, aligner):
            rows += r.tolist()
            imgs += im
            flags += fl
        order = np.argsort(rows)
        rows = np.asarray(rows)[order]
        assert np.array_equal(rows, want.index.to_numpy()), clip
        mism = int((np.asarray(flags)[order] != faces.aligned.to_numpy()[rows]).sum())
        np.savez(dst, rows=rows, faces=np.stack(imgs)[order], mismatch=mism)
        print(clip, len(rows), "aligned-flag mismatches", mism, flush=True)


def embed_cache(model, device, cache):
    """Yields (clip, rows, L2-normalized float16 embeddings, mismatch, Embedder)."""
    from reembed import Embedder

    e = Embedder(model, device)
    for f in sorted(cache.glob("*.npz")):
        z = np.load(f)
        faces = z["faces"]
        raw = np.vstack([e.embed(list(faces[i:i + 1024])) for i in range(0, len(faces), 1024)])
        norm = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        yield f.stem, z["rows"], norm.astype(np.float16), int(z["mismatch"]), e


def gallery_from(emb, gal):
    """emb: {clip: (rows, embeddings)} -> (vectors re-normalized from float16 as load_emb does, labels)."""
    vec = []
    for clip, g in gal.groupby("clip", sort=False):
        rows, x = emb[clip]
        pos = np.searchsorted(rows, g.row.to_numpy())
        assert np.array_equal(rows[pos], g.row.to_numpy())
        v = x[pos].astype(np.float32)
        vec.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
    return np.concatenate(vec), gal.label.to_numpy().astype(str)


def stage_embed(a):
    import shutil

    import core.embedder
    import onnxruntime
    from reembed import sha256

    check_new(a.model)
    onnxruntime.set_default_logger_severity(3)
    if a.batch:
        core.embedder.EMBED_BATCH = a.batch
    tag = model_tag(a.model)
    out = ROOT / "downloads/logs_emb" / tag / SESSION
    gal = gallery_rows(pd.read_csv(OLD_CAL / "crop_row_map.csv", dtype={"label": str}))
    emb = {}
    for clip, rows, x, mism, e in embed_cache(a.model, a.device, a.out / "tmp_crops"):
        emb[clip] = (rows, x)
        if clip not in eval_clips():
            continue
        out.mkdir(parents=True, exist_ok=True)
        src = ROOT / "downloads/logs" / SESSION / clip
        assert len(x) == len(pd.read_csv(f"{src}.csv"))
        np.save(out / f"{clip}.npy", x)
        shutil.copyfile(f"{src}.csv", out / f"{clip}.csv")
        meta = json.loads(Path(f"{src}.json").read_text())
        meta.update(embedder=tag, embedder_file=e.file, embedder_sha256=sha256(e.file), dims=int(x.shape[1]),
                    faces=len(x), source_log=str(src), reembed_device=a.device, aligned_flag_mismatch=mism,
                    made_by="analysis/pilot_more_embedders.py")
        (out / f"{clip}.json").write_text(json.dumps(meta, indent=2))
    vec, lab = gallery_from(emb, gal)
    (a.out / "calib").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "calib" / f"gallery_{a.model}.npz", emb=vec, labels=lab)
    print(a.model, tag, "gallery", vec.shape, "faces", sum(len(r) for r, _ in emb.values()), flush=True)


def stage_verify(a):
    gal = gallery_rows(pd.read_csv(OLD_CAL / "crop_row_map.csv", dtype={"label": str}))
    emb = {}
    for clip, rows, x, _, _ in embed_cache("D", a.device, a.out / "tmp_crops"):
        emb[clip] = (rows, x)
        old = np.load(ROOT / "downloads/logs_emb/D_arcface_r100_ms1mv3" / SESSION / f"{clip}.npy")[rows]
        cos = (old.astype(np.float32) * x.astype(np.float32)).sum(1)
        print(clip, "n", len(cos), "cos min %.4f p0.1 %.4f mean %.5f" % (cos.min(), np.percentile(cos, 0.1), cos.mean()))
    vec, lab = gallery_from(emb, gal)
    z = np.load(OLD_CAL / "gallery_D.npz", allow_pickle=True)
    print("gallery labels equal", np.array_equal(lab, z["labels"].astype(str)), "min cos", float((vec * z["emb"]).sum(1).min()))


# ------------------------------------------------------------------ calibrate
def stage_calibrate(a):
    import calibrate_baselines as cb  # CPU only, 2 threads

    tracks = cb.read_tracks()
    cal = a.out / "calib"
    for vote, out in (("candidate", cal), ("k", a.out / "calib_k")):
        out.mkdir(parents=True, exist_ok=True)
        cb.OUT, cb.VOTE = out, vote
        for m in a.models:
            cb.MODEL_ROOTS[m] = f"downloads/logs_emb/{model_tag(m)}"
            z = np.load(cal / f"gallery_{m}.npz")
            from analysis.replay import Gallery

            res = cb.calibrate_model(m, tracks, "pilot", gal=Gallery.from_arrays(z["emb"], z["labels"].tolist()))
            (out / f"selected_{m}.json").write_text(json.dumps(res, indent=1, default=float))
            chosen = {r: res[r]["chosen"] for r in ("B0", "B2")}
            if all(chosen.values()):
                (out / f"thresholds_{m}.txt").write_text(thresholds_text(chosen))
            print(vote, m, {r: c and (c["tau"], c["delta"], c["rho"], c["recall"], res[r]["used"],
                                      res[r][res[r]["used"] + "_ties"]) for r, c in chosen.items()}, flush=True)


# ------------------------------------------------------------------ replay (two outcomes)
def stage_replay(a):
    import faiss

    from analysis import pilot_funnel as pf
    from analysis import replay as rp
    from analysis import stats as st

    faiss.omp_set_num_threads(2)
    out = a.out / "tables"
    out.mkdir(parents=True, exist_ok=True)
    entries = rp.read_entries(mapping=GS / "mapping_split.csv")
    tracks = pd.read_csv(GS / "track_labels_m.csv", dtype={"identity": str, "top_label": str},
                         keep_default_na=False)
    tracks["identity"] = [pf.PREFIX + i.removesuffix(".0") if i else "" for i in tracks.identity]
    ident = {(r.camera, int(r.track_id)): r.identity for r in tracks.itertuples()}
    for m in a.models:
        cal = a.out / "calib" if m in NEW else OLD_CAL
        if m == "A":  # paper gallery and frozen presets, as pilot_funnel
            g = rp.Gallery.from_files(GS / "gallery_src07m.faiss", GS / "gallery_src07m_labels.pkl")
            gal = rp.Gallery(g.index, [pf.PREFIX + x for x in g.labels])
            pts = pf.points_for("A")
        else:
            z = np.load(cal / f"gallery_{m}.npz", allow_pickle=True)
            gal = rp.Gallery.from_arrays(z["emb"], [pf.PREFIX + str(x) for x in z["labels"]])
            pts = pf.points_for(m, pf.read_thresholds(cal / f"thresholds_{m}.txt"))
            # as pilot_funnel: the same B2 point with the plain vote, the vote of A's rows
            pts.append(("B2_k", "B2", {k: v for k, v in pts[1][2].items() if k != "vote_norm"}))
        ent = [{**e, "log_dir": log_dir(m)} for e in entries]
        res, det, stress, _ = pf.run_model(gal, ent, ident, tracks, pts)
        truth = pf.truth_table(tracks, set(gal.labels), SESS)
        rules = [n for n, _, _ in pts]
        res.to_csv(out / f"replay_{m}.csv", index=False)
        det.to_csv(out / f"confirmations_{m}.csv", index=False)
        tab = pf.outcome_table(det, truth, rules)
        vote = {n: rp.vote_norm_of(r, p) if r in rp.VOTE_RULES else "none" for n, r, p in pts}
        tab.insert(2, "vote_norm", tab.rule.map(vote))
        tab.to_csv(out / f"outcomes_{m}.csv", index=False)
        stress.to_csv(out / f"stress_runs_{m}.csv", index=False)
        pf.stress_summary(stress).to_csv(out / f"stress_summary_{m}.csv", index=False)
        test = res[res.session.isin(TEST)]
        norm = dict(zip(test.rule, test.vote_norm))
        specs = [(n, dict(rule=n, vote_norm=norm[n])) for n in ["B2"] + [r for r in rules if r != "B2"]]
        for variant in ("strict", "best"):
            bad = det.first_track_identity != det.label
            if variant == "best":
                bad &= det.first_track_identity != ""
            audit = det[bad & det.session.isin(TEST)][["session", "label", "rule"]].rename(columns={"label": "identity"})
            r = st.analyze(test, truth[truth.session.isin(TEST)], specs, audit=audit, n_boot=10000,
                           seed=20260101, cluster_by="identity")
            for k in ("metrics", "diffs"):
                r[k].to_csv(out / f"stats_{m}_{variant}_{k}.csv", index=False)
        print(m, "done", flush=True)
    cross_models(a.out, a.models)


def cross_models(out, models):
    """B2 of each new model minus B2 of A (paired student bootstrap), A/D/E/Q read from the pilot_funnel lane."""
    from analysis import pilot_funnel as pf
    from analysis import stats as st

    names = ["A", "D", "E", "Q"] + [m for m in models if m in NEW]
    res, dets = [], []
    for m in names:
        folder = out / "tables" if m in NEW else RES / "pilot_funnel"
        d = pd.read_csv(folder / f"replay_{m}.csv")
        det = pd.read_csv(folder / f"confirmations_{m}.csv", keep_default_na=False)
        for rule, name in (("B2", f"B2_{m}"), ("B2_k", f"B2k_{m}")):  # A has no B2_k (its B2 is plain)
            if (d.rule == rule).any():
                res.append(d[(d.rule == rule) & d.session.isin(TEST)].assign(rule=name))
                dets.append(det[(det.rule == rule) & det.session.isin(TEST)].assign(rule=name))
    res, det = pd.concat(res, ignore_index=True), pd.concat(dets, ignore_index=True)
    tracks = pd.read_csv(GS / "track_labels_m.csv", dtype={"identity": str}, keep_default_na=False)
    tracks["identity"] = [pf.PREFIX + i.removesuffix(".0") if i else "" for i in tracks.identity]
    truth = pf.truth_table(tracks, {i for i in tracks.identity if i})
    norm = dict(zip(res.rule, res.vote_norm))  # stats defaults to the plain vote, so name it
    specs = [(n, dict(rule=n, vote_norm=norm[n])) for n in res.rule.unique()]  # B2_A first: the reference
    for variant in ("strict", "best"):
        bad = det.first_track_identity != det.label
        if variant == "best":
            bad &= det.first_track_identity != ""
        audit = det[bad][["session", "label", "rule"]].rename(columns={"label": "identity"})
        r = st.analyze(res, truth, specs, audit=audit, n_boot=10000, seed=20260101, cluster_by="identity")
        for k in ("metrics", "diffs"):
            r[k].to_csv(out / "tables" / f"stats_models_{variant}_{k}.csv", index=False)


# ------------------------------------------------------------------ threshold sweep
def stage_roc(a):
    import calibrate_baselines as cb

    from analysis import replay as rp
    from analysis import stats as st

    out = a.out / "roc"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(GS / "track_labels_m.csv", dtype={"identity": str}, keep_default_na=False)
    ident = {(r.camera, int(r.track_id)): ("C1|" + r.identity if r.identity else "") for r in t.itertuples()}
    old_sel = json.loads((OLD_CAL / "selected_pilot_k.json").read_text())
    mp = pd.read_csv(GS / "mapping_split.csv")
    rows, curve = [], []
    for m in a.models:
        cal = a.out / "calib" if m in NEW else OLD_CAL
        sel = json.loads((a.out / "calib_k" / f"selected_{m}.json").read_text()) if m in NEW else old_sel[m]
        z = np.load(cal / f"gallery_{m}.npz", allow_pickle=True)
        lab = np.array(["C1|" + str(x) for x in z["labels"]])
        gal = rp.Gallery.from_arrays(z["emb"], list(lab))
        vec = gal.index.reconstruct_n(0, gal.index.ntotal)
        loo_g = {s: rp.Gallery.from_arrays(vec[lab != s], list(lab[lab != s])) for s in sorted(set(lab))}
        data = {}
        for s in SESS:
            X, who = [], []
            for clip in mp[mp.session == s].camera:
                d = log_dir(m)
                f = pd.read_csv(d / f"{clip}.csv")
                idt = np.array([ident.get((clip, int(k)), "") for k in f.track_id], object)
                keep = (f.aligned.to_numpy() == 1) & np.isin(idt.astype(str), lab)
                X.append(cb.load_emb(d / f"{clip}.npy")[keep])
                who.append(idt[keep])
            X, who = np.concatenate(X), np.concatenate(who).astype(str)
            full = cb.face_stats(gal, X)
            non = {k: np.empty(len(who), object if k == "cand" else float) for k in full}
            for i in np.unique(who):
                q = cb.face_stats(loo_g[i], X[who == i])
                for k in non:
                    non[k][who == i] = q[k]
            data[s] = (who, full, non)
            print(m, s, len(who), flush=True)
        data["test"] = tuple([np.concatenate([data[s][0] for s in TEST])] +
                             [{k: np.concatenate([data[s][j][k] for s in TEST]) for k in data["T07"][j]}
                              for j in (1, 2)])
        p = sel["B2"]["chosen"]
        if not p:
            print(m, "no safe B2 point: skipped")
            continue
        tau0, dl, rh = p["tau"], p["delta"], p["rho"]
        for s, (who, full, non) in data.items():
            pf_, pn = [(q["score"] - q["second"] >= dl) & (q["vote"].astype(float) >= rh) for q in (full, non)]
            cand = full["cand"].astype(str)
            sc, sn = full["score"].astype(float), non["score"].astype(float)
            ids = np.unique(who)
            W = st.boot_weights(len(ids), 2000, 0)
            den = np.array([(who == i).sum() for i in ids], float)

            def at(tau, kind):
                tp = pf_ & (cand == who) & (sc >= tau)
                wr = pf_ & (cand != who) & (sc >= tau)
                fa = pn & (sn >= tau)
                r = dict(model=m, kind=kind, session=s, tau=round(float(tau), 4), delta=dl, rho=rh, faces=len(who),
                         students=len(ids), tp=int(tp.sum()), wrong=int(wr.sum()), false_accepts=int(fa.sum()),
                         tpir=tp.mean(), wrong_rate=wr.mean(), fpir=fa.mean())
                for key, x in (("tpir", tp), ("fpir", fa)):
                    num = np.array([x[who == i].sum() for i in ids], float)
                    r[key + "_lo"], r[key + "_hi"] = st.percentile_ci((W @ num) / np.where(W @ den > 0, W @ den, np.nan))
                return r

            rows.append(at(tau0, "operating"))
            for target in (0.01, 0.001):
                rows.append(at(oracle_tau(sn[pn], len(who), target), f"oracle_fpir_{target}"))
            for tau in cb.grid(0.0, 0.96, 0.02):
                curve.append(dict(model=m, session=s, tau=tau, tpir=(pf_ & (cand == who) & (sc >= tau)).mean(),
                                  fpir=(pn & (sn >= tau)).mean()))
    pd.DataFrame(rows).to_csv(out / "roc_points.csv", index=False)
    c = pd.DataFrame(curve)
    c.to_csv(out / "roc_curve.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for x, s in zip(ax, TEST):
        for m, g in c[c.session == s].groupby("model"):
            x.plot(g.fpir.clip(lower=1e-5), g.tpir, label=m, ls="-" if m in NEW else "--")
        x.set_xscale("log")
        x.set_title(s)
        x.set_xlabel("FPIR (leave-one-identity-out)")
    ax[0].set_ylabel("TPIR")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "roc_test.png", dpi=130)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["crops", "embed", "verify", "calibrate", "replay", "roc"])
    ap.add_argument("--model")
    ap.add_argument("--models", nargs="+", default=list(NEW))
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--batch", type=int)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    {"crops": stage_crops, "embed": stage_embed, "verify": stage_verify, "calibrate": stage_calibrate,
     "replay": stage_replay, "roc": stage_roc}[a.stage](a)


if __name__ == "__main__":
    main()
