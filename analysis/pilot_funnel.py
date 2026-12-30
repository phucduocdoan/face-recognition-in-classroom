"""Exploratory pilot tables for class_1, 15/07 evening: funnel, two-outcome tables, absent / LOO runs,
student-cluster bootstrap (response letter R1.4, R1.5, R1.7, R2.2).

Reuses analysis.replay (decisions), analysis.stats (bootstrap) and the confirming-face trace of
scripts/reconstruct_gallery.py. CPU only. Writes under --out (keep it below downloads/).

  .venv/bin/python -m analysis.pilot_funnel

Identity of a confirmation = identity of the track of the face that caused it:
  correct     that track is labelled with the confirmed student
  wrong       it is labelled with another student
  unresolved  it has no identity label
Roster completion counts a present student as soon as they are confirmed. Identity-correct "strict"
counts only correct ones (unresolved = wrong); "best" counts unresolved ones as correct, and a
student who is not present in the clip and has an unresolved confirmation is then added to the
present students. "Present" = the student has at least one aligned face on a labelled track in the
clip (the same definition in analysis/pilot_rules.py and scripts/pilot_gallery.py).

Times are seconds from the first offset of each split (its first clip). The D, E, Q galleries are log
embeddings (baseline_calib_ungated); their B2 row uses the normalised vote, "B2_k" the plain vote.
A uses the crop-embedding gallery_src07m and the plain vote.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import replay as rp
from analysis import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from reconstruct_gallery import SPLIT_OF, trace_confirmations  # noqa: E402

TEST = ("T07", "T06", "T02")
LOG_DIR = ROOT / "downloads/logs/2025-07-15_evening"  # aligned flags are the same for every embedder
PREFIX = "class_1|"  # stats --cluster_by identity needs class-prefixed IDs


def ratio(a, b):
    return a / b if b else np.nan


def present_pairs(tracks, log_dir=LOG_DIR):
    """{(split, identity)} of the identities with an aligned face on a labelled track."""
    aligned = {}
    for cam in tracks.camera.unique():
        f = pd.read_csv(Path(log_dir) / f"{cam}.csv", usecols=["track_id", "aligned"])
        aligned[cam] = set(f.track_id[f.aligned == 1])
    return {(SPLIT_OF[r.camera], r.identity) for r in tracks.itertuples()
            if r.identity and r.track_id in aligned[r.camera]}


def log_present(splits, ident):
    """present_pairs from loaded logs, which hold the aligned faces only."""
    return {(s, i) for s, logs in splits.items() for lg in logs for i in face_identity(lg, ident) if i}


def outcome_row(det, present):
    """Counts and roster / strict / best precision, recall, F1 for one set of confirmations.

    det: DataFrame (label, present, first_track_identity) of the confirmations; present: number of
    present (session, student) pairs."""
    n = len(det)
    pres = det.present.astype(bool) if n else pd.Series([], dtype=bool)
    ident = det.first_track_identity.fillna("") if n else pd.Series([], dtype=str)
    correct = (ident == det.label) if n else pres
    unres = (ident == "") if n else pres
    c = dict(present=int(present), confirmed=n, correct=int(correct.sum()),
             wrong_id=int((~correct & ~unres).sum()), unresolved=int(unres.sum()),
             not_present=int((~pres).sum()), unresolved_not_present=int((unres & ~pres).sum()))
    for name, tp, npres in (("roster", int(pres.sum()), present),
                            ("strict", int((correct & pres).sum()), present),
                            ("best", int(((correct & pres) | unres).sum()), present + c["unresolved_not_present"])):
        c[f"{name}_tp"], c[f"{name}_present"] = tp, int(npres)
        c[f"{name}_P"], c[f"{name}_R"] = ratio(tp, n), ratio(tp, npres)
        c[f"{name}_F1"] = ratio(2 * tp, n + npres)
    return c


def subset(lg, mask):
    """A copy of a LogData restricted to the faces in mask (cached neighbor stats are sliced)."""
    out = copy.copy(lg)
    out.faces = lg.faces[mask].reset_index(drop=True)
    for a in ("rows", "emb", "clip_time", "time", "track"):
        setattr(out, a, getattr(lg, a)[mask])
    out._stats = {k: {n: v[mask] for n, v in s.items()} for k, s in lg._stats.items()}
    return out


def face_identity(lg, ident):
    """Track identity ('' = unlabelled) of every face of a log."""
    return np.asarray([ident.get((lg.camera, int(t)), "") for t in lg.track], dtype=object)


def stress_runs(gallery, logs, rule, p, ident, students):
    """Absent and leave-one-out runs for every present student of one split.

    absent(s): s stays in the gallery, faces of tracks labelled s are not queried; fail = s is
    confirmed from other students' labelled tracks ("any": also from unlabelled tracks).
    loo(s): s leaves the gallery, only faces of tracks labelled s are queried; fail = anyone is
    confirmed. Returns one dict per student."""
    def confirmed(ls):
        obs = rp.observations(ls, rule, p)[0]
        return set(rp.confirm(rule, obs, p, max(lg.interval for lg in logs)))

    for lg in logs:
        rp.point_stats(lg, rule, p)  # fill the cache so that subsets slice it
    vecs = gallery.index.reconstruct_n(0, gallery.index.ntotal)
    who = [face_identity(lg, ident) for lg in logs]
    out = []
    for s in sorted(students):
        other = [subset(lg, (w != s) & (w != "")) for lg, w in zip(logs, who)]
        anyt = [subset(lg, w != s) for lg, w in zip(logs, who)]
        keep = gallery.labels != s
        g2 = rp.Gallery.from_arrays(vecs[keep], gallery.labels[keep].tolist())
        mine = []
        for lg, w in zip(logs, who):
            sub = subset(lg, w == s)
            sub.gallery, sub._stats = g2, {}
            mine.append(sub)
        loo = confirmed(mine)
        out.append(dict(student=s, absent_fail=s in confirmed(other), absent_fail_any=s in confirmed(anyt),
                        loo_fail=bool(loo), loo_confirmed=";".join(sorted(loo))))
    return out


def funnel(logs, split, stats_b2, ident, det, tau):
    """Stage counts of one split for all / labelled / unlabelled tracks. logs are LogData built
    with keep_unaligned=True, stats_b2 their neighbor stats, det the B2 confirmations."""
    rows = []
    for pop in ("all", "labelled", "unlabelled"):
        c = dict(split=split, cameras=";".join(sorted({lg.camera.split("__")[0] for lg in logs})), population=pop)
        k = dict.fromkeys(("faces", "tracks", "aligned_faces", "tracks_aligned", "faces_tau",
                           "faces_accepted", "tracks_accepted"), 0)
        students = set()
        for lg, s in zip(logs, stats_b2):
            w = face_identity(lg, ident)
            m = np.ones(len(w), bool) if pop == "all" else (w != "") == (pop == "labelled")
            al = m & (lg.faces.aligned.to_numpy() == 1)
            tau_ok = al & (s["score"] >= tau) & (s["cand"] != rp.UNKNOWN)
            acc = al & rp.accepted_mask(s, *rp.norm_params("B2", PAPER_B2))
            k["faces"] += int(m.sum())
            k["aligned_faces"] += int(al.sum())
            k["faces_tau"] += int(tau_ok.sum())
            k["faces_accepted"] += int(acc.sum())
            for name, mm in (("tracks", m), ("tracks_aligned", al), ("tracks_accepted", acc)):
                k[name] += len(np.unique(lg.track[mm & (lg.track >= 0)]))
            students.update(w[m & (w != "")])
        c.update(k)
        c["students_labelled"] = len(students)
        d = det[det.session == split]
        if pop != "all":
            d = d[(d.first_track_identity != "") == (pop == "labelled")]
        c["confirmations"] = len(d)
        rows.append(c)
    return rows


PAPER_B2 = dict(tau=0.62, delta=0.20, rho=0.8, top_k=200)


def points_for(model, thresholds=None):
    """[(name, rule, params)]: frozen paper presets for A, the recalibrated points for Q, E, D."""
    from config.settings import PRESETS
    base = dict(d_min=1.0, n_min=1, min_gap=0.0, hits=3, sample_interval=5.0)
    if model == "A":
        pts = [(PRESETS[f"paper_b{i}"]["rule"], {**base, **PRESETS[f"paper_b{i}"]}) for i in range(5)]
        pts.append(("FAD", {**base, **PAPER_B2, "rule": "FAD"}))
    else:
        t = thresholds
        b2 = dict(tau=t["tau"], delta=t["delta"], rho=t["rho"], top_k=int(t["top_k"]), vote_norm="candidate")
        pts = [("B0", {**base, **b2, "tau": t["tau_b0"], "rule": "B0"}), ("B2", {**base, **b2, "rule": "B2"})]
    return [(r, r, {k: v for k, v in p.items() if k != "rule"}) for r, p in pts]


def read_thresholds(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        k, sep, v = line.partition(":")
        if sep and k in ("tau", "delta", "rho", "top_k", "tau_b0"):
            out[k] = float(v)
    return out


def run_model(gallery, entries, ident, tracks, points, stress=True):
    """Replay, trace and stress runs of one embedder. Returns (replay, det, stress, logs by split)."""
    t0 = {}
    for e in entries:
        t0[e["session"]] = min(e["offset_sec"], t0.get(e["session"], np.inf))
    splits = {}
    for e in entries:
        splits.setdefault(e["session"], []).append(
            rp.LogData(gallery, e["log_dir"], e["camera"], e["offset_sec"] - t0[e["session"]]))
    present = log_present(splits, ident)
    res_rows, dets, stress_rows = [], [], []
    enrolled = set(gallery.labels)
    for name, rule, p in points:
        acc, rows = [], []
        for split, logs in splits.items():
            interval = max(lg.interval for lg in logs)
            rows.append(rp.result_row(split, "ALL", rule, p, logs, False, interval))
            acc += [rp.accepted_faces(lg, split, rule, p) for lg in logs]
        res = pd.DataFrame(rows)
        det = trace_confirmations(res, pd.concat(acc, ignore_index=True), tracks, enrolled, rule=rule)[0]
        det["present"] = [(s, l) in present and l in enrolled for s, l in zip(det.session, det.label)]
        det.insert(0, "rule", name)
        dets.append(det)
        res_rows.append(res.assign(rule=name))  # two points may share a rule (B2, B2_k)
        if stress:
            for split, logs in splits.items():
                students = {i for s, i in present if s == split and i in enrolled}
                stress_rows += [dict(rule=name, split=split, **r)
                                for r in stress_runs(gallery, logs, rule, p, ident, students)]
    return (pd.concat(res_rows, ignore_index=True), pd.concat(dets, ignore_index=True),
            pd.DataFrame(stress_rows), splits)


def truth_table(tracks, students, splits=TEST, log_dir=LOG_DIR):
    """stats truth: one row per (test split, student), present as in present_pairs."""
    pres = present_pairs(tracks, log_dir)
    return pd.DataFrame([dict(session=s, identity=i, present=int((s, i) in pres))
                         for s in splits for i in sorted(students)])


def outcome_table(det, truth, rules):
    rows = []
    for rule in rules:
        d = det[det.rule == rule]
        for split in (*TEST, "test_pooled", "calib"):
            sel = d[d.session.isin(TEST)] if split == "test_pooled" else d[d.session == split]
            t = truth[truth.session.isin(TEST)] if split == "test_pooled" else truth[truth.session == split]
            rows.append(dict(rule=rule, split=split, **outcome_row(sel, int(t.present.sum()))))
    return pd.DataFrame(rows)


def stress_summary(stress):
    rows = []
    for (rule, kind), col in [((r, k), c) for r in stress.rule.unique()
                              for k, c in (("absent", "absent_fail"), ("absent_any_track", "absent_fail_any"),
                                           ("loo", "loo_fail"))]:
        d = stress[(stress.rule == rule) & stress.split.isin(TEST)]
        by = d.groupby("student")[col].any()
        rows.append(dict(rule=rule, run=kind, runs=len(d), failed_runs=int(d[col].sum()),
                         students=len(by), students_failed=int(by.sum()),
                         student_upper95=st.upper_bound(int(by.sum()), len(by))))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    res_dir = ROOT / "downloads/results"
    ap.add_argument("--out", default=str(res_dir / "pilot_funnel"))
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--models", default="A,D,E,Q")
    a = ap.parse_args(argv)
    import faiss
    faiss.omp_set_num_threads(3)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = res_dir / "gallery_source"
    cal = res_dir / "baseline_calib_ungated"
    entries = rp.read_entries(mapping=src / "mapping_split.csv")
    tracks = pd.read_csv(src / "track_labels_m.csv", dtype={"identity": str, "top_label": str},
                         keep_default_na=False)
    tracks["identity"] = [PREFIX + i.removesuffix(".0") if i else "" for i in tracks.identity]
    ident = {(r.camera, int(r.track_id)): r.identity for r in tracks.itertuples()}
    g = rp.Gallery.from_files(src / "gallery_src07m.faiss", src / "gallery_src07m_labels.pkl")
    galleries = {"A": (rp.Gallery(g.index, [PREFIX + x for x in g.labels]), None)}
    for m, d in (("D", "D_arcface_r100_ms1mv3"), ("E", "E_adaface_ir101_webface12m"), ("Q", "QCFace_ir100")):
        z = np.load(cal / f"gallery_{m}.npz", allow_pickle=True)
        galleries[m] = (rp.Gallery.from_arrays(z["emb"], [PREFIX + str(x) for x in z["labels"]]), d)

    for model, (gal, emb_dir) in galleries.items():
        if model not in a.models.split(","):
            continue
        ent = entries
        if emb_dir:
            ent = [{**e, "log_dir": ROOT / "downloads/logs_emb" / emb_dir / Path(e["log_dir"]).name}
                   for e in entries]
        pts = points_for(model, read_thresholds(cal / f"thresholds_{model}.txt") if emb_dir else None)
        if emb_dir:  # the same B2 point with the plain vote, the vote of A's rows
            pts.append(("B2_k", "B2", {k: v for k, v in pts[1][2].items() if k != "vote_norm"}))
        res, det, stress, splits = run_model(gal, ent, ident, tracks, pts)
        students = set(gal.labels)
        truth = truth_table(tracks, students, (*TEST, "calib"))
        rules = [n for n, _, _ in pts]
        tab = outcome_table(det, truth, rules)
        vote = {n: rp.vote_norm_of(r, p) if r in rp.VOTE_RULES else "none" for n, r, p in pts}
        tab.insert(2, "vote_norm", tab.rule.map(vote))
        tab.insert(3, "gallery", "ungated log embeddings" if emb_dir else "src07m crop embeddings")
        res.to_csv(out / f"replay_{model}.csv", index=False)
        det.to_csv(out / f"confirmations_{model}.csv", index=False)
        det[det.first_track_identity == ""].to_csv(out / f"unresolved_{model}.csv", index=False)
        tab.to_csv(out / f"outcomes_{model}.csv", index=False)
        stress.to_csv(out / f"stress_runs_{model}.csv", index=False)
        stress_summary(stress).to_csv(out / f"stress_summary_{model}.csv", index=False)

        test = res[res.session.isin(TEST)]
        ref = "B2"
        norm = dict(zip(test.rule, test.vote_norm))
        specs = [(n, dict(rule=n, vote_norm=norm[n])) for n in [ref] + [r for r in rules if r != ref]]
        for variant in ("strict", "best"):
            bad = det.first_track_identity != det.label
            if variant == "best":
                bad &= det.first_track_identity != ""
            audit = det[bad & det.session.isin(TEST)][["session", "label", "rule"]]
            audit = audit.rename(columns={"label": "identity"})
            audit.to_csv(out / f"audit_{model}_{variant}.csv", index=False)
            r = st.analyze(test, truth[truth.session.isin(TEST)], specs, audit=audit, n_boot=a.n_boot,
                           seed=a.seed, cluster_by="identity")
            for k in ("metrics", "diffs", "zero_events", "ttc"):
                r[k].to_csv(out / f"stats_{model}_{variant}_{k}.csv", index=False)

        if model == "A":
            rows = []
            for split in ("calib", *TEST):
                logs = [rp.LogData(gal, e["log_dir"], e["camera"], e["offset_sec"], keep_unaligned=True)
                        for e in ent if e["session"] == split]
                s = [lg.stats(200) for lg in logs]
                rows += funnel(logs, split, s, ident, det[det.rule == "B2"], PAPER_B2["tau"])
            pd.DataFrame(rows).to_csv(out / "funnel.csv", index=False)
        print(model, "done", flush=True)
    cross_models(out, a.n_boot, a.seed)


def cross_models(out, n_boot, seed):
    """Paired student-cluster bootstrap of each embedder's B2 row minus A's B2 row (test clips),
    from the files written by main. Skipped until all embedders have been run."""
    models = ("A", "D", "E", "Q")
    if not all((out / f"replay_{m}.csv").exists() for m in models):
        return
    res = []
    for m in models:
        d = pd.read_csv(out / f"replay_{m}.csv")
        for rule, name in (("B2", f"B2_{m}"), ("B2_k", f"B2k_{m}")):
            res.append(d[(d.rule == rule) & d.session.isin(TEST)].assign(rule=name))
    res = pd.concat([r for r in res if len(r)], ignore_index=True)  # A has no B2_k
    det = [pd.read_csv(out / f"confirmations_{m}.csv", keep_default_na=False) for m in models]
    # present / absent per (split, student) is the same for every embedder
    tracks = pd.read_csv(ROOT / "downloads/results/gallery_source/track_labels_m.csv",
                         dtype={"identity": str}, keep_default_na=False)
    tracks["identity"] = [PREFIX + i.removesuffix(".0") if i else "" for i in tracks.identity]
    students = {i for i in tracks.identity if i}
    truth = truth_table(tracks, students)
    norm = dict(zip(res.rule, res.vote_norm))  # a spec that does not name vote_norm means "k"
    specs = [(n, dict(rule=n, vote_norm=v)) for n, v in norm.items()]  # B2_A first: the reference
    for variant in ("strict", "best"):
        audit = []
        for m, d in zip(models, det):
            d = d[d.session.isin(TEST) & (d.first_track_identity != d.label)]
            if variant == "best":
                d = d[d.first_track_identity != ""]
            for rule, name in (("B2", f"B2_{m}"), ("B2_k", f"B2k_{m}")):
                a = d[d.rule == rule][["session", "label"]]
                audit.append(a.rename(columns={"label": "identity"}).assign(rule=name))
        r = st.analyze(res, truth, specs, audit=pd.concat(audit), n_boot=n_boot, seed=seed,
                       cluster_by="identity")
        for k in ("metrics", "diffs"):
            r[k].to_csv(out / f"stats_models_{variant}_{k}.csv", index=False)


if __name__ == "__main__":
    main()
