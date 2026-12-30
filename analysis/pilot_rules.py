"""EXPLORATORY rule comparison on the class_1 15/07 evening pilot (reviewer R1.8, R1.11, R1.12).
Stages: rules | calib | matched | roc | paired (after rules) | report. CPU only.

  REPLAY_STATS_CACHE=<tmp> .venv/bin/python -m analysis.pilot_rules <stage> ...

"Present" = the student has an aligned face on a labelled track of the case. Times are seconds from
the start of the first clip of the case. report fills <out>/README.template.md with the result tables.
"""
import json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import calibrate_baselines as cb          # sets CPU only, 2 threads
import numpy as np, pandas as pd
import analysis.replay as rp
import analysis.stats as st
from config.settings import PRESETS
from core.confirmation import Observation, confirm_by_recognitions, confirm_by_track_time
from core.decision import UNKNOWN

OUT = ROOT / 'downloads/results/pilot_rules'
GS = cb.GS
TEST = ('T07', 'T06', 'T02')
SESS = ('calib',) + TEST

def gallery_m():
    g = rp.Gallery.from_files(GS / 'gallery_src07m.faiss', GS / 'gallery_src07m_labels.pkl')
    return rp.Gallery(g.index, ['C1|' + x for x in g.labels])

def tracks():
    t = pd.read_csv(GS / 'track_labels_m.csv', dtype={'identity': str}, keep_default_na=False)
    return {(r.camera, int(r.track_id)): ('C1|' + r.identity if r.identity else '') for r in t.itertuples()}

def entries():
    e = rp.read_entries(mapping=GS / 'mapping_split.csv')
    t0 = {s: min(x['offset_sec'] for x in e if x['session'] == s) for s in SESS}
    for x in e:  # time counted from the start of the first clip of each case
        x['offset_sec'] -= t0[x['session']]
    return e

def load_logs(gal):
    out = {}
    for e in entries():
        out.setdefault(e['session'], []).append(rp.LogData(gal, e['log_dir'], e['camera'], e['offset_sec']))
    return out

def truth_of(logs, ident, enrolled):
    rows = []
    for s, ls in logs.items():
        here = {ident.get((l.camera, int(t)), '') for l in ls for t in np.unique(l.track)}
        rows += [dict(session=s, identity=i, present=int(i in here)) for i in sorted(enrolled)]
    return pd.DataFrame(rows)

def wrong_ids(rule, p, acc, ident, times):
    """Confirmed IDs whose counted faces are not all on tracks labelled with that ID (B3: all accepted faces
    up to the confirmation time)."""
    if rule != 'B3':
        ok = cb.trace_correct(rule, p, acc, ident)
        return {i for i in times if ok.get(i) is not True}
    bad = set()
    for i, t in times.items():
        g = acc[(acc.label == i) & (acc.time <= t + 1e-9)]
        if not len(g) or any(ident.get((c, k), '') != i for c, k in zip(g.camera, g.track_id)):
            bad.add(i)
    return bad

def run_points(logs, points, ident):
    """points = [(name, rule, params)] -> replay-like rows (one per session), audit rows, extra counts."""
    rows, audit, extra = [], [], []
    for s, ls in logs.items():
        for name, rule, p in points:
            row = rp.result_row(s, 'ALL', rule, p, ls, False, max(l.interval for l in ls))
            row['variant'] = name
            acc = pd.concat([rp.accepted_faces(l, s, rule, p) for l in ls], ignore_index=True)
            times = st.parse_ttc(row['ttc_by_id'])
            bad = wrong_ids(rule, p, acc, ident, times)
            for i in bad:  # wrong: an accepted face of i up to confirmation on a track labelled someone else
                g = acc[(acc.label == i) & (acc.time <= times[i] + 1e-9)]
                other = any(ident.get((c, k), '') not in ('', i) for c, k in zip(g.camera, g.track_id))
                audit.append(dict(session=s, identity=i, variant=name, kind='wrong' if other else 'unverified'))
            tid = [ident.get((c, k), '') for c, k in zip(acc.camera, acc.track_id)]
            extra.append(dict(session=s, variant=name, accepted_faces=len(acc),
                              wrong_faces=sum(t != '' and t != l for t, l in zip(tid, acc.label)),
                              unlabelled_faces=sum(t == '' for t in tid)))
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(audit, columns=['session', 'identity', 'variant', 'kind']), pd.DataFrame(extra)

def analyze(rep, truth, audit, names, sessions, tag, ref):
    order = [ref] + [n for n in names if n != ref]
    audit = audit.drop(columns='kind')
    res = st.analyze(rep[rep.session.isin(sessions)], truth[truth.session.isin(sessions)],
                     [(n, {'variant': n}) for n in order], audit=audit[audit.session.isin(sessions)],
                     n_boot=2000, seed=0, cluster_by='identity', n_times=1201)
    for k in ('metrics', 'diffs', 'ttc', 'coverage'):
        res[k].to_csv(OUT / f'{tag}_{k}.csv', index=False)
    st.plot_coverage(res['coverage'], OUT / f'{tag}_coverage.png')
    return res

def summary(rep, truth, audit, extra, names):
    out = []
    for n in names:
        for s in list(SESS) + ['test']:
            ss = TEST if s == 'test' else (s,)
            P = {(r.session, r.identity) for r in truth.itertuples() if r.present and r.session in ss}
            ttc = {(r.session, i): t for r in rep[(rep.variant == n) & rep.session.isin(ss)].itertuples()
                   for i, t in st.parse_ttc(r.ttc_by_id).items()}
            bad = {(r.session, r.identity) for r in audit[audit.variant == n].itertuples()}
            wrong = {(r.session, r.identity) for r in audit[(audit.variant == n) & (audit.kind == 'wrong')].itertuples()}
            good = [t for k, t in ttc.items() if k in P and k not in bad]
            x = extra[(extra.variant == n) & extra.session.isin(ss)]
            out.append(dict(variant=n, session=s, present=len(P), confirmed=len(ttc),
                            correct=len(good), confirmed_not_present=len(set(ttc) - P),
                            wrong_track=len(set(ttc) & P & wrong), unlabelled_track=len(set(ttc) & P & (bad - wrong)),
                            median_ttc_correct=round(float(np.median(good)), 2) if good else np.nan,
                            **{f'cov_{t}s': round(sum(v <= t for v in good) / len(P), 3) for t in (5, 10, 30, 60, 120)},
                            accepted_faces=int(x.accepted_faces.sum()), wrong_faces=int(x.wrong_faces.sum()),
                            unlabelled_faces=int(x.unlabelled_faces.sum())))
    return pd.DataFrame(out)

def stage_rules():
    gal, ident = gallery_m(), tracks()
    logs = load_logs(gal)
    truth = truth_of(logs, ident, set(gal.labels))
    truth.to_csv(OUT / 'truth.csv', index=False)
    pts = []
    for n in ('paper_b0', 'paper_b1', 'paper_b2', 'paper_b3', 'paper_b4', 'conf_b4_n3'):
        p = dict(PRESETS[n]); rule = p.pop('rule'); pts.append((n, rule, p))
    pts.append(('fad_hits3', 'FAD', dict(top_k=200, tau=0.62, delta=0.0, rho=0.0, hits=3, sample_interval=5.0)))
    rep, audit, extra = run_points(logs, pts, ident)
    names = [p[0] for p in pts]
    rep.to_csv(OUT / 'rules_replay.csv', index=False)
    summary(rep, truth, audit, extra, names).to_csv(OUT / 'rules_summary.csv', index=False)
    analyze(rep, truth, audit, names, TEST, 'rules_test', 'paper_b2')
    analyze(rep, truth, audit, names, ('calib',), 'rules_calib', 'paper_b2')

# ------------------------------------------------------------------ calibration at a matched target
def gap_count(t, g):
    if g <= 0 or len(t) == 0:
        return len(t), t
    kept = [0]
    while True:
        j = int(np.searchsorted(t, t[kept[-1]] + g, side='left'))
        if j >= len(t):
            return len(kept), t[kept]
        kept.append(j)

class Probe:
    """One query set sorted by (track, time) for B3 carry-over."""
    def __init__(self, stats, track, time):
        o = np.lexsort((time, track))
        self.st = {k: v[o] for k, v in stats.items()}
        self.track, self.time = track[o], time[o]
        n = len(o)
        self.start = np.maximum.accumulate(np.where(np.r_[True, self.track[1:] != self.track[:-1]], np.arange(n), 0)) if n else o

    def carried(self, acc):
        """{label: sorted times of the faces that carry it}"""
        if not acc.any():
            return {}
        last = np.maximum.accumulate(np.where(acc, np.arange(len(acc)), -1))
        ok = last >= self.start
        lab, t = self.st['cand'][last[ok]].astype(str), self.time[ok]
        return {l: np.sort(t[lab == l]) for l in np.unique(lab)}

    def accepted(self, acc):
        lab, t = self.st['cand'][acc].astype(str), self.time[acc]
        return {l: np.sort(t[lab == l]) for l in np.unique(lab)}

def union(t, w):
    return w + np.cumsum(np.r_[0.0, np.minimum(np.diff(t), w)])

TAUS = cb.grid(0.30, 0.96, 0.02); DELTAS = cb.grid(0, 0.40, 0.02); RHOS = cb.grid(0, 1.0, 0.2)
NS = range(1, 11); GAPS = (0, 1, 2, 5, 10); DS = (1, 2, 3, 5, 10, 20, 30, 60)

def stage_calib():
    gal, ident = gallery_m(), tracks()
    t = pd.read_csv(GS / 'track_labels_m.csv', dtype={'identity': str}, keep_default_na=False)
    t['identity'] = ['C1|' + x if x else '' for x in t.identity]
    cd = cb.load_calib('A', t)
    ls = load_logs(gal)['calib']
    w = ls[0].interval
    # track key unique over the two clips; untracked faces get their own key
    clip = np.concatenate([np.full(len(l.time), i) for i, l in enumerate(ls)])
    trk = np.where(cd['track'] >= 0, clip * 10**7 + cd['track'], -1 - np.arange(len(clip)))
    assert np.array_equal(np.concatenate([l.track for l in ls]), cd['track'])
    present = sorted({i for i in set(cd['ident']) if i and i in set(gal.labels)})
    chk = cb.Checks(gal, cd, present)
    main = Probe(chk.st, trk, cd['time'])
    absent, loo = {}, {}
    for s in present:
        m = (cd['ident'] != s) & (cd['ident'] != '')
        absent[s] = Probe({k: v[m] for k, v in chk.st.items()}, trk[m], cd['time'][m])
        m = cd['ident'] == s
        loo[s] = Probe(chk.loo[s], trk[m], cd['time'][m])
    P = set(present)

    def score(conf_t):
        ts = [v for k, v in conf_t.items() if k in P]
        return len(ts) / len(P), float(np.median(ts)) if ts else np.nan, len(conf_t)

    rows = []
    for tau in TAUS:
        for d in DELTAS:
            for r in RHOS:
                acc = lambda pr: rp.accepted_mask(pr.st, tau, d, r)
                a_abs = {s: (absent[s], acc(absent[s])) for s in present}
                a_loo = {s: (loo[s], acc(loo[s])) for s in present}
                am = acc(main)
                base = dict(tau=tau, delta=d, rho=r)
                # B4 (B2 = n 1, gap 0)
                accd_abs = {s: pr.accepted(a).get(s, np.empty(0)) for s, (pr, a) in a_abs.items()}
                accd_loo = [v for pr, a in a_loo.values() for v in pr.accepted(a).values()]
                accd_main = main.accepted(am)
                for g in GAPS:
                    worst = max([gap_count(v, g)[0] for v in list(accd_abs.values()) + accd_loo] or [0])
                    if worst >= NS[-1]:
                        continue
                    counted = {l: gap_count(v, g)[1] for l, v in accd_main.items()}
                    for n in NS:
                        if n <= worst:
                            continue
                        rec, med, nc = score({l: v[n - 1] for l, v in counted.items() if len(v) >= n})
                        rows.append(dict(rule='B4', n_min=n, min_gap=g, d_min=np.nan, **base,
                                         recall=rec, median_ttc=med, confirmed=nc, safe_min=worst + 1))
                # B3
                worst = 0.0
                for s, (pr, a) in a_abs.items():
                    c = pr.carried(a)
                    if s in c:
                        worst = max(worst, union(c[s], w)[-1])
                for pr, a in a_loo.values():
                    worst = max([worst] + [union(v, w)[-1] for v in pr.carried(a).values()])
                if worst < DS[-1] - 1e-9:
                    cum = {l: (v, union(v, w)) for l, v in main.carried(am).items()}
                    for dm in DS:
                        if worst >= dm - 1e-9:
                            continue
                        conf = {l: v[int(np.argmax(u >= dm - 1e-9))] + min(w, dm) for l, (v, u) in cum.items() if u[-1] >= dm - 1e-9}
                        rec, med, nc = score(conf)
                        rows.append(dict(rule='B3', n_min=np.nan, min_gap=np.nan, d_min=dm, **base,
                                         recall=rec, median_ttc=med, confirmed=nc, safe_min=worst))
        print('tau', tau, len(rows), flush=True)
    df = pd.DataFrame(rows)

    fam = {'B2': df[(df.rule == 'B4') & (df.n_min == 1) & (df.min_gap == 0)],
           'B3_dmin_gt1': df[(df.rule == 'B3') & (df.d_min > 1)],
           'B4_nmin_ge2': df[(df.rule == 'B4') & (df.n_min >= 2)]}
    chosen = {}
    for name, f in fam.items():
        if not len(f):
            chosen[name] = None; continue
        best = f[f.recall >= f.recall.max() - 1e-9]
        best = best[best.median_ttc <= best.median_ttc.min() + 1e-9]
        keys = ['tau', 'delta', 'rho'] + (['n_min', 'min_gap'] if name != 'B3_dmin_gt1' else ['d_min'])
        top = best.sort_values(keys, ascending=False).iloc[0]
        chosen[name] = dict({k: (None if pd.isna(v) else v) for k, v in top.items()}, tied=len(best),
                            tied_range={k: [float(best[k].min()), float(best[k].max())] for k in keys})
    # best point per n_min / d_min value
    per = df[df.min_gap.fillna(0) == 0].sort_values(['recall', 'median_ttc', 'tau'], ascending=[False, True, False])
    per = per.groupby(['rule', per.n_min.fillna(per.d_min)], sort=True).head(1).sort_values(['rule', 'n_min', 'd_min'])
    per.to_csv(OUT / 'calib_best_per_evidence.csv', index=False)
    frozen = df[np.isclose(df.tau, 0.62) & np.isclose(df.delta, 0.2) & np.isclose(df.rho, 0.8)]
    frozen.to_csv(OUT / 'calib_frozen_point_safe.csv', index=False)
    (OUT / 'calib_selected.json').write_text(json.dumps(chosen, indent=1, default=float))
    print(json.dumps(chosen, default=float))

def params_of(c):
    p = dict(top_k=200, tau=c['tau'], delta=c['delta'], rho=c['rho'])
    if c['rule'] == 'B3':
        return 'B3', dict(p, d_min=float(c['d_min']))
    return 'B4', dict(p, n_min=int(c['n_min']), min_gap=float(c['min_gap']))

def neg_eval(gal, points):
    """12 clean other-class sessions (no gallery student): every confirmed identity is false."""
    e = [x for x in rp.read_entries(mapping=ROOT / 'downloads/results/negative/mapping_base.csv')
         if x['session'] != '2025-07-17 evening']
    by = {}
    for x in e:
        by.setdefault(x['session'], []).append(x)
    res = {n: [0, 0, 0] for n, _, _ in points}  # accepted faces, false identities, sessions with any
    faces = 0
    floor = min(p['tau'] for _, _, p in points)  # faces with top-1 < floor are rejected by every point
    for s, items in by.items():
        ls = []
        for x in items:
            lg = rp.LogData(gal, x['log_dir'], x['camera'], x['offset_sec'])
            n = len(lg.emb)
            d = dict(cand=np.full(n, UNKNOWN, object), score=np.full(n, -1.0), second=np.full(n, -1.0), vote=np.zeros(n))
            top1 = np.concatenate([gal.index.search(np.ascontiguousarray(lg.emb[i:i + 8192]), 1)[0][:, 0]
                                   for i in range(0, n, 8192)]) if n else np.empty(0)
            sv = np.flatnonzero(top1 >= floor - 1e-6)
            if len(sv):
                q = rp.face_stats(gal, lg.emb[sv], 200)
                for k in d:
                    d[k][sv] = q[k]
            lg._stats[200] = d
            faces += n
            ls.append(lg)
        print('neg', s, faces, flush=True)
        for n, rule, prm in points:
            r = rp.result_row(s, 'ALL', rule, prm, ls, True, max(l.interval for l in ls))
            res[n][0] += r['accepted_faces']; res[n][1] += r['confirmed']; res[n][2] += r['confirmed'] > 0
    return pd.DataFrame([dict(variant=n, sessions=len(by), faces=faces, accepted_faces=a, false_identities=f,
                              sessions_with_false=k) for n, (a, f, k) in res.items()])

def stage_matched():
    gal, ident = gallery_m(), tracks()
    logs = load_logs(gal)
    truth = truth_of(logs, ident, set(gal.labels))
    chosen = json.loads((OUT / 'calib_selected.json').read_text())
    frozen = dict(top_k=200, tau=0.62, delta=0.2, rho=0.8)
    pts = [('cal_' + n, *params_of(c)) for n, c in chosen.items() if c]
    pts += [(f'fix_b4_n{n}', 'B4', dict(frozen, n_min=n, min_gap=0.0)) for n in (1, 2, 3, 5)]
    pts += [(f'fix_b3_d{d}', 'B3', dict(frozen, d_min=float(d))) for d in (1, 2, 3, 5)]
    rep, audit, extra = run_points(logs, pts, ident)
    names = [p[0] for p in pts]
    s = summary(rep, truth, audit, extra, names)
    s.to_csv(OUT / 'matched_summary.csv', index=False)
    # cross-check of the fast calibration code against the replay code
    for n, c in chosen.items():
        if c:
            row = s[(s.variant == 'cal_' + n) & (s.session == 'calib')].iloc[0]
            got = (row.confirmed - row.confirmed_not_present) / row.present
            assert abs(got - c['recall']) < 1e-9, (n, got, c['recall'])
    analyze(rep, truth, audit, names, TEST, 'matched_test', 'cal_B2' if chosen.get('B2') else names[0])
    rep.to_csv(OUT / 'matched_replay.csv', index=False)
    if os.environ.get('SKIP_NEG'):
        return
    neg_eval(gal, pts).to_csv(OUT / 'matched_negatives.csv', index=False)

# ------------------------------------------------------------------ ROC-style sweep (R1.11)
def roc_runs():
    """(model, point) pairs of the sweep."""
    return [('A', 'frozen_B2'), ('A', 'calibrated_B2')] + [(m, 'calibrated_B2') for m in 'DEQ']

def roc_gallery(model, pname):
    """The frozen B2 point belongs to the crop-embedding gallery_src07m; the calibrated points to the
    log-embedding galleries of baseline_calib_ungated they were calibrated on."""
    if pname == 'frozen_B2':
        return gallery_m()
    z = np.load(ROOT / f'downloads/results/baseline_calib_ungated/gallery_{model}.npz', allow_pickle=True)
    return rp.Gallery.from_arrays(z['emb'], ['C1|' + str(x) for x in z['labels']])

def stage_roc():
    ident = tracks()
    sel = json.loads((ROOT / 'downloads/results/baseline_calib_ungated/selected_pilot_k.json').read_text())
    mp = pd.read_csv(GS / 'mapping_split.csv')
    rows, curve = [], []
    for m, pname in roc_runs():
        gal = roc_gallery(m, pname)
        lab = gal.labels.astype(str)
        vec = gal.index.reconstruct_n(0, gal.index.ntotal)
        loo_g = {s: rp.Gallery.from_arrays(vec[lab != s], list(lab[lab != s])) for s in sorted(set(lab))}
        data = {}
        for s in SESS:
            X, who = [], []
            for clip in mp[mp.session == s].camera:
                d = ROOT / cb.MODEL_ROOTS[m] / cb.SESSION
                f = pd.read_csv(d / f'{clip}.csv')
                idt = np.array([ident.get((clip, int(t)), '') for t in f.track_id], object)
                keep = (f.aligned.to_numpy() == 1) & np.isin(idt.astype(str), lab)
                X.append(cb.load_emb(d / f'{clip}.npy')[keep]); who.append(idt[keep])
            X, who = np.concatenate(X), np.concatenate(who).astype(str)
            full = cb.face_stats(gal, X)
            non = {k: np.empty(len(who), object if k == 'cand' else float) for k in full}
            for i in np.unique(who):
                q = cb.face_stats(loo_g[i], X[who == i])
                for k in non:
                    non[k][who == i] = q[k]
            data[s] = (who, full, non)
            print(m, s, len(who), flush=True)
        data['test'] = tuple([np.concatenate([data[s][0] for s in TEST])] +
                             [{k: np.concatenate([data[s][j][k] for s in TEST]) for k in data['T07'][j]} for j in (1, 2)])
        p = dict(tau=0.62, delta=0.2, rho=0.8) if pname == 'frozen_B2' else sel[m]['B2']['chosen']
        tau0, dl, rh = p['tau'], p['delta'], p['rho']
        for s, (who, full, non) in data.items():
            def passed(q):
                return (q['score'] - q['second'] >= dl) & (q['vote'].astype(float) >= rh)
            pf, pn = passed(full), passed(non)
            cand = full['cand'].astype(str)
            sc, sn = full['score'].astype(float), non['score'].astype(float)
            ids = np.unique(who)
            W = st.boot_weights(len(ids), 2000, 0)
            den = np.array([(who == i).sum() for i in ids], float)

            def at(tau, kind):
                tp, wr, fa = pf & (cand == who) & (sc >= tau), pf & (cand != who) & (sc >= tau), pn & (sn >= tau)
                out = dict(model=m, point=pname, kind=kind, session=s, tau=round(float(tau), 4), delta=dl, rho=rh,
                           faces=len(who), students=len(ids), tp=int(tp.sum()), wrong=int(wr.sum()),
                           false_accepts=int(fa.sum()), tpir=tp.mean(), wrong_rate=wr.mean(), fpir=fa.mean())
                for key, a in (('tpir', tp), ('fpir', fa)):
                    num = np.array([a[who == i].sum() for i in ids], float)
                    out[key + '_lo'], out[key + '_hi'] = st.percentile_ci((W @ num) / np.where(W @ den > 0, W @ den, np.nan))
                return out
            rows.append(at(tau0, 'operating'))
            for target in (0.01, 0.001):
                v = np.sort(sn[pn])[::-1]
                k = int(np.floor(target * len(who)))
                tau = np.nextafter(v[k], np.inf) if len(v) > k else -1.0  # -1: below target at any tau
                rows.append(at(tau, f'oracle_fpir_{target}'))
            for tau in cb.grid(0.0, 0.96, 0.02):
                curve.append(dict(model=m, point=pname, session=s, tau=tau,
                                  tpir=(pf & (cand == who) & (sc >= tau)).mean(), fpir=(pn & (sn >= tau)).mean()))
    pd.DataFrame(rows).to_csv(OUT / 'roc_points.csv', index=False)
    c = pd.DataFrame(curve); c.to_csv(OUT / 'roc_curve.csv', index=False)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for a, s in zip(ax, TEST):
        for (m, pn), g in c[(c.session == s)].groupby(['model', 'point']):
            if pn == 'calibrated_B2':
                a.plot(g.fpir.clip(lower=1e-5), g.tpir, label=m)
        a.set_xscale('log'); a.set_title(s); a.set_xlabel('FPIR (leave-one-identity-out)')
    ax[0].set_ylabel('TPIR'); ax[0].legend(); fig.tight_layout(); fig.savefig(OUT / 'roc_test.png', dpi=130)

# ------------------------------------------------------------------ per case paired time, report
def stage_paired():
    """Per case: paired time to confirm vs B2 on students correct under both rules (needs stage rules)."""
    gal, ident = gallery_m(), tracks()
    logs = load_logs(gal)
    truth = truth_of(logs, ident, set(gal.labels))
    present = {(r.session, r.identity) for r in truth.itertuples() if r.present}
    pts = []
    for n in ('paper_b2', 'paper_b0', 'paper_b1', 'paper_b3', 'paper_b4', 'conf_b4_n3'):
        p = dict(PRESETS[n]); rule = p.pop('rule'); pts.append((n, rule, p))
    rep, audit, _ = run_points(logs, pts, ident)
    good = {}
    for n, _, _ in pts:
        bad = {(r.session, r.identity) for r in audit[audit.variant == n].itertuples()}
        good[n] = {(r.session, i): t for r in rep[rep.variant == n].itertuples()
                   for i, t in st.parse_ttc(r.ttc_by_id).items() if (r.session, i) in present - bad}
    paired_table(good, 'paper_b2').to_csv(OUT / 'paired_per_case.csv', index=False)

def paired_table(good, ref):
    """good = {rule: {(session, id): time}}; one row per other rule and case, difference = rule - ref."""
    out = []
    for n in (x for x in good if x != ref):
        for s in SESS:
            k = [x for x in good[n] if x in good[ref] and x[0] == s]
            d = [good[n][x] - good[ref][x] for x in k]
            out.append(dict(rule=n, session=s, pairs=len(k),
                            median_b2=np.median([good[ref][x] for x in k]) if k else np.nan,
                            median_rule=np.median([good[n][x] for x in k]) if k else np.nan,
                            median_diff=np.median(d) if d else np.nan, b2_earlier=sum(v > 1e-9 for v in d),
                            same=sum(abs(v) <= 1e-9 for v in d), rule_earlier=sum(v < -1e-9 for v in d)))
    return pd.DataFrame(out)

def md(df):
    head = list(df.columns)
    rows = ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.astype(object).values]
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + rows)

def att_table(file, names):
    s = pd.read_csv(OUT / file)
    s = s[s.session.isin(['calib', 'test']) & s.variant.isin(names)]
    return md(s[['variant', 'session', 'present', 'confirmed', 'correct', 'confirmed_not_present', 'wrong_track',
                 'unlabelled_track', 'median_ttc_correct', 'cov_5s', 'cov_10s', 'cov_30s', 'cov_60s', 'cov_120s',
                 'wrong_faces', 'unlabelled_faces']])

def ci_table(tag, names):
    m, out = pd.read_csv(OUT / f'{tag}_metrics.csv'), []
    for r in names:
        g = m[m.rule == r].set_index('metric')
        f = lambda k: f"{g.estimate[k]:.2f} [{g.ci_lo[k]:.2f}, {g.ci_hi[k]:.2f}]"
        out.append(dict(rule=r, recall_roster=f('recall_roster'), recall_id=f('recall_id'),
                        precision_id=f('precision_id')))
    return md(pd.DataFrame(out))

def roc_table(kind):
    r, out = pd.read_csv(OUT / 'roc_points.csv'), []
    for x in r[r.session.isin(TEST + ('test',)) & (r.kind == kind)].itertuples():
        out.append(dict(model=x.model, point=x.point.replace('_B2', ''), clip=x.session,
                        tau='any' if x.tau < 0 else round(x.tau, 3), delta=x.delta, rho=x.rho, faces=x.faces,
                        TPIR=f"{x.tpir:.3f} [{x.tpir_lo:.3f}, {x.tpir_hi:.3f}]",
                        FPIR=f"{x.fpir:.4f} [{x.fpir_lo:.4f}, {x.fpir_hi:.4f}]",
                        false_accepts=x.false_accepts, wrong=x.wrong))
    return md(pd.DataFrame(out))

def fill(template, tables):
    """Replaces every {{name}} by tables[name](); an unknown name is an error."""
    return re.sub(r'\{\{(\w+)\}\}', lambda m: tables[m[1]](), template)

def stage_report():
    rules = ['paper_b0', 'paper_b1', 'paper_b2', 'paper_b3', 'paper_b4', 'conf_b4_n3', 'fad_hits3']
    cal = ['cal_B2', 'cal_B3_dmin_gt1', 'cal_B4_nmin_ge2']
    fix = [f'fix_b4_n{n}' for n in (1, 2, 3, 5)] + [f'fix_b3_d{n}' for n in (1, 2, 3, 5)]
    t = lambda f: md(pd.read_csv(OUT / f).round(2))
    tables = dict(
        rules_att=lambda: att_table('rules_summary.csv', rules), rules_ci=lambda: ci_table('rules_test', rules),
        rules_ttc=lambda: t('rules_test_ttc.csv'), paired=lambda: t('paired_per_case.csv'),
        matched_att=lambda: att_table('matched_summary.csv', cal), matched_ci=lambda: ci_table('matched_test', cal),
        matched_ttc=lambda: t('matched_test_ttc.csv'), negatives=lambda: md(pd.read_csv(OUT / 'matched_negatives.csv')),
        fixed_att=lambda: att_table('matched_summary.csv', fix), roc_operating=lambda: roc_table('operating'),
        roc_oracle_1=lambda: roc_table('oracle_fpir_0.01'), roc_oracle_01=lambda: roc_table('oracle_fpir_0.001'))
    (OUT / 'README.md').write_text(fill((OUT / 'README.template.md').read_text(), tables))

STAGES = dict(rules=stage_rules, calib=stage_calib, matched=stage_matched, roc=stage_roc, paired=stage_paired,
              report=stage_report)

def main(argv=None):
    stages = sys.argv[1:] if argv is None else argv
    OUT.mkdir(parents=True, exist_ok=True)
    for s in stages:
        STAGES[s]()

if __name__ == '__main__':
    main()
