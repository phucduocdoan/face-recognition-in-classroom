"""Baseline thresholds (QCFace Q, AdaFace E, ArcFace R100 D; sanity: ArcFace A) from the class_1 15/07 evening pilot.

Protocol section 14 (docs/confirmatory_protocol.md), DECISIONS.md "Protocol open questions" (Q7): thresholds are
calibrated on the pilot calibration clips only, with the paper objective: no false attendance in the calibration
checks, then highest recall, then shortest median time to confirm; paper grid, K 200. CPU only, 2 threads.
Nothing here reads or replays X, Y or Z logs. Outputs go to downloads/results/baseline_calib/ and are never
overwritten (a stage stops if its output exists).

Stages (all from the repo root):
  gallery    per-model galleries from the crops kept by the gated gallery (manifest_src07mg.csv): crop -> log row
             (greedy one-to-one by cosine of the crop embedding to the ArcFace log embeddings of the same frame,
             as reconstruct_gallery.label_rows), then that model's log embedding of the row.
  calibrate  grids B0 (tau) and B2 (tau, delta, rho) on the calibration clips, checks:
               absent  every track labelled s is removed from the queries, s stays in the gallery: s must not be
                       confirmed (one check per student present in the calibration clips)
               loo     s is removed from the gallery, only the faces of s's tracks are queried: nothing may be
                       accepted (one check per student present)
               other   (variant other16 only) two 16 Jun clips of nobody enrolled: nothing may be accepted
             selects the point; extends the grid when the optimum sits on a tau or delta edge of the paper grid.
  pilot      confirmed / identity-correct / missed on calib, T07, T06, T02 at given points.
  Example:
    .venv/bin/python scripts/calibrate_baselines.py gallery
    .venv/bin/python scripts/calibrate_baselines.py calibrate --models A Q E D --variant pilot
    .venv/bin/python scripts/calibrate_baselines.py pilot --thresholds downloads/results/baseline_calib/selected_pilot.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = '2'

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

SESSION = '2025-07-15_evening'
OUT = ROOT / 'downloads/results/baseline_calib'
GS = ROOT / 'downloads/results/gallery_source'
GATE = ROOT / 'downloads/results/gallery_gate'
MODEL_ROOTS = {'A': 'downloads/logs', 'Q': 'downloads/logs_emb/QCFace_ir100',
               'E': 'downloads/logs_emb/E_adaface_ir101_webface12m', 'D': 'downloads/logs_emb/D_arcface_r100_ms1mv3'}
NAMES = {'A': 'ArcFace R50 buffalo_l (frozen paper model, sanity)', 'Q': 'QCFace IR100', 'E': 'AdaFace IR101 WebFace12M',
         'D': 'ArcFace R100 MS1Mv3'}
OTHER_SESSION = '2025-06-16_afternoon'
# the two 16 Jun clips with most logged faces (rule fixed before any result: 2961 and 2923 faces)
OTHER_CLIPS = ('UNIDENTIFIED__140846.805', 'UNIDENTIFIED__140020.698')
OTHER_EMB = {'A': 'downloads/logs', 'Q': 'downloads/logs_emb/QCFace_ir100',
             'E': 'downloads/results/baseline_calib/emb_16jun/E', 'D': 'downloads/results/baseline_calib/emb_16jun/D'}
CALIB_CLIPS = ('CAM_07__195019.394', 'CAM_07__195523.468')
# Options of the ungated recalibration (defaults = the gated run of downloads/results/baseline_calib, unchanged):
MANIFEST = GATE / 'manifest_src07mg.csv'  # kept crops that define the gallery
A_ORIG = (GATE / 'gallery_src07mg.faiss', GATE / 'gallery_src07mg_labels.pkl')  # crop-embedding gallery of model A_orig
VOTE = 'k'  # vote normalisation of the checks and of the pilot points (k | candidate)
DROP_UNALIGNED = False  # gallery stage: keep only rows with aligned = 1
K = 200
EPS = 1e-9


def grid(lo, hi, step):
    return [round(float(x), 2) for x in np.arange(lo, hi + step / 2, step)]


PAPER_GRID = dict(tau=grid(0.30, 0.80, 0.02), delta=grid(0, 0.20, 0.02), rho=grid(0, 1.0, 0.2))
EXT_GRID = dict(tau=grid(0.10, 0.96, 0.02), delta=grid(0, 0.40, 0.02), rho=grid(0, 1.0, 0.2))


def load_emb(path):
    e = np.load(path).astype(np.float32)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ crops -> log rows
def match_rows(src, Ecrop, faces, X, thr):
    """Greedy one-to-one match of crops to log rows per frame.

    src: DataFrame (path, frame) of the crops of one clip; Ecrop: their embeddings (rows aligned with src);
    faces: the clip's log DataFrame (column frame); X: its ArcFace embeddings. A crop gets the row of the same
    frame with the highest cosine, each crop and each row used once, only above thr (as
    reconstruct_gallery.label_rows). Returns DataFrame(path, row, cos)."""
    rows_of = faces.groupby('frame').indices
    src = src.reset_index(drop=True)
    paths = src.path.to_numpy()
    out = []
    for f, g in src.groupby('frame'):
        r = rows_of.get(int(f))
        if r is None:
            continue
        ci = g.index.to_numpy()
        S = Ecrop[ci] @ X[r].T
        while S.size and S.max() > thr:
            i, j = np.unravel_index(np.argmax(S), S.shape)
            out.append((paths[ci[i]], int(r[j]), float(S[i, j])))
            S[i, :] = -2
            S[:, j] = -2
    return pd.DataFrame(out, columns=['path', 'row', 'cos'])


def stage_gallery(a):
    import reconstruct_gallery as rg
    OUT.mkdir(parents=True, exist_ok=True)
    mp_file = OUT / 'crop_row_map.csv'
    if mp_file.exists():
        raise SystemExit(f'{mp_file} exists; not overwriting')
    man = pd.read_csv(MANIFEST, dtype={'label': str})
    paths = (GS / 'list_src07m.txt').read_text().split()
    Ec = load_emb(GS / 'emb_src07m.npy')
    pos = {p: i for i, p in enumerate(paths)}
    assert set(man.path) == set(paths), 'manifest and crop list differ'
    src = pd.read_csv(GS / 'crop_source.csv', dtype={'label': str})
    src = src[src.path.isin(pos) & src['clip'].isin(rg.GALLERY_CLIPS) & (src.cos > a.thr)]
    A = ROOT / MODEL_ROOTS['A'] / SESSION
    mapped = []
    for clip in rg.GALLERY_CLIPS:
        s = src[src['clip'] == clip]
        faces = pd.read_csv(A / f'{clip}.csv')
        m = match_rows(s[['path', 'frame']], Ec[[pos[p] for p in s.path]], faces, load_emb(A / f'{clip}.npy'), a.thr)
        m['clip'] = clip
        mapped.append(m)
    mp = pd.concat(mapped, ignore_index=True)
    kept = man[man.kept][['path', 'label']].copy()
    kept = kept.merge(mp, on='path', how='left')
    kept['mapped'] = kept.row.notna()
    cache = {}
    for clip in rg.GALLERY_CLIPS:
        cache[clip] = pd.read_csv(A / f'{clip}.csv').aligned.to_numpy()
    kept['aligned'] = [cache[c][int(r)] if m else np.nan for c, r, m in zip(kept['clip'], kept.row.fillna(0), kept.mapped)]
    # the other models' csv are copies of the ArcFace csv: check, so rows mean the same face
    for m, root in MODEL_ROOTS.items():
        if m == 'A':
            continue
        for clip in rg.GALLERY_CLIPS:
            same = pd.read_csv(ROOT / root / SESSION / f'{clip}.csv').equals(pd.read_csv(A / f'{clip}.csv'))
            assert same, f'{m} {clip}: csv differs from the ArcFace log'
    kept['dup_row'] = kept.mapped & kept.duplicated(['clip', 'row'], keep=False)
    mp_file.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(mp_file, index=False)
    ok = kept[kept.mapped].copy()
    ok['row'] = ok.row.astype(int)
    n_unaligned = int((ok.aligned == 0).sum())
    if DROP_UNALIGNED:  # ungated gallery: the faces the X/Y/Z galleries take (aligned = 1)
        ok = ok[ok.aligned == 1]
    summ = dict(manifest=str(MANIFEST), dropped_unaligned=n_unaligned if DROP_UNALIGNED else 0, vectors_used=len(ok), kept_crops=len(kept), mapped=int(kept.mapped.sum()), unmapped=int((~kept.mapped).sum()),
                mapped_unaligned=int((ok.aligned == 0).sum()), duplicate_rows=int(kept.dup_row.sum()),
                min_cos=float(ok.cos.min()), mean_cos=float(ok.cos.mean()))
    for m, root in MODEL_ROOTS.items():
        vec, lab = [], []
        for clip, g in ok.groupby('clip', sort=False):
            X = load_emb(ROOT / root / SESSION / f'{clip}.npy')
            vec.append(X[g.row.to_numpy()])
            lab += g.label.tolist()
        np.savez_compressed(OUT / f'gallery_{m}.npz', emb=np.concatenate(vec), labels=np.array(lab))
    summ['per_label'] = ok.label.value_counts().sort_index().to_dict()
    (OUT / 'gallery_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


def load_gallery(model):
    """Gallery of a model: 'A_orig' is the gated crop-embedding gallery (gallery_src07mg), else the npz."""
    from analysis.replay import Gallery
    if model == 'A_orig':
        return Gallery.from_files(*A_ORIG)
    z = np.load(OUT / f'gallery_{model}.npz', allow_pickle=True)
    return Gallery.from_arrays(z['emb'], [str(x) for x in z['labels']])


# ------------------------------------------------------------------ calibration checks
def face_stats(gal, emb, k=K):
    from analysis.replay import face_stats as fs
    return fs(gal, emb, k, VOTE) if len(emb) else dict(cand=np.array([], object), score=np.array([]),
                                                  second=np.array([]), vote=np.array([]))


def acc_mask(st, tau, delta, rho):
    from analysis.replay import accepted_mask
    return accepted_mask(st, tau, delta, rho) if len(st['cand']) else np.zeros(0, bool)


def load_calib(model, tracks):
    """Calibration queries of a model: aligned faces of the calibration clips with the identity of their track
    ('' = no identity) and session time (log time + offset_sec of mapping_split.csv, from the first clip)."""
    mp = pd.read_csv(GS / 'mapping_split.csv')
    mp = mp[mp.camera.isin(CALIB_CLIPS)].set_index('camera')
    ident = {(r.camera, int(r.track_id)): (r.identity or '') for r in tracks.itertuples()}
    emb, tm, trk, idt = [], [], [], []
    t0 = float(mp.offset_sec.min())
    for clip in CALIB_CLIPS:
        d = ROOT / MODEL_ROOTS[model.split('_')[0]] / SESSION
        f = pd.read_csv(d / f'{clip}.csv')
        keep = f.aligned.to_numpy() == 1
        X = load_emb(d / f'{clip}.npy')[keep]
        f = f[keep]
        emb.append(X)
        tm.append(f.time_sec.to_numpy(float) + float(mp.offset_sec[clip]) - t0)
        trk.append(f.track_id.to_numpy(int))
        idt.append(np.array([ident.get((clip, int(t)), '') for t in f.track_id], dtype=object))
    return dict(emb=np.concatenate(emb), time=np.concatenate(tm), track=np.concatenate(trk), ident=np.concatenate(idt))


def load_other(model):
    out = []
    for clip in OTHER_CLIPS:
        d = ROOT / OTHER_EMB[model] / OTHER_SESSION
        f = pd.read_csv(d / f'{clip}.csv')
        keep = f.aligned.to_numpy() == 1
        out.append(load_emb(d / f'{clip}.npy')[keep])
    return out


class Checks:
    """Cached neighbor statistics of every calibration check for one model and gallery."""

    def __init__(self, gal, cd, present, others=()):
        from analysis.replay import Gallery
        self.cd, self.present = cd, sorted(present)
        self.st = face_stats(gal, cd['emb'])
        vecs = gal.index.reconstruct_n(0, gal.index.ntotal)
        labs = np.asarray(gal.labels)
        # absent(s): s stays in the gallery, its labelled tracks are not queried. A face of s on an unlabelled
        # track (37% of the calibration faces) may really be s, so only faces of tracks labelled with another
        # identity are probes: accepting them as s is a wrong confirmation.
        self.abs_idx = {s: np.flatnonzero((self.st['cand'] == s) & (cd['ident'] != s) & (cd['ident'] != ''))
                        for s in self.present}
        self.loo = {}
        for s in self.present:
            probe = np.flatnonzero(cd['ident'] == s)
            g2 = Gallery.from_arrays(vecs[labs != s], labs[labs != s])
            self.loo[s] = face_stats(g2, cd['emb'][probe])
        self.other = [face_stats(gal, e) for e in others]

    def metrics(self, tau, delta, rho):
        cd, st = self.cd, self.st
        acc = acc_mask(st, tau, delta, rho)
        idx = np.flatnonzero(acc)
        first = {}
        for i in idx[np.argsort(cd['time'][idx], kind='stable')]:
            first.setdefault(st['cand'][i], i)
        P = set(self.present)
        conf = set(first)
        fa_abs = sum(bool(acc[self.abs_idx[s]].any()) for s in self.present)
        fa_loo = sum(bool(acc_mask(self.loo[s], tau, delta, rho).any()) for s in self.present)
        fa_oth = sum(len(set(o['cand'][acc_mask(o, tau, delta, rho)])) for o in self.other)
        times = [cd['time'][first[s]] for s in conf & P]
        return dict(confirmed=len(conf), confirmed_present=len(conf & P), present=len(P),
                    id_correct=sum(cd['ident'][first[s]] == s for s in conf & P), wrong_not_present=len(conf - P),
                    recall=len(conf & P) / max(len(P), 1), median_ttc=float(np.median(times)) if times else np.nan,
                    fa_absent=fa_abs, fa_loo=fa_loo, fa_other=fa_oth, fa_total=fa_abs + fa_loo + fa_oth)


def run_grid(chk, rule, g):
    rows = []
    taus = g['tau']
    deltas = [0.0] if rule == 'B0' else g['delta']
    rhos = [0.0] if rule == 'B0' else g['rho']
    for tau in taus:
        for d in deltas:
            for r in rhos:
                rows.append(dict(rule=rule, tau=tau, delta=d, rho=r, **chk.metrics(tau, d, r)))
    return pd.DataFrame(rows)


def select(df):
    """Paper objective on a grid table: fa_total == 0, then highest recall, then shortest median time.
    Ties (same recall and median time, to 1e-9) go to the most conservative point: highest tau, delta, rho.
    Returns (row or None, number of tied points, tied sub-table)."""
    ok = df[df.fa_total == 0]
    if ok.empty:
        return None, 0, ok
    ok = ok.assign(_m=ok.median_ttc.fillna(np.inf))
    best = ok[ok.recall >= ok.recall.max() - EPS]
    best = best[best._m <= best._m.min() + EPS]
    top = best.sort_values(['tau', 'delta', 'rho'], ascending=False).iloc[0]
    return top.drop('_m'), len(best), best.drop(columns='_m')


def on_edge(row, rule, g=PAPER_GRID):
    """Edges of the paper grid that the extension can move: tau at 0.30 or 0.80, delta at 0.20 (B2)."""
    e = []
    if row.tau <= g['tau'][0] + EPS:
        e.append('tau_low')
    if row.tau >= g['tau'][-1] - EPS:
        e.append('tau_high')
    if rule == 'B2' and row.delta >= g['delta'][-1] - EPS:
        e.append('delta_high')
    return e


def better(a, b):
    """True when point a beats b on recall, then on median time (both feasible)."""
    if a.recall > b.recall + EPS:
        return True
    return abs(a.recall - b.recall) <= EPS and a.median_ttc < b.median_ttc - EPS


def calibrate_model(model, tracks, variant, gal=None, tag=None):
    gal = gal or load_gallery(model)
    cd = load_calib(model, tracks)
    present = sorted({i for i in set(cd['ident']) if i and i in set(gal.labels)})
    others = load_other(model.split('_')[0]) if variant == 'other16' else []
    chk = Checks(gal, cd, present, others)
    res = {}
    for rule in ('B0', 'B2'):
        paper = run_grid(chk, rule, PAPER_GRID)
        p, n_tied, tied = select(paper)
        ext = run_grid(chk, rule, EXT_GRID)
        e, n_tied_e, tied_e = select(ext)
        edges = [] if p is None else on_edge(p, rule)
        use = 'paper'
        chosen = p
        if p is None or edges:
            if e is not None and (p is None or better(e, p)):
                use, chosen = 'extended', e
        res[rule] = dict(paper=None if p is None else p.to_dict(), paper_ties=n_tied, paper_edges=edges,
                         extended=None if e is None else e.to_dict(), extended_ties=n_tied_e, used=use,
                         chosen=None if chosen is None else chosen.to_dict(),
                         tied_range=tie_range(tied if use == 'paper' else tied_e))
        paper.assign(grid='paper').to_csv(OUT / f'grid_{tag or model}_{variant}_{rule}_paper.csv', index=False)
        ext.assign(grid='extended').to_csv(OUT / f'grid_{tag or model}_{variant}_{rule}_ext.csv', index=False)
    res['n_present'] = len(present)
    res['present'] = present
    return res


def tie_range(t):
    if t is None or len(t) == 0:
        return None
    return {k: [float(t[k].min()), float(t[k].max())] for k in ('tau', 'delta', 'rho')}


# ------------------------------------------------------------------ pilot report
def trace_correct(rule, p, acc, ident):
    from core.confirmation import RecognitionCounter
    """{label: identity-correct?} for the confirmations of one (session, point): the faces the counter
    counted (B0, B2, B4) or the track that reached the hits (FAD) must all be on tracks labelled with the ID."""
    out = {}
    a = acc.assign(tid=[ident.get((c, t), '') for c, t in zip(acc.camera, acc.track_id)])
    for lab, g in a.groupby('label'):
        g = g.sort_values('time', kind='stable')
        if rule == 'FAD':
            cnt, ok, hit = {}, False, False
            for r in g.itertuples():
                k = (r.camera, r.track_id)
                cnt[k] = cnt.get(k, 0) + 1
                if cnt[k] >= int(p['hits']):
                    ok, hit = r.tid == lab, True
                    break
            out[lab] = ok if hit else None
        else:
            n_min, gap = (int(p['n_min']), float(p['min_gap'])) if rule == 'B4' else (1, 0.0)
            ctr, counted = RecognitionCounter(n_min, gap), []
            for r in g.itertuples():
                before = ctr.counts.get(lab, 0)
                ctr.add(lab, r.time)
                if ctr.counts.get(lab, 0) > before:
                    counted.append(r.tid)
                if lab in ctr.confirmed_at:
                    break
            out[lab] = (bool(counted) and all(x == lab for x in counted)) if lab in ctr.confirmed_at else None
    return out


def pilot_points(thr):
    """[(name, rule, params)] from {'B0': {tau}, 'B2': {tau, delta, rho}}: B0, B2, B4 n_min 3 (B2 point), FAD hits 3
    at the B2 tau and at the B0 tau (the protocol text says the B0 tau, run_confirmatory.py uses the B2 tau)."""
    base = dict(top_k=K, d_min=1.0, n_min=1, min_gap=0.0, hits=3, sample_interval=5.0)
    if VOTE != 'k':
        base['vote_norm'] = VOTE
    b0, b2 = thr['B0'], thr['B2']
    return [('B0', 'B0', {**base, 'tau': b0['tau'], 'delta': 0.0, 'rho': 0.0}),
            ('B2', 'B2', {**base, **{k: b2[k] for k in ('tau', 'delta', 'rho')}}),
            ('B4 n3', 'B4', {**base, **{k: b2[k] for k in ('tau', 'delta', 'rho')}, 'n_min': 3}),
            ('FAD h3 tau_B2', 'FAD', {**base, 'tau': b2['tau'], 'delta': 0.0, 'rho': 0.0}),
            ('FAD h3 tau_B0', 'FAD', {**base, 'tau': b0['tau'], 'delta': 0.0, 'rho': 0.0})]


def pilot_run(model, thr, gal=None, splits=('calib', 'T07', 'T06', 'T02')):
    """DataFrame: point, split, confirmed, confirmed_present, id_correct, missed, present, accepted_faces,
    confirmed_not_present, not_present_ids. Same definitions as downloads/results/explore_rule/explore_rule.py."""
    import analysis.replay as rp
    from analysis.pilot_funnel import present_pairs
    gal = gal or load_gallery(model)
    root = ROOT / MODEL_ROOTS[model.split('_')[0]] / SESSION
    entries = rp.read_entries(mapping=GS / 'mapping_split.csv')
    for e in entries:
        e['log_dir'] = root
    entries = [e for e in entries if e['session'] in splits]
    tracks = pd.read_csv(GS / 'track_labels_m.csv', dtype={'identity': str, 'top_label': str}, keep_default_na=False)
    import reconstruct_gallery as rg
    enrolled = set(gal.labels)
    pres = {}  # present = an aligned face on a labelled track
    for split, i in present_pairs(tracks[tracks.camera.map(rg.SPLIT_OF).isin(splits)], root):
        if i in enrolled:
            pres.setdefault(split, set()).add(i)
    ident = {(r.camera, int(r.track_id)): r.identity for r in tracks.itertuples()}
    pts = pilot_points(thr)
    acc = []
    res = rp.replay(gal, entries, [(rule, p) for _, rule, p in pts], accepted_out=acc)
    acc = pd.concat(acc, ignore_index=True)
    res = res[res.camera == 'ALL']
    rows = []
    for name, rule, p in pts:
        rr = res[(res.rule == rule)]
        rr = rr[np.isclose(rr.tau, p['tau'])]
        if rule == 'B4':
            rr = rr[rr.n_min == p['n_min']]
        if rule == 'FAD':
            rr = rr[rr.hits == p['hits']]
        if rule in ('B2', 'B4'):
            rr = rr[np.isclose(rr.delta, p['delta']) & np.isclose(rr.rho, p['rho'])]
        aa = acc[(acc.rule == rule) & np.isclose(acc.tau, p['tau'] if rule not in ('B0', 'FAD') else p['tau'])]
        if rule in ('B2', 'B4'):
            aa = aa[np.isclose(aa.delta, p['delta']) & np.isclose(aa.rho, p['rho'])]
        for r in rr.to_dict('records'):
            s = r['session']
            conf = [x for x in str(r['confirmed_ids']).split(';') if x and x != 'nan']
            P = pres.get(s, set())
            corr = trace_correct(rule, p, aa[aa.session == s], ident) if conf else {}
            rows.append(dict(point=name, rule=rule, tau=p['tau'], delta=p['delta'], rho=p['rho'], split=s,
                             confirmed=len(conf), confirmed_present=sum(x in P for x in conf),
                             confirmed_not_present=sum(x not in P for x in conf), present=len(P),
                             id_correct=sum(bool(corr.get(x)) for x in conf if x in P), missed=len(P - set(conf)),
                             accepted_faces=int(r['accepted_faces']),
                             not_present_ids=';'.join(sorted(x for x in conf if x not in P)),
                             ttc_median=r['ttc_median']))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ cli
def read_tracks():
    return pd.read_csv(GS / 'track_labels_m.csv', dtype={'identity': str, 'top_label': str}, keep_default_na=False)


def stage_calibrate(a):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f'selected_{a.variant}{a.suffix}.json'
    if f.exists():
        raise SystemExit(f'{f} exists; not overwriting')
    tracks = read_tracks()
    out = {}
    for m in a.models:
        print('calibrating', m, a.variant, flush=True)
        out[m] = calibrate_model(m, tracks, a.variant)
        for rule in ('B0', 'B2'):
            r = out[m][rule]
            print(m, rule, 'paper', r['paper'], 'edges', r['paper_edges'], 'used', r['used'], 'chosen', r['chosen'], flush=True)
    f.write_text(json.dumps(out, indent=1, default=float))


def stage_pilot(a):
    thr = json.loads(Path(a.thresholds).read_text())
    dst = OUT / f'pilot_{Path(a.thresholds).stem}.csv'
    if dst.exists():
        raise SystemExit(f'{dst} exists; not overwriting')
    rows = []
    for m in a.models:
        t = {r: thr[m][r]['chosen'] for r in ('B0', 'B2')}
        rows.append(pilot_run(m, t).assign(model=m))
    pd.concat(rows).to_csv(dst, index=False)
    print(dst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    g = sub.add_parser('gallery')
    g.add_argument('--thr', type=float, default=0.7, help='cosine of crop and log row (as the reconstruction)')
    c = sub.add_parser('calibrate')
    c.add_argument('--models', nargs='+', default=['A', 'Q', 'E', 'D'])
    c.add_argument('--variant', choices=['pilot', 'other16'], default='pilot')
    c.add_argument('--suffix', default='', help='added to the selected_<variant> file name (run models in parts)')
    p = sub.add_parser('pilot')
    for s in (g, c, p):
        s.add_argument('--out_dir', help='output folder (default downloads/results/baseline_calib)')
    g.add_argument('--manifest', help='kept-crop manifest (default gallery_gate/manifest_src07mg.csv)')
    g.add_argument('--drop_unaligned', action='store_true', help='keep only mapped rows with aligned = 1')
    c.add_argument('--vote_norm', choices=['k', 'candidate'], default='k')
    c.add_argument('--a_orig', nargs=2, metavar=('FAISS', 'LABELS_PKL'), help='crop gallery of model A_orig')
    p.add_argument('--vote_norm', choices=['k', 'candidate'], default='k')
    p.add_argument('--a_orig', nargs=2, metavar=('FAISS', 'LABELS_PKL'), help='crop gallery of model A_orig')
    p.add_argument('--thresholds', required=True)
    p.add_argument('--models', nargs='+', default=['Q', 'E', 'D'])
    a = ap.parse_args(argv)
    global OUT, MANIFEST, A_ORIG, VOTE, DROP_UNALIGNED
    if a.out_dir:
        OUT = ROOT / a.out_dir
    if getattr(a, 'manifest', None):
        MANIFEST = ROOT / a.manifest
    if getattr(a, 'a_orig', None):
        A_ORIG = tuple(ROOT / x for x in a.a_orig)
    VOTE = getattr(a, 'vote_norm', 'k')
    DROP_UNALIGNED = getattr(a, 'drop_unaligned', False)
    {'gallery': stage_gallery, 'calibrate': stage_calibrate, 'pilot': stage_pilot}[a.stage](a)


if __name__ == '__main__':
    main()
