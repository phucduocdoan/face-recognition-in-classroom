"""Exploratory gallery ablations on the 15/07 evening pilot (lane L2, reviewer R1.9, R1.10, R2.6).

Stages (CPU only, galleries are built in memory and never written):
  balance   K x per-student gallery cap (R1.9): runner-up absence, B2/B4, wide runner-up
  cleaning  each cleaning step of scripts/clean_gallery.py left out (R1.10)
  camera    gallery with / without the target camera, size-matched controls, face-size bins (R2.6)
  sizes     T02 against T06 by face width for the students labelled in both (R2.6)
  embedder  Table 4 and S5 under gallery selections that use no embedder (R1.10)
Everything is exploratory: run after the pilot had been seen.

  .venv/bin/python scripts/pilot_gallery.py balance cleaning camera sizes embedder
"""
import argparse
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import analysis.replay as rp  # noqa: E402
import calibrate_baselines as cb  # noqa: E402  (sets the BLAS thread variables to 2)
import clean_gallery as cg  # noqa: E402
import reconstruct_gallery as rg  # noqa: E402

D = ROOT / 'downloads'
OUT = D / 'results/pilot_gallery'
GS = D / 'results/gallery_source'
SESSION = '2025-07-15_evening'
TAU, DELTA, RHO = 0.62, 0.20, 0.8  # frozen paper B2
MATCH_CLIP = 'CAM_02__192959.726'  # only CAM_02 clip of the evening that is not a test clip
TESTS = ('T07', 'T06', 'T02')
WIDTH_BINS = (0, 32, 48, 64, 96, 10 ** 6)


# ------------------------------------------------------------------ pure helpers (tested)
def cap_per_id(labels, E, n, method='fps', seed=0):
    """Boolean mask keeping at most n rows per label: farthest-point sampling (the cleaning's cap
    step) or uniform random with a seed."""
    labels = np.asarray(labels)
    keep = np.zeros(len(labels), bool)
    rng = np.random.default_rng(seed)
    for lab in sorted(set(labels)):
        rows = np.flatnonzero(labels == lab)
        if len(rows) > n:
            if method == 'fps':
                rows = rows[cg.step_cap(cg.unit(E[rows]), n)[0]]
            else:
                rows = rng.choice(rows, n, replace=False)
        keep[rows] = True
    return keep


def match_counts(labels, target, seed=0):
    """Random subset of the rows with target[label] rows per label (size-matched control)."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(labels), bool)
    for lab, n in target.items():
        rows = np.flatnonzero(labels == lab)
        keep[rng.choice(rows, min(n, len(rows)), replace=False)] = True
    return keep


def wide_second(G, glabels, emb, cand, batch=1024):
    """Best cosine of any identity other than cand over the whole gallery (-1 if there is none)."""
    order = np.argsort(glabels, kind='stable')
    lab = np.asarray(glabels)[order]
    uniq, starts = np.unique(lab, return_index=True)
    pos = {l: i for i, l in enumerate(uniq)}
    out = np.full(len(emb), -1.0)
    if len(uniq) < 2:
        return out
    for i in range(0, len(emb), batch):
        M = np.maximum.reduceat(emb[i:i + batch] @ G[order].T, starts, axis=1)
        M[np.arange(len(M)), [pos[c] for c in cand[i:i + batch]]] = -np.inf
        out[i:i + batch] = M.max(1)
    return out


def tpir_at_fpir(neg_top1, gen_top1, gen_correct, fpir):
    """(threshold, share of genuine queries that are rank-1 correct with top-1 above it): the
    threshold is the smallest one that accepts at most a share fpir of the non-enrolled queries."""
    s = np.sort(neg_top1)[::-1]
    k = int(np.floor(fpir * len(s)))
    thr = float(np.nextafter(s[k], np.inf)) if k < len(s) else -np.inf
    return thr, float(np.mean((gen_top1 >= thr) & gen_correct))


def locked_points(cal):
    """Frozen paper points of A; B0 and B2 of Q, E, D from <cal>/thresholds_*.txt (protocol baselines)."""
    out = {'A': dict(B0=dict(tau=0.74), B2=dict(tau=TAU, delta=DELTA, rho=RHO))}
    for x in 'QED':
        t = dict(l.split(': ') for l in (Path(cal) / f'thresholds_{x}.txt').read_text().splitlines()
                 if ': ' in l and not l.startswith('#'))
        out[x] = dict(B0=dict(tau=float(t['tau_b0'])),
                      B2=dict(tau=float(t['tau']), delta=float(t['delta']), rho=float(t['rho'])))
    return out


# ------------------------------------------------------------------ data
def load_crops():
    """Crops of the gallery clips plus MATCH_CLIP: (frame table path/label/clip, ArcFace embeddings).
    Label 37 is merged into 30 as in gallery_src07m. Sorted as emb_src07m for the gallery clips."""
    paths, labels, _ = rg.list_crops(D / 'drive_videos_2/extracted/fusion_face_label_class_1')
    E = rg.read_crop_embeddings(D / 'gallery/class_1_all/index.faiss', D / 'gallery/class_1_all/labels.pkl',
                                labels)
    src = pd.read_csv(GS / 'crop_source.csv', dtype={'label': str}).set_index('path')
    src = src.reindex(paths)
    keep = (src.cos > 0.7).to_numpy() & src['clip'].isin(rg.GALLERY_CLIPS + (MATCH_CLIP,)).to_numpy()
    tab = pd.DataFrame(dict(path=paths, label=['30' if l == '37' else l for l in labels],
                            clip=src['clip'].to_numpy(), frame=src.frame.to_numpy()))[keep]
    return tab.reset_index(drop=True), cg.unit(np.asarray(E)[keep])


def clean_mask(tab, E, idx, **off):
    """Rows of idx (positions in tab) kept by the four cleaning steps; off changes thresholds."""
    paths = tab.path.to_numpy()[idx].tolist()
    man = cg.clean(E[idx], tab.label.to_numpy()[idx].tolist(), paths, **off)[0]
    kept = man.set_index('path').kept.reindex(paths).to_numpy(bool)
    out = np.zeros(len(tab), bool)
    out[idx[kept]] = True
    return out


class Queries:
    """Pilot faces (all aligned, with track identity) and clean-negative faces that can reach
    top-1 >= TAU against any subset of the superset gallery."""

    def __init__(self, superset, negatives=True):
        tracks = cb.read_tracks()
        ident = {(r.camera, int(r.track_id)): r.identity for r in tracks.itertuples()}
        meta, emb = [], []
        for e in rp.read_entries(mapping=GS / 'mapping_split.csv'):
            faces, X, m = rp.load_log(D / 'logs' / SESSION, e['camera'])
            k = faces.aligned.to_numpy() == 1
            f = faces[k]
            meta.append(pd.DataFrame(dict(
                split=e['session'], camera=e['camera'], track_id=f.track_id.to_numpy(int),
                time=f.time_sec.to_numpy(float) + e['offset_sec'], width=(f.x2 - f.x1).to_numpy(float),
                ident=[ident.get((e['camera'], int(t)), '') for t in f.track_id])))
            emb.append(cg.unit(X[k]))
        self.meta = pd.concat(meta, ignore_index=True)
        self.emb = np.concatenate(emb)
        neg, sess = [np.empty((0, self.emb.shape[1]), np.float32)], []
        if not negatives:
            self.neg, self.neg_session = neg[0], np.asarray(sess)
            return
        for e in rp.read_entries(mapping=D / 'results/negative/mapping_base.csv'):
            if e['session'] == '2025-07-17 evening':
                continue
            faces, X, _ = rp.load_log(e['log_dir'], e['camera'])
            X = cg.unit(X[faces.aligned.to_numpy() == 1])
            if not len(X):
                continue
            m = np.concatenate([(X[i:i + 4096] @ superset.T).max(1) for i in range(0, len(X), 4096)])
            neg.append(X[m >= TAU - 1e-4])
            sess += [e['session']] * int((m >= TAU - 1e-4).sum())
            print('neg', e['session'], e['camera'], len(X), len(neg[-1]), flush=True)
        self.neg = np.concatenate(neg)
        self.neg_session = np.asarray(sess)


def stats(gal, G, emb, k, vote_norm='k', wide=False, cand_mask_tau=TAU):
    """Indices with top-1 >= tau and their decide() fields."""
    if not len(emb):
        return np.empty(0, int), None
    top1 = gal.index.search(np.ascontiguousarray(emb), 1)[0][:, 0]
    sv = np.flatnonzero(top1 >= cand_mask_tau)
    st = rp.face_stats(gal, emb[sv], k, vote_norm)
    if wide and len(sv):
        st['second'] = wide_second(G, gal.labels.astype(str), emb[sv], st['cand'].astype(str))
    return sv, st


def evaluate(q, G, glabels, k=200, vote_norm='k', wide=False, n_mins=(1, 3), negatives=True):
    """Long rows for one gallery: pilot (split, n_min) and clean negatives (n_min), rule B2/B4."""
    gal = rp.Gallery.from_arrays(G, glabels)
    G = gal.index.reconstruct_n(0, gal.index.ntotal)
    enrolled = set(gal.labels)
    m = q.meta
    sv, st = stats(gal, G, q.emb, k, vote_norm, wide)
    acc = rp.accepted_mask(st, TAU, DELTA, RHO)
    a = m.iloc[sv[acc]].assign(label=st['cand'][acc].astype(str), absent=st['second'][acc] == -1.0)
    rows = []
    for split in ('calib',) + TESTS:
        present = {i for i in set(m.ident[m.split == split]) if i and i in enrolled}
        s = a[a.split == split]
        lab = s[s.ident != '']
        for n in n_mins:
            ok = cb.trace_correct('B4', dict(n_min=n, min_gap=0.0), s, {
                (r.camera, r.track_id): r.ident for r in s.itertuples()})
            conf = {l for l, v in ok.items() if v is not None}
            rows.append(dict(set=split, n_min=n, confirmed=len(conf), id_correct=sum(ok[l] for l in conf & present),
                             not_present=len(conf - present), present=len(present), missed=len(present - conf),
                             acc_faces=len(s), acc_no_runner_up=int(s.absent.sum()),
                             acc_labelled_correct=int((lab.label == lab.ident).sum()),
                             acc_labelled_wrong=int((lab.label != lab.ident).sum()),
                             labelled_faces=int((m[m.split == split].ident.isin(enrolled)).sum())))
    if negatives:
        sv, st = stats(gal, G, q.neg, k, vote_norm, wide)
        acc = rp.accepted_mask(st, TAU, DELTA, RHO)
        na = pd.DataFrame(dict(session=q.neg_session[sv[acc]], label=st['cand'][acc].astype(str),
                               absent=st['second'][acc] == -1.0))
        cnt = na.groupby(['session', 'label']).size()
        for n in n_mins:
            fa = cnt[cnt >= n]
            rows.append(dict(set='clean_neg', n_min=n, confirmed=len(fa),
                             sessions_with_fa=fa.index.get_level_values('session').nunique(),
                             acc_faces=len(na), acc_no_runner_up=int(na.absent.sum())))
    return rows, a


def total(df, keys):
    """Test clips (T07+T06+T02) pooled, then calib and clean negatives, one row per keys and n_min."""
    df = df.assign(set=df['set'].where(~df['set'].isin(TESTS), 'test'))
    return df.groupby(keys + ['set', 'n_min'], sort=False, dropna=False).sum(min_count=1).reset_index()


def save(rows, name, keys):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f'{name}_by_split.csv', index=False)
    total(df, keys).to_csv(OUT / f'{name}.csv', index=False)
    print(name, 'saved', flush=True)


# ------------------------------------------------------------------ stages
def src07m_mask(tab, E):
    """The kept crops of gallery_src07m (checked against its manifest)."""
    idx = np.flatnonzero(tab['clip'].isin(rg.GALLERY_CLIPS))
    mask = clean_mask(tab, E, idx)
    man = pd.read_csv(GS / 'manifest_src07m.csv')
    diff = set(tab.path[mask]) ^ set(man.path[man.kept])
    print(f'src07m: {mask.sum()} vectors, {len(diff)} differ from the stored manifest', flush=True)
    return mask


def stage_balance(q, tab, E):
    base = src07m_mask(tab, E)
    G, L = E[base], tab.label.to_numpy()[base]
    nmin_id = int(pd.Series(L).value_counts().min())
    variants = [('all', 'none', 0, np.ones(len(L), bool))]
    for n in (500, nmin_id, 100, 50):
        variants.append((n, 'fps', 0, cap_per_id(L, G, n)))
        variants += [(n, 'random', s, cap_per_id(L, G, n, 'random', s)) for s in range(3)]
    rows = []
    for n, method, seed, m in variants:
        for k in (50, 100, 200, 400):
            for vote in ('k', 'candidate'):
                for wide in (False, True):
                    if wide and (vote != 'k' or method == 'random'):
                        continue
                    r, _ = evaluate(q, G[m], L[m], k, vote, wide)
                    rows += [dict(cap=n, method=method, seed=seed, K=k, vote_norm=vote,
                                  runner_up='wide' if wide else 'topK', vectors=int(m.sum()), **x) for x in r]
            print('balance', n, method, seed, k, flush=True)
        save(rows, 'balance', ['cap', 'method', 'seed', 'K', 'vote_norm', 'runner_up', 'vectors'])


def stage_cleaning(q, tab, E):
    idx = np.flatnonzero(tab['clip'].isin(rg.GALLERY_CLIPS))
    big = 10 ** 9
    full = src07m_mask(tab, E)
    man = pd.read_csv(GS / 'manifest_src07m.csv').set_index('path')
    step = man.dropped_step.reindex(tab.path).fillna('').to_numpy()
    raw = np.zeros(len(tab), bool)
    raw[idx] = True
    variants = [('all four steps', full), ('no step (raw)', raw),
                ('without dedup', clean_mask(tab, E, idx, dup_thr=2.0)),
                ('without outlier', clean_mask(tab, E, idx, outlier_thr=-2.0)),
                ('without cap', clean_mask(tab, E, idx, max_per_id=big)),
                ('without mislabel', full | (raw & (step == 'mislabel'))),
                ('dedup only', raw & (step != 'dedup'))]
    rows = []
    for name, m in variants:
        r, _ = evaluate(q, E[m], tab.label.to_numpy()[m])
        rows += [dict(gallery=name, vectors=int(m.sum()), **x) for x in r]
        print('cleaning', name, int(m.sum()), flush=True)
        save(rows, 'cleaning', ['gallery', 'vectors'])


def stage_camera(q, tab, E):
    cam = tab['clip'].str.split('__').str[0].to_numpy()
    gal_clip = tab['clip'].isin(rg.GALLERY_CLIPS).to_numpy()
    L = tab.label.to_numpy()
    full = src07m_mask(tab, E)
    full_counts = pd.Series(L[full]).value_counts().to_dict()
    idx = lambda m: np.flatnonzero(m)
    variants = [('all gallery clips (CAM_03+06+07)', 0, full),
                ('without CAM_07 (target of T07)', 0, clean_mask(tab, E, idx(gal_clip & (cam != 'CAM_07')))),
                ('without CAM_06 (target of T06)', 0, clean_mask(tab, E, idx(gal_clip & (cam != 'CAM_06')))),
                ('only CAM_07', 0, clean_mask(tab, E, idx(gal_clip & (cam == 'CAM_07')))),
                ('plus CAM_02 clip (target of T02)', 0, clean_mask(tab, E, idx(np.ones(len(tab), bool))))]
    for name, _, m in variants[1:4]:
        target = pd.Series(L[m]).value_counts().to_dict()
        for s in range(3):
            sub = np.zeros(len(tab), bool)
            sub[idx(full)[match_counts(L[full], target, s)]] = True
            variants.append((f'size-matched control of "{name}"', s, sub))
    counts, rows, bins = [], [], []
    for name, seed, m in variants:
        c = pd.Series(L[m]).value_counts()
        counts.append(dict(gallery=name, seed=seed, vectors=int(m.sum()), ids=len(c), min_per_id=int(c.min()),
                           median_per_id=float(c.median()), ids_of_full=len(full_counts)))
        for vote in ('candidate', 'k'):  # 'k' last: the face-size bins below use it
            r, a = evaluate(q, E[m], L[m], vote_norm=vote)
            rows += [dict(gallery=name, seed=seed, vectors=int(m.sum()), vote_norm=vote, **x) for x in r]
            if vote == 'candidate':
                a_cand = a
        meta = q.meta[q.meta.ident.isin(set(L[m]))].assign(
            bin=lambda d: pd.cut(d.width, WIDTH_BINS, right=False).astype(str))
        den = meta.groupby(['split', 'bin']).agg(faces=('ident', 'size'), students=('ident', 'nunique'))
        for vote, acc_faces in (('k', a), ('candidate', a_cand)):
            f = acc_faces[acc_faces.ident != ''].assign(
                bin=lambda d: pd.cut(d.width, WIDTH_BINS, right=False).astype(str))
            ok = f[f.label == f.ident].groupby(['split', 'bin']).size().rename('correct')
            bad = f[f.label != f.ident].groupby(['split', 'bin']).size().rename('wrong')
            t = den.join(ok).join(bad).fillna(0).reset_index()
            bins += t.assign(gallery=name, seed=seed, vote_norm=vote).to_dict('records')
        print('camera', name, seed, int(m.sum()), flush=True)
        pd.DataFrame(counts).to_csv(OUT / 'camera_galleries.csv', index=False)
        pd.DataFrame(bins).to_csv(OUT / 'camera_width_bins.csv', index=False)
        save(rows, 'camera', ['gallery', 'seed', 'vectors', 'vote_norm'])


def stage_sizes(q, tab, E):
    """T02 against T06 by face width, only students labelled in both, gallery_src07m."""
    full = src07m_mask(tab, E)
    L = tab.label.to_numpy()[full]
    _, a = evaluate(q, E[full], L, negatives=False)
    m = q.meta
    both = set(m.ident[m.split == 'T02']) & set(m.ident[m.split == 'T06']) & set(L)
    cut = lambda d: d[d.split.isin(['T02', 'T06']) & d.ident.isin(both)].assign(
        bin=lambda x: pd.cut(x.width, WIDTH_BINS, right=False).astype(str))
    a = cut(a)
    den = cut(m).groupby(['split', 'bin']).agg(faces=('ident', 'size'), students=('ident', 'nunique'))
    ok = a[a.label == a.ident].groupby(['split', 'bin']).size().rename('correct')
    t = den.join(ok).fillna(0).reset_index().assign(students_in_both=len(both))
    t.to_csv(OUT / 'sizes_same_students.csv', index=False)
    print(t.to_string(index=False), flush=True)


def stage_embedder(q, tab, E, neg_step=20):
    """Each model's own log vectors of the source faces of the gallery-clip crops."""
    idx = np.flatnonzero(tab['clip'].isin(rg.GALLERY_CLIPS))
    g = tab.iloc[idx].reset_index(drop=True)
    Ec, A = E[idx], D / 'logs' / SESSION
    parts = []
    for clip in rg.GALLERY_CLIPS:
        s = g[g['clip'] == clip]
        faces, X, _ = rp.load_log(A, clip)
        m = cb.match_rows(s[['path', 'frame']].reset_index(drop=True), Ec[s.index], faces, cg.unit(X), 0.7)
        m['clip'] = clip
        parts.append(m[faces.aligned.to_numpy()[m.row] == 1])
    mp = pd.concat(parts, ignore_index=True).merge(g[['path', 'label']], on='path')
    print(f'embedder: {len(mp)} of {len(g)} crops mapped to aligned log faces', flush=True)
    man = pd.read_csv(GS / 'manifest_src07m.csv').set_index('path')
    a_kept = man.kept.reindex(mp.path).to_numpy(bool)
    L = mp.label.to_numpy()
    tracks = cb.read_tracks()
    cb.OUT = OUT / 'grids'
    cb.OUT.mkdir(parents=True, exist_ok=True)
    neg_entries = [e for e in rp.read_entries(mapping=D / 'results/negative/mapping_base.csv')
                   if e['session'] != '2025-07-17 evening' and all(
                       (ROOT / cb.MODEL_ROOTS[x] / Path(e['log_dir']).name / f"{e['camera']}.npy").exists()
                       for x in 'AQED')]
    frozen = locked_points(D / 'results/baseline_calib_ungated')
    att, face, points = [], [], []
    for x in 'AQED':
        cb.VOTE = 'k' if x == 'A' else 'candidate'  # vote of each model's calibration (docs/baseline_thresholds.md)
        root = ROOT / cb.MODEL_ROOTS[x]
        V = np.empty((len(mp), 512), np.float32)
        for clip, gg in mp.groupby('clip'):
            V[gg.index] = cb.load_emb(root / SESSION / f'{clip}.npy')[gg.row.to_numpy()]
        neg = []
        for e in neg_entries:
            d = root / Path(e['log_dir']).name
            f = pd.read_csv(d / f"{e['camera']}.csv", usecols=['aligned'])
            rows = np.flatnonzero(f.aligned.to_numpy() == 1)[::neg_step]
            neg.append(np.asarray(np.load(d / f"{e['camera']}.npy", mmap_mode='r')[rows], np.float32))
        neg = cg.unit(np.concatenate(neg))
        pe, pm = [], []
        for e in rp.read_entries(mapping=GS / 'mapping_split.csv'):
            if e['session'] not in TESTS:
                continue
            f = pd.read_csv(root / SESSION / f"{e['camera']}.csv")
            k = f.aligned.to_numpy() == 1
            pe.append(cb.load_emb(root / SESSION / f"{e['camera']}.npy")[k])
            ident = {(r.camera, int(r.track_id)): r.identity for r in tracks.itertuples()}
            pm += [ident.get((e['camera'], int(t)), '') for t in f.track_id[k]]
        pe, pm = np.concatenate(pe), np.asarray(pm)

        def cleaned(vec):
            man_own = cg.clean(vec, L.tolist(), mp.path.tolist())[0]
            return man_own.set_index('path').kept.reindex(mp.path).to_numpy(bool)

        variants = [('ArcFace-cleaned crops', 0, a_kept), ('no selection (all crops)', 0, np.ones(len(L), bool)),
                    ('own-vector cleaning', 0, cleaned(V))]
        variants += [('random 1000 per student', s, cap_per_id(L, V, 1000, 'random', s)) for s in range(3)]
        for name, seed, m in variants:
            gal = rp.Gallery.from_arrays(V[m], L[m])
            key = dict(model=x, gallery=name, seed=seed, vectors=int(m.sum()))
            # threshold-free face-level identification on the test clips
            enrolled = np.isin(pm, list(set(L[m])))
            s, i = gal.index.search(np.ascontiguousarray(pe[enrolled]), 1)
            ns = gal.index.search(np.ascontiguousarray(neg), 1)[0][:, 0]
            correct = gal.labels[i[:, 0]].astype(str) == pm[enrolled]
            for fpir in (1e-2, 1e-3):
                thr, tpir = tpir_at_fpir(ns, s[:, 0], correct, fpir)
                face.append(dict(**key, fpir=fpir, thr=thr, tpir=tpir, genuine_faces=int(enrolled.sum()),
                                 negative_faces=len(neg), rank1=float(correct.mean())))
            # attendance: model's locked point and the point recalibrated on the calib clips for this gallery
            res = cb.calibrate_model(x, tracks, 'pilot', gal=gal, tag=f'{x}_{name.split()[0]}{seed}')
            recal = {r: res[r]['chosen'] for r in ('B0', 'B2')}
            for which, thr in (('locked', frozen[x]), ('recalibrated', recal)):
                if any(v is None for v in thr.values()):
                    continue
                t = cb.pilot_run(x, thr, gal=gal, splits=TESTS)
                att += t.assign(point_source=which, **key).to_dict('records')
            points.append(dict(**key, **{f'{r}_{k}': (recal[r] or {}).get(k) for r in ('B0', 'B2')
                                         for k in ('tau', 'delta', 'rho', 'recall')}))
            print('embedder', x, name, seed, flush=True)
            pd.DataFrame(att).to_csv(OUT / 'embedder_attendance.csv', index=False)
            pd.DataFrame(face).to_csv(OUT / 'embedder_face.csv', index=False)
            pd.DataFrame(points).to_csv(OUT / 'embedder_points.csv', index=False)
        # S5: one mean vector per student, top-1 threshold only
        for name, seed, m in variants[:3]:
            gal = rp.prototype_gallery(rp.Gallery.from_arrays(V[m], L[m]))
            res = cb.calibrate_model(x, tracks, 'pilot', gal=gal, tag=f'{x}_S5_{name.split()[0]}')
            thrs = [('recalibrated', res['B0']['chosen'])] + ([('locked', dict(tau=0.62))] if x == 'A' else [])
            for which, p in thrs:
                if p is None:
                    continue
                t = cb.pilot_run(x, dict(B0=p, B2=dict(tau=p['tau'], delta=0.0, rho=0.0)), gal=gal, splits=TESTS)
                att += t[t.point == 'B0'].assign(point='S5', point_source=which, model=x, gallery=name,
                                                  seed=seed, vectors=gal.index.ntotal).to_dict('records')
            pd.DataFrame(att).to_csv(OUT / 'embedder_attendance.csv', index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('stages', nargs='+', choices=['balance', 'cleaning', 'camera', 'sizes', 'embedder'])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    tab, E = load_crops()
    print(f'{len(tab)} crops of the gallery clips and {MATCH_CLIP}', flush=True)
    q = None
    if set(a.stages) - {'embedder'}:
        q = Queries(E, negatives=bool(set(a.stages) & {'balance', 'cleaning', 'camera'}))
        print(f'pilot faces {len(q.emb)}, negative candidates {len(q.neg)}', flush=True)
    for s in a.stages:
        globals()[f'stage_{s}'](q, tab, E)
    print('done', flush=True)


if __name__ == '__main__':
    main()
