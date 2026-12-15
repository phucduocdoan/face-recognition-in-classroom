"""Reviewer R1.2: B0-B4 under three gallery variants and two B2 calibration points (15/07 evening).

Galleries are built from the reconstructed sources (scripts/reconstruct_gallery.py; manifest_src07.csv has
every source crop with kept / dropped_step, emb_src07.npy + list_src07.txt the embeddings in manifest order):
  raw     every source crop, no cleaning
  steps13 crops that survived dedup, outlier and cap (only the mislabel step, step 4, not applied)
  clean   all four steps (= gallery_src07)
ID 37 is the same student as ID 30 (user-confirmed): the manifest (version src07m, cleaned with
--merge 37:30) already carries the merged labels, so nothing is excluded.
Points: (i) the frozen presets paper_b0..paper_b4; (ii) B2 at the pre-cleaning calibration point
(tau 0.74, delta 0.20, rho 0.4, notes/paper_notes.md section 4.5).
Per session (calib, T07, T06, T02): confirmations, and the identity check of
reconstruct_gallery.trace_confirmations: a confirmation is identity-correct when the track of the
earliest accepted face of that ID is labelled with that ID (track_labels.csv). For B3 (D_min) and B4 the
earliest accepted face is not strictly the one that confirmed; it is the best available proxy.
CPU only. Example: python scripts/r12_matrix.py [--out downloads/results/r12_matrix]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

VARIANTS = ('raw', 'steps13', 'clean')
SESSIONS = ('calib', 'T07', 'T06', 'T02')
OLD_B2 = dict(rule='B2', tau=0.74, delta=0.20, rho=0.4, top_k=200)


def variant_masks(manifest, exclude_ids=()):
    """{variant: boolean mask over manifest rows}. steps13 = not dropped by dedup/outlier/cap."""
    keep_id = ~manifest.label.astype(str).isin([str(x) for x in exclude_ids])
    s123 = ~manifest.dropped_step.isin(['dedup', 'outlier', 'cap'])
    return {'raw': keep_id.to_numpy(), 'steps13': (keep_id & s123).to_numpy(),
            'clean': (keep_id & manifest.kept).to_numpy()}


def build_galleries(manifest, E, paths, exclude_ids=()):
    """{variant: Gallery}; E rows are in the order of paths, manifest is matched by path."""
    from analysis.replay import Gallery
    pos = {p: i for i, p in enumerate(paths)}
    order = [pos[p] for p in manifest.path]
    X = np.asarray(E, dtype=np.float32)[order]
    out = {}
    for v, m in variant_masks(manifest, exclude_ids).items():
        out[v] = Gallery.from_arrays(X[m], manifest.label.astype(str)[m].tolist())
    return out


def points(presets):
    """[(name, rule, params)] : the five frozen presets, then B2 at the old calibration point."""
    pts = [(n, dict(p)) for n, p in presets.items() if n in ('paper_b0', 'paper_b1', 'paper_b2', 'paper_b3', 'paper_b4')]
    pts.append(('old_b2', dict(OLD_B2)))
    return pts


def run_matrix(galleries, mapping, tracks, pts, sessions=SESSIONS):
    """Long DataFrame: variant, point, rule, tau, delta, rho, session, gallery_size and the counts of
    reconstruct_gallery.trace_confirmations (confirmed, first_correct, first_wrong_id, ...)."""
    import reconstruct_gallery as rg
    from analysis.replay import param_points, read_entries, replay
    rows = []
    for v, gal in galleries.items():
        enrolled = set(gal.labels)
        pp = []
        for name, p in pts:  # one replay per gallery: the top-K search of each log is cached
            grid = {k: [x] for k, x in p.items() if k != 'rule'}
            pp += param_points([p['rule']], {**dict(d_min=[1.0], n_min=[1], min_gap=[0.0]), **grid})
        acc = []
        res_all = replay(gal, read_entries(mapping=mapping), pp, accepted_out=acc)
        acc_all = pd.concat(acc, ignore_index=True)
        if callable(tracks):  # read after the slow replay, so a late file does not hold up the search
            tracks = tracks()
        for name, p in pts:  # (rule, tau) identifies a point: taus differ within a rule
            res = res_all[(res_all.rule == p['rule']) & np.isclose(res_all.tau, p['tau'])]
            acc = acc_all[(acc_all.rule == p['rule']) & np.isclose(acc_all.tau, p['tau'])]
            _, summ = rg.trace_confirmations(res, acc, tracks, enrolled, rule=p['rule'])
            summ = summ.set_index('session')
            for s in sessions:
                r = summ.loc[s] if s in summ.index else None
                rows.append(dict(variant=v, point=name, rule=p['rule'], tau=p['tau'], delta=p['delta'],
                                 rho=p['rho'], session=s, gallery_vectors=len(gal.labels),
                                 gallery_ids=len(enrolled),
                                 **({} if r is None else {k: r[k] for k in (
                                     'confirmed', 'confirmed_present', 'confirmed_not_present', 'present',
                                     'first_correct', 'first_wrong_id', 'first_no_identity',
                                     'any_same_id', 'not_present_ids')})))
    return pd.DataFrame(rows)


def table(df, sessions=SESSIONS):
    """Markdown table: one row per variant x point, cells 'confirmed / identity-correct' per session
    and the total over the three test cases."""
    out = ['| Gallery | Point | rule | tau | delta | rho | ' + ' | '.join(sessions) + ' | T07+T06+T02 |',
           '|---|---|---|---|---|---|' + '---|' * (len(sessions) + 1)]
    for (v, name), g in df.groupby(['variant', 'point'], sort=False):
        g = g.set_index('session')
        cells = [f"{int(g.confirmed[s])} / {int(g.first_correct[s])}" for s in sessions]
        t = g.loc[[s for s in ('T07', 'T06', 'T02') if s in sessions]]
        cells.append(f"{int(t.confirmed.sum())} / {int(t.first_correct.sum())}")
        r = g.iloc[0]
        out.append(f"| {v} | {name} | {r.rule} | {r.tau} | {r.delta} | {r.rho} | " + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    src = ROOT / 'downloads/results/gallery_source'
    ap.add_argument('--src', default=str(src))
    ap.add_argument('--out', default=str(ROOT / 'downloads/results/r12_matrix'))
    ap.add_argument('--version', default='src07m')
    ap.add_argument('--tracks', default='track_labels_m.csv', help='in --src; merged labels, made by lane M1')
    a = ap.parse_args(argv)
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    from config.settings import PRESETS
    s = Path(a.src)
    man = pd.read_csv(s / f'manifest_{a.version}.csv', dtype={'label': str})
    paths = (s / f'list_{a.version}.txt').read_text().split('\n')
    paths = [p for p in paths if p]
    E = np.load(s / f'emb_{a.version}.npy')
    assert set(man.path) == set(paths), 'manifest and list file hold different crops'
    def tracks():
        import time
        for _ in range(360):  # wait up to 1 h for lane M1
            if (s / a.tracks).exists():
                time.sleep(5)
                break
            time.sleep(10)
        return pd.read_csv(s / a.tracks, dtype={'identity': str, 'top_label': str}, keep_default_na=False)
    gals = build_galleries(man, E, paths)
    for v, g in gals.items():
        print(v, len(g.labels), len(set(g.labels)), flush=True)
    df = run_matrix(gals, s / 'mapping_split.csv', tracks, points(PRESETS))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'matrix.csv', index=False)
    (out / 'table.md').write_text(table(df) + '\n')
    print(table(df), flush=True)


if __name__ == '__main__':
    main()
