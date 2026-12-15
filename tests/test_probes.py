"""analysis/probes.py on a tiny hand-made world."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import probes as P  # noqa: E402

LABELS = {('t1', 'c1', 1): ('', 'X01'), ('t1', 'c1', 2): ('', 'X02'), ('t1', 'c1', 3): ('', 'X90'),
          ('t1', 'c1', 4): ('not_student', ''), ('t1', 'c1', 5): ('unsure', '')}
ROSTER = {'X01', 'X02', 'X03'}
# rows 0-3 track 1, row 4 track 1 unaligned, 5-6 track 2, 7-8 track 3, 9 track 4, 10 track 5
LOG = pd.DataFrame(dict(track_id=[1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5], aligned=[1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]))
MAPPING = pd.DataFrame(dict(log_dir=['d/t1'] * 2, camera=['c1'] * 2, session=['X|t1', 'X|t1|S1'], offset_sec=0.0))


def acc(rule, **extra):
    rows = [(0, 1.0, 'X01'), (1, 2.0, 'X01'), (2, 3.0, 'X01'), (3, 4.0, 'X02'), (7, 0.5, 'X01')]
    base = dict(camera='c1', rule=rule, tau=0.62, delta=0.2, rho=0.8, top_k=200, hits=np.nan, **extra)
    d = pd.DataFrame([dict(session='X|t1', row=r, time=t, label=l, track_id=int(LOG.track_id[r]), **base)
                      for r, t, l in rows])
    return pd.concat([d, d.assign(session='X|t1|S1')], ignore_index=True)  # the camera-level copy is ignored


def read_faces(d, c):
    return LOG


def test_universe_keeps_aligned_labelled_session_level_faces():
    u = P.universe(MAPPING, LABELS, ROSTER, read_faces)
    assert set(u.session) == {'X|t1'} and 4 not in set(u.row) and 10 not in set(u.row)
    assert (u.kind == 'enrolled').sum() == 6 and (u.kind == 'non_enrolled').sum() == 3
    assert set(u[u.kind == 'non_enrolled'].unit) == {'X90', 't1/c1/4'}


def test_face_rates():
    u = P.universe(MAPPING, LABELS, ROSTER, read_faces)
    r = {x['metric']: x for x in P.face_rates(u, acc('B2'), 200)}
    assert np.isclose(r['TPIR']['estimate'], 3 / 6) and np.isclose(r['Wrong']['estimate'], 1 / 6)
    assert np.isclose(r['FRIR']['estimate'], 2 / 6) and np.isclose(r['FPIR']['estimate'], 1 / 3)
    assert r['TPIR']['n_units'] == 2 and r['FPIR']['n_units'] == 2 and r['TPIR']['n_faces'] == 6
    assert r['TPIR']['lo'] <= 0.5 <= r['TPIR']['hi']
    t = sum(r[m]['estimate'] for m in ('TPIR', 'Wrong', 'FRIR'))
    assert np.isclose(t, 1)


def test_probes_b2_first_face_is_the_strangers():
    u = P.universe(MAPPING, LABELS, ROSTER, read_faces)
    a = acc('B2')
    p = {x['metric']: x for x in P.nonenrolled_probes(u, a, P.traced_faces(a), 200)}
    # X90's face is accepted (label X01) and is the earliest accepted face of X01: it caused the confirmation
    assert p['share_accepted']['estimate'] == 0.5 and p['share_confirmed']['estimate'] == 0.5
    assert p['share_confirmed']['n_units_hit'] == 1


def test_probes_b4_needs_a_confirmation():
    u = P.universe(MAPPING, LABELS, ROSTER, read_faces)
    a = acc('B4', n_min=3, min_gap=0.0)
    rep = pd.DataFrame(dict(session=['X|t1'], camera='ALL', ttc_by_id=['X01@3.00']))
    p = {x['metric']: x for x in P.nonenrolled_probes(u, a, P.traced_faces(a, rep), 200)}
    assert p['share_confirmed']['estimate'] == 0.5  # accepted faces of X01 up to 3 s include the stranger's
    none = pd.DataFrame(dict(session=['X|t1'], camera='ALL', ttc_by_id=['']))
    p = {x['metric']: x for x in P.nonenrolled_probes(u, a, P.traced_faces(a, none), 200)}
    assert p['share_accepted']['estimate'] == 0.5 and p['share_confirmed']['estimate'] == 0.0


def test_run_groups_variants():
    both = pd.concat([acc('B2'), acc('B4', n_min=3, min_gap=0.0)], ignore_index=True).assign(**{'class': 'X'})
    rep = pd.DataFrame(dict(session=['X|t1', 'X|t1'], camera='ALL', rule=['B2', 'B4'], tau=0.62, delta=0.2,
                            rho=0.8, top_k=200, n_min=[np.nan, 3], min_gap=[np.nan, 0.0],
                            ttc_by_id=['X01@0.50', 'X01@3.00'], **{'class': 'X'}))
    fr, pr = P.run(both, rep, LABELS, ROSTER, MAPPING, 50, read_faces)
    assert set(fr.rule) == {'B2', 'B4'} and len(fr) == 16 and len(pr) == 8  # per class X and pooled ALL
    assert len(fr[fr['class'] == 'X']) == 8 and len(pr[pr['class'] == 'X']) == 4
    assert (pr[pr.metric == 'share_confirmed'].estimate == 0.5).all()


def test_boot_ratio_constant_units():
    u = pd.DataFrame(dict(n=[2, 2, 2], k=[1, 1, 1]))
    e, lo, hi = P.boot_ratio(u, ['k'], 'n', 100)['k']
    assert e == lo == hi == 0.5
    assert np.isnan(P.boot_ratio(u.iloc[:0], ['k'], 'n', 10)['k'][0])


# FAD sampled frames: log with a frame every 0.2 s, aligned faces only at some of them
TLOG = pd.DataFrame(dict(track_id=[1] * 12, aligned=[1] * 12, time_sec=[0.2 * i for i in range(12)]))
TLABELS = {('t1', 'c1', 1): ('', 'X01')}


def _fad_acc(rows, interval):
    base = dict(camera='c1', rule='FAD', tau=0.62, top_k=200, hits=3, sample_interval=interval, track_id=1)
    d = pd.DataFrame([dict(session='X|t1', row=r, time=0.2 * r, label='X01', **base) for r in rows])
    return d


def test_fad_denominator_is_the_sampled_frames_only():
    # interval 1 s: instants 0, 1, 2 -> frames at 0, 1.0, 2.0 (rows 0, 5, 10) with a 0.2 s recognition interval
    u = P.universe(MAPPING, TLABELS, ROSTER, lambda d, c: TLOG, intervals=[1.0, 0.0][:1],
                   read_interval=lambda d, c: 0.2)
    col = P.sample_col(1.0)
    assert list(u[u[col]].row) == [0, 5, 10] and len(u) == 12
    rep = pd.DataFrame(dict(session=['X|t1'], camera='ALL', rule='FAD', tau=0.62, top_k=200, hits=3,
                            sample_interval=1.0, ttc_by_id=[''], **{'class': 'X'}))
    acc1 = _fad_acc([0, 5, 10], 1.0).assign(**{'class': 'X'})
    fr, _ = P.run(acc1, rep, TLABELS, ROSTER, MAPPING, 20, lambda d, c: TLOG, read_interval=lambda d, c: 0.2)
    r = fr[(fr['class'] == 'X')].set_index('metric')
    assert r.loc['TPIR', 'n_faces'] == 3 and r.loc['TPIR', 'estimate'] == 1.0  # not 3 / 12
    # sample interval 0 keeps every face
    acc0 = _fad_acc([0, 5, 10], 0.0).assign(**{'class': 'X'})
    fr0, _ = P.run(acc0, rep.assign(sample_interval=0.0), TLABELS, ROSTER, MAPPING, 20, lambda d, c: TLOG)
    r0 = fr0[fr0['class'] == 'X'].set_index('metric')
    assert r0.loc['TPIR', 'n_faces'] == 12 and np.isclose(r0.loc['TPIR', 'estimate'], 3 / 12)


def test_variants_without_accepted_faces_stay_and_classes_are_pooled():
    labels = {**LABELS, ('u1', 'c1', 1): ('', 'Y01')}
    mapping = pd.concat([MAPPING, MAPPING.assign(log_dir='d/u1', session=['Y|u1', 'Y|u1|S1'])], ignore_index=True)
    roster = ROSTER | {'Y01'}
    b2x = acc('B2').assign(**{'class': 'X'})
    rep = pd.DataFrame([dict(session=s, camera='ALL', rule='B2', tau=t, delta=0.2, rho=0.8, top_k=200,
                             ttc_by_id='', **{'class': c})
                        for c, s in (('X', 'X|t1'), ('Y', 'Y|u1')) for t in (0.62, 0.99)])
    accepted = b2x.assign(tau=0.62)  # tau 0.99 and class Y accept nothing at all
    fr, pr = P.run(accepted, rep, labels, roster, mapping, 30, read_faces)
    z = fr[(fr.tau == 0.99) & (fr['class'] == 'X')].set_index('metric')
    assert len(z) == 4 and z.loc['TPIR', 'estimate'] == 0 and z.loc['FRIR', 'estimate'] == 1 and z.loc['FPIR', 'estimate'] == 0
    assert set(fr['class']) == {'X', 'Y', 'ALL'} and set(pr['class']) == {'X', 'Y', 'ALL'}
    y = fr[(fr['class'] == 'Y') & (fr.tau == 0.62)].set_index('metric')
    assert y.loc['TPIR', 'estimate'] == 0 and y.loc['TPIR', 'n_faces'] == 4  # Y01 has 4 aligned faces, none accepted
    p = fr[(fr['class'] == 'ALL') & (fr.tau == 0.62)].set_index('metric')
    assert p.loc['TPIR', 'n_faces'] == 6 + 4 and np.isclose(p.loc['TPIR', 'estimate'], 3 / 10)
    assert len(fr[fr['class'] == 'ALL']) == 8 and len(pr[pr['class'] == 'ALL']) == 4  # two variants x metrics


def test_keyed_rows_match_a_scan_and_none_stays_none():
    df = pd.DataFrame(dict(rule=['B2', 'B4', 'B4', 'FAD'], n_min=[np.nan, 3, 3.0, np.nan], tau=[0.62, 0.62, 0.7, 0.62]))
    cols = ['rule', 'n_min', 'tau']
    k = P.Keyed(df, P.norm_columns(df, cols), cols)
    assert P.norm_columns(df, ['n_min'])['n_min'].tolist() == [None, 3.0, 3.0, None]  # NaN -> None, 3 == 3.0
    assert list(k.rows(dict(rule='B4', n_min=3, tau=0.62)).index) == [1]
    assert list(k.rows(dict(rule='B2', n_min=float('nan'), tau=0.62)).index) == [0]
    assert len(k.rows(dict(rule='B2', n_min=3, tau=0.62))) == 0
