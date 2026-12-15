"""Synthetic tests of scripts/calibrate_baselines.py (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import calibrate_baselines as cb  # noqa: E402

from analysis.logio import random_identities  # noqa: E402
from analysis.replay import Gallery  # noqa: E402


def noisy(v, n, rng, s=0.05):
    x = v + s * rng.standard_normal((n, v.shape[0])) / np.sqrt(v.shape[0])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_grids():
    assert len(cb.PAPER_GRID['tau']) == 26 and cb.PAPER_GRID['tau'][0] == 0.30 and cb.PAPER_GRID['tau'][-1] == 0.80
    assert cb.PAPER_GRID['delta'][-1] == 0.20 and len(cb.PAPER_GRID['delta']) == 11
    assert cb.PAPER_GRID['rho'] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert set(cb.PAPER_GRID['tau']) <= set(cb.EXT_GRID['tau'])


def test_match_rows_greedy_one_to_one():
    faces = pd.DataFrame(dict(frame=[5, 5, 9]))
    X = np.eye(3, 4, dtype=np.float32)  # rows 0,1,2 = e0,e1,e2
    crops = pd.DataFrame(dict(path=['a', 'b', 'c'], frame=[5, 5, 7]))
    E = np.array([[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    m = cb.match_rows(crops, E, faces, X, thr=0.05)
    got = dict(zip(m.path, m.row))
    assert got == {'a': 0, 'b': 1}  # b cannot take row 0 again; c's frame is not in the log


def test_select_objective_and_ties():
    df = pd.DataFrame(dict(tau=[0.5, 0.6, 0.7, 0.8], delta=0.0, rho=0.0, recall=[1.0, 1.0, 1.0, 0.5],
                           median_ttc=[3.0, 2.0, 2.0, 1.0], fa_total=[0, 0, 0, 0]))
    best, n, tied = cb.select(df)
    assert best.tau == 0.7 and n == 2  # tie on (recall, time) goes to the highest tau
    df.loc[2, 'fa_total'] = 1  # an unsafe point never wins
    assert cb.select(df)[0].tau == 0.6
    df['fa_total'] = 1
    assert cb.select(df)[0] is None


def test_on_edge_and_better():
    r = pd.Series(dict(tau=0.30, delta=0.20, rho=0.8))
    assert cb.on_edge(r, 'B2') == ['tau_low', 'delta_high'] and cb.on_edge(r, 'B0') == ['tau_low']
    a, b = pd.Series(dict(recall=1.0, median_ttc=2.0)), pd.Series(dict(recall=1.0, median_ttc=3.0))
    assert cb.better(a, b) and not cb.better(b, a)
    assert cb.better(pd.Series(dict(recall=1.0, median_ttc=9.0)), pd.Series(dict(recall=0.9, median_ttc=1.0)))


def test_checks_absent_loo_other():
    rng = np.random.default_rng(0)
    ids = random_identities(3, seed=1)
    gal = Gallery.from_arrays(np.concatenate([noisy(ids[i], 30, rng) for i in range(3)]),
                              [str(i) for i in range(3) for _ in range(30)])
    emb = np.concatenate([noisy(ids[i], 10, rng) for i in range(3)] + [noisy(ids[0], 5, rng)])
    ident = np.array([str(i) for i in range(3) for _ in range(10)] + [''] * 5, dtype=object)
    cd = dict(emb=emb, time=np.arange(len(emb), dtype=float), track=np.arange(len(emb)), ident=ident)
    clean = cb.Checks(gal, cd, ['0', '1', '2'], others=[noisy(ids[1], 4, rng)])
    m = clean.metrics(0.5, 0.0, 0.0)
    assert m['confirmed'] == 3 and m['recall'] == 1.0 and m['id_correct'] == 3
    # identity 0 on an unlabelled track is not a probe (it may really be 0), so no absent failure
    assert m['fa_absent'] == 0 and m['fa_loo'] == 0 and m['fa_other'] == 1 and m['fa_total'] == 1
    # the same faces on a track labelled with another identity are a wrong confirmation of 0 (absent check)
    cd2 = dict(cd, ident=np.array([str(i) for i in range(3) for _ in range(10)] + ['1'] * 5, dtype=object))
    assert cb.Checks(gal, cd2, ['0', '1', '2']).metrics(0.5, 0.0, 0.0)['fa_absent'] == 1
    assert clean.metrics(1.01, 0.0, 0.0)['confirmed'] == 0  # tau above every cosine: nothing accepted
    # an impossible vote threshold accepts nothing even with tau 0
    assert clean.metrics(0.0, 0.0, 1.5)['confirmed'] == 0


def test_run_grid_b0_has_no_delta_rho():
    rng = np.random.default_rng(1)
    ids = random_identities(2, seed=2)
    gal = Gallery.from_arrays(np.concatenate([noisy(ids[i], 20, rng) for i in range(2)]), ['0'] * 20 + ['1'] * 20)
    emb = np.concatenate([noisy(ids[i], 6, rng) for i in range(2)])
    cd = dict(emb=emb, time=np.arange(12, dtype=float), track=np.arange(12),
              ident=np.array(['0'] * 6 + ['1'] * 6, dtype=object))
    chk = cb.Checks(gal, cd, ['0', '1'])
    g = dict(tau=[0.3, 1.01], delta=[0.0, 0.2], rho=[0.0, 1.0])
    b0, b2 = cb.run_grid(chk, 'B0', g), cb.run_grid(chk, 'B2', g)
    assert len(b0) == 2 and (b0.delta == 0).all() and len(b2) == 8
    assert b0.recall.tolist() == [1.0, 0.0]


def test_pilot_points():
    pts = cb.pilot_points(dict(B0=dict(tau=0.5), B2=dict(tau=0.3, delta=0.1, rho=0.6)))
    d = {n: (r, p) for n, r, p in pts}
    assert d['B0'][1]['tau'] == 0.5 and d['B0'][1]['delta'] == 0.0
    assert d['B4 n3'][1]['n_min'] == 3 and d['B4 n3'][1]['rho'] == 0.6
    assert d['FAD h3 tau_B2'][1]['tau'] == 0.3 and d['FAD h3 tau_B0'][1]['tau'] == 0.5 and d['FAD h3 tau_B2'][1]['hits'] == 3
