import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import pilot_gallery as pg  # noqa: E402


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_cap_per_id_balances_both_methods():
    E = unit(np.random.default_rng(0).standard_normal((30, 8)).astype(np.float32))
    lab = np.array(['1'] * 20 + ['2'] * 6 + ['3'] * 4)
    for method in ('fps', 'random'):
        m = pg.cap_per_id(lab, E, 5, method)
        assert [int(m[lab == l].sum()) for l in '123'] == [5, 5, 4]


def test_match_counts():
    lab = np.array(['1'] * 10 + ['2'] * 10)
    m = pg.match_counts(lab, {'1': 3, '2': 7}, seed=1)
    assert (m[lab == '1'].sum(), m[lab == '2'].sum()) == (3, 7)


def test_wide_second_skips_the_candidate_only():
    G = unit(np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]], np.float32))
    lab = np.array(['a', 'a', 'b', 'c'])
    q = unit(np.array([[1, 0.5, 0.2]], np.float32))
    got = pg.wide_second(G, lab, q, np.array(['a']))
    assert np.isclose(got[0], (q @ G[2])[0])
    assert pg.wide_second(G[:2], lab[:2], q, np.array(['a']))[0] == -1.0


def test_tpir_at_fpir():
    neg = np.arange(1000) / 1000.0
    thr, tpir = pg.tpir_at_fpir(neg, np.array([0.995, 0.5, 0.999]), np.array([True, True, False]), 0.01)
    assert (neg >= thr).mean() <= 0.01
    assert np.isclose(tpir, 1 / 3)


def test_locked_points_read_the_given_directory(tmp_path):
    for i, x in enumerate('QED'):
        (tmp_path / f'thresholds_{x}.txt').write_text(f'# c: x\ntau: 0.{i + 1}\ndelta: 0.2\nrho: 0.8\ntau_b0: 0.9\n')
    out = pg.locked_points(tmp_path)
    assert out['E'] == dict(B0=dict(tau=0.9), B2=dict(tau=0.2, delta=0.2, rho=0.8))
    assert out['A']['B2']['tau'] == pg.TAU
