import pandas as pd
import pytest

from analysis import cluster_agree as C


def series(d):
    idx = pd.MultiIndex.from_tuples([('s', 'cam', t) for t in d], names=C.KEY)
    return pd.Series(list(d.values()), index=idx)


def test_identical_clusterings_agree():
    a = series({1: 'a', 2: 'a', 3: 'b', 4: 'b', 5: 'c'})
    b = series({1: 'x', 2: 'x', 3: 'y', 4: 'y', 5: 'z'})  # same partition, other names
    s, tr = C.agree(a, b)
    assert s['ari'] == 1.0 and s['pair_agreement'] == 1.0 and s['tracks_partner_differs'] == 0
    assert C.priority(tr).empty


def test_split_and_one_sided_tracks():
    a = series({1: 'a', 2: 'a', 3: 'a', 4: 'b', 5: 'b', 9: 'c'})
    b = series({1: 'x', 2: 'x', 3: 'y', 4: 'z', 5: 'z', 8: 'q'})  # track 3 leaves 1 and 2
    s, tr = C.agree(a, b)
    assert (s['tracks_both'], s['only_a'], s['only_b']) == (5, 1, 1)
    assert s['tracks_partner_differs'] == 5  # tracks 1, 2, 3 and the two one-sided tracks
    p = C.priority(tr).set_index('track_id')
    assert set(p.index) == {1, 2, 3, 8, 9}
    assert p.loc[3, 'jaccard'] == 0.0 and p.loc[1, 'jaccard'] == pytest.approx(1 / 2)
    assert not p.loc[9, 'in_b'] and not p.loc[8, 'in_a']
    assert 0 < s['ari'] < 1 and s['pair_agreement'] == pytest.approx(8 / 10)


def test_adjusted_rand_known_values():
    assert C.adjusted_rand([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(-0.5)
    assert C.adjusted_rand([0, 0, 0], [0, 0, 0]) == 1.0
    assert C.adjusted_rand([0], [1]) == 1.0


def test_cli(tmp_path):
    for root, labs in (('A', ['c0', 'c0', 'c1']), ('B', ['c0', 'c1', 'c1'])):
        (tmp_path / root / 'X').mkdir(parents=True)
        pd.DataFrame(dict(log_dir='s', camera='cam', track_id=[1, 2, 3], n_faces=10, width=50.0,
                          cluster=labs)).to_csv(tmp_path / root / 'X' / 'clusters.csv', index=False)
    C.main(['--a', str(tmp_path / 'A'), '--b', str(tmp_path / 'B'), '--classes', 'X',
            '--out', str(tmp_path / 'o')])
    assert pd.read_csv(tmp_path / 'o' / 'cluster_agree_summary.csv').tracks_partner_differs[0] == 3
    assert len(pd.read_csv(tmp_path / 'o' / 'X_tracks.csv')) == 3
