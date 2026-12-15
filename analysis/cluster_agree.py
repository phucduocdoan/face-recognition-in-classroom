"""Agreement between two clusterings of the same good tracks (protocol section 5.2).

Each side is a labels root with <class>/clusters.csv as written by analysis.track_cluster
(log_dir, camera, track_id, n_faces, width, cluster), e.g. A = downloads/labels (ArcFace) and
B = downloads/labels_E (another embedder, same cosine cut 0.5). Tracks are matched by
(log_dir, camera, track_id).

Per class (tracks in both clusterings only, for the agreement numbers):
  adjusted Rand index, share of track pairs on which the two clusterings agree (same / different
  cluster in both), cluster counts.
Per track: partners_a / partners_b = the other tracks in its cluster; jaccard = |A and B| /
|A or B| of the two partner sets (1 when both are empty); partner_differs = the two partner sets
are not identical. Tracks present in only one clustering (a good-track filter or a failed
re-embedding differs) are listed with partner_differs = true and in_a / in_b flags.
Review priority = partner_differs, lowest jaccard first.

Writes <out>/cluster_agree_summary.csv and <out>/<class>_tracks.csv (priority tracks only, sorted),
and prints the summary.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['log_dir', 'camera', 'track_id']


def read_clusters(root, cls):
    df = pd.read_csv(Path(root) / cls / 'clusters.csv')
    return df.drop_duplicates(KEY).set_index(KEY)['cluster'].astype(str)


def adjusted_rand(a, b):
    """Adjusted Rand index of two label sequences (1 when n < 2 or both are trivial)."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n < 2:
        return 1.0
    ct = pd.crosstab(a, b).to_numpy().astype(float)
    c2 = lambda x: x * (x - 1) / 2  # noqa: E731
    sum_ij, sum_a, sum_b = c2(ct).sum(), c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum()
    expected = sum_a * sum_b / c2(n)
    maxi = (sum_a + sum_b) / 2
    return 1.0 if maxi == expected else float((sum_ij - expected) / (maxi - expected))


def pair_agreement(a, b):
    """Share of unordered track pairs that are together in both or apart in both."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n < 2:
        return 1.0
    same_a = a[:, None] == a[None, :]
    same_b = b[:, None] == b[None, :]
    iu = np.triu_indices(n, 1)
    return float((same_a == same_b)[iu].mean())


def partners(lab):
    """{key: set of other keys in the same cluster}."""
    groups = {}
    for k, c in lab.items():
        groups.setdefault(c, []).append(k)
    return {k: set(g) - {k} for g in groups.values() for k in g}


def agree(a, b):
    """a, b: Series (key -> cluster). Returns (summary dict, per-track DataFrame)."""
    both = a.index.intersection(b.index)
    a2, b2 = a.loc[both], b.loc[both]
    pa, pb = partners(a2), partners(b2)
    rows = []
    for k in sorted(both):
        u, v = pa[k], pb[k]
        j = len(u & v) / len(u | v) if (u | v) else 1.0
        rows.append(dict(zip(KEY, k), cluster_a=a2[k], cluster_b=b2[k], in_a=True, in_b=True,
                         partners_a=len(u), partners_b=len(v), jaccard=round(j, 4),
                         partner_differs=u != v))
    for k in sorted(set(a.index) - set(b.index)):
        rows.append(dict(zip(KEY, k), cluster_a=a[k], cluster_b='', in_a=True, in_b=False,
                         partners_a=np.nan, partners_b=np.nan, jaccard=np.nan,
                         partner_differs=True))
    for k in sorted(set(b.index) - set(a.index)):
        rows.append(dict(zip(KEY, k), cluster_a='', cluster_b=b[k], in_a=False, in_b=True,
                         partners_a=np.nan, partners_b=np.nan, jaccard=np.nan,
                         partner_differs=True))
    tr = pd.DataFrame(rows, columns=[*KEY, 'cluster_a', 'cluster_b', 'in_a', 'in_b', 'partners_a',
                                     'partners_b', 'jaccard', 'partner_differs'])
    summ = dict(tracks_a=len(a), tracks_b=len(b), tracks_both=len(both),
                only_a=len(a) - len(both), only_b=len(b) - len(both),
                clusters_a=int(a2.nunique()), clusters_b=int(b2.nunique()),
                ari=round(adjusted_rand(a2.to_numpy(), b2.to_numpy()), 4),
                pair_agreement=round(pair_agreement(a2.to_numpy(), b2.to_numpy()), 4),
                tracks_partner_differs=int(tr.partner_differs.sum()))
    return summ, tr


def priority(tr):
    """Tracks to review first: partner set differs, lowest jaccard first (one-sided tracks first)."""
    p = tr[tr.partner_differs].copy()
    return p.sort_values(['jaccard', *KEY], na_position='first').reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--a', required=True, help='labels root of clustering A (ArcFace)')
    ap.add_argument('--b', required=True, help='labels root of clustering B (other embedder)')
    ap.add_argument('--classes', nargs='+', required=True)
    ap.add_argument('--out', default='downloads/cluster_agree')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cls in a.classes:
        summ, tr = agree(read_clusters(a.a, cls), read_clusters(a.b, cls))
        priority(tr).to_csv(out / f'{cls}_tracks.csv', index=False)
        rows.append(dict(cls=cls, **summ))
    s = pd.DataFrame(rows)
    s.to_csv(out / 'cluster_agree_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(s.to_string(index=False))
    print('->', out)


if __name__ == '__main__':
    main()
