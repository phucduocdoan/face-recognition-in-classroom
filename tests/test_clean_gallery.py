"""Tests for scripts/clean_gallery.py on synthetic embeddings."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import clean_gallery as cg  # noqa: E402


def make(n_id=3, per=60, noise=0.9, seed=0, dim=64):
    rng = np.random.default_rng(seed)
    cent = cg.unit(rng.standard_normal((n_id, dim)))
    embs, labels, paths = [], [], []
    for i in range(n_id):
        for j in range(per):
            embs.append(cent[i] + noise * rng.standard_normal(dim) / np.sqrt(dim))
            labels.append(f'id{i}')
            paths.append(f'id{i}/c{j:04d}.jpg')
    return cg.unit(np.array(embs)), labels, paths, cent


def run(embs, labels, paths, **kw):
    kw = dict(dup_thr=0.95, outlier_thr=0.0, mislabel_pct=0.0, **kw)
    return cg.clean(embs, labels, paths, **kw)


def test_dedup_drops_later_copy():
    e, l, p, _ = make()
    e = np.vstack([e, e[0:1]])
    p = p + ['id0/zz_copy.jpg']
    l = l + ['id0']
    man, counts, _ = run(e, l, p)
    row = man[man.path == 'id0/zz_copy.jpg'].iloc[0]
    assert not row.kept and row.dropped_step == 'dedup' and row.dup_of == 'id0/c0000.jpg'
    assert man[man.path == 'id0/c0000.jpg'].kept.iloc[0]


def test_outlier_dropped():
    e, l, p, cent = make()
    bad = cg.unit(np.random.default_rng(5).standard_normal(64))
    bad = cg.unit(bad - (bad @ cent[0]) * cent[0])  # orthogonal to centroid 0
    e = np.vstack([e, bad]); l = l + ['id0']; p = p + ['id0/bad.jpg']
    man, _, _ = cg.clean(e, l, p, dup_thr=0.99, outlier_thr=0.2, mislabel_pct=0.0, mislabel_abs=-1)
    assert man[man.path == 'id0/bad.jpg'].dropped_step.iloc[0] == 'outlier'


def test_cap_exact_and_order_invariant():
    e, l, p, _ = make(n_id=2, per=80)
    man, _, _ = cg.clean(e, l, p, dup_thr=1.1, outlier_thr=-1, max_per_id=30, mislabel_abs=-1,
                         mislabel_pct=0.0)
    assert (man.groupby('label').kept.sum() == 30).all()
    perm = np.random.default_rng(1).permutation(len(p))
    man2, _, _ = cg.clean(e[perm], [l[i] for i in perm], [p[i] for i in perm], dup_thr=1.1,
                          outlier_thr=-1, max_per_id=30, mislabel_abs=-1, mislabel_pct=0.0)
    pd.testing.assert_frame_equal(man, man2)


def test_mislabel_dropped_by_medoid():
    e, l, p, cent = make(noise=0.5)
    # crop of identity 1 filed under id0
    e = np.vstack([e, cg.unit(cent[1] + 0.1 * np.random.default_rng(2).standard_normal(64) / 8)])
    l = l + ['id0']; p = p + ['id0/wrong.jpg']
    man, _, _ = cg.clean(e, l, p, dup_thr=1.1, outlier_thr=-1, mislabel_abs=-1, mislabel_pct=0.0)
    row = man[man.path == 'id0/wrong.jpg'].iloc[0]
    assert row.dropped_step == 'mislabel' and row.best_other_label == 'id1'
    assert man.kept.sum() == len(p) - 1


def test_percentile_floor():
    e, l, p, _ = make(n_id=1, per=100)
    man, _, _ = cg.clean(e, l, p, dup_thr=1.1, outlier_thr=-1, mislabel_abs=0.99, mislabel_pct=2.0)
    # threshold = min(0.99, p2): about 2% dropped, by the percentile rule
    assert 1 <= (~man.kept).sum() <= 3


def test_counts_consistent():
    e, l, p, _ = make()
    man, counts, per_id = cg.clean(e, l, p, dup_thr=0.9, outlier_thr=0.2, max_per_id=40)
    assert counts.iloc[0].remaining == len(p)
    assert counts.iloc[-1].remaining == man.kept.sum()
    assert counts.dropped.sum() == (~man.kept).sum()
    assert (per_id.input - per_id[cg.STEPS].sum(axis=1) == per_id.kept).all()


def test_cli_manifest_and_symlinks(tmp_path):
    e, l, p, _ = make(n_id=2, per=20)
    gal = tmp_path / 'gal'
    for rel in p:
        (gal / rel).parent.mkdir(parents=True, exist_ok=True)
        (gal / rel).write_bytes(b'x')
    np.save(tmp_path / 'e.npy', e)
    (tmp_path / 'list.txt').write_text('\n'.join(p) + '\n')
    outs = []
    for k in range(2):
        out = tmp_path / f'out{k}'
        cg.main(['--gallery_dir', str(gal), '--embeddings', str(tmp_path / 'e.npy'), '--list',
                 str(tmp_path / 'list.txt'), '--out_dir', str(out), '--symlink', '--version', 'v9',
                 '--dup_thr', '0.9'])
        outs.append(out)
    m = pd.read_csv(outs[0] / 'manifest_v9.csv')
    assert list(m.columns) == cg.MANIFEST_COLS
    assert (outs[0] / 'manifest_v9.csv').read_bytes() == (outs[1] / 'manifest_v9.csv').read_bytes()
    links = list((outs[0] / 'kept_v9').glob('*/*'))
    assert len(links) == m.kept.sum() and all(x.is_symlink() for x in links)
    assert all((gal / rel).exists() for rel in p)  # sources untouched
    assert (outs[0] / 'step_counts_v9.csv').exists() and (outs[0] / 'params_v9.json').exists()
