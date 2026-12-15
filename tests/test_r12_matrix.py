"""Synthetic test of scripts/r12_matrix.py (no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import r12_matrix as rm  # noqa: E402

from analysis.logio import random_identities, write_fake_log  # noqa: E402
from config.settings import PRESETS  # noqa: E402


def test_variant_masks():
    m = pd.DataFrame(dict(label=['1', '37', '1', '2', '2'], kept=[True, True, False, False, False],
                          dropped_step=[None, None, 'dedup', 'mislabel', 'cap']))
    v = rm.variant_masks(m)
    assert v['raw'].tolist() == [True, True, True, True, True]  # nothing excluded by default
    assert v['steps13'].tolist() == [True, True, False, True, False]
    assert v['clean'].tolist() == [True, True, False, False, False]
    assert rm.variant_masks(m, ['37'])['raw'].tolist() == [True, False, True, True, True]


def test_matrix_end_to_end(tmp_path):
    ids = random_identities(3, seed=1)
    logs = tmp_path / 'logs'
    write_fake_log(logs, 'T1', ids, n_tracks=6, faces_per_track=30, noise=0.5, seed=3)
    pd.DataFrame(dict(log_dir=[str(logs)], camera=['T1'], session=['T07'], offset_sec=[0.0],
                      negative=[False])).to_csv(tmp_path / 'map.csv', index=False)
    rng = np.random.default_rng(0)
    labs = ['10', '11', '12', '37'] * 30
    E = np.stack([ids[['10', '11', '12', '37'].index(l) % 3] + 0.05 * rng.standard_normal(512) for l in labs])
    paths = [f'{l}/{i}.jpg' for i, l in enumerate(labs)]
    man = pd.DataFrame(dict(path=paths, label=labs, kept=[i % 3 == 0 for i in range(120)],
                            dropped_step=[None if i % 3 == 0 else ('dedup' if i % 3 == 1 else 'mislabel')
                                          for i in range(120)]))
    gals = rm.build_galleries(man, E, paths)
    assert [len(gals[v].labels) for v in rm.VARIANTS] == [120, 80, 40] and '37' in set(gals['raw'].labels)
    tracks = pd.DataFrame(dict(camera=['T1'], track_id=[0], identity=['10']))
    import reconstruct_gallery as rg
    rg.SPLIT_OF['T1'] = 'T07'
    try:
        pts = rm.points(PRESETS)
        assert [n for n, _ in pts] == ['paper_b0', 'paper_b1', 'paper_b2', 'paper_b3', 'paper_b4', 'old_b2']
        df = rm.run_matrix(gals, tmp_path / 'map.csv', tracks, pts, sessions=('T07',))
    finally:
        rg.SPLIT_OF.pop('T1')
    assert len(df) == 3 * 6 and {'confirmed', 'first_correct'} <= set(df.columns)
    assert rm.table(df, sessions=('T07',)).count('\n') == 2 + 3 * 6 - 1
