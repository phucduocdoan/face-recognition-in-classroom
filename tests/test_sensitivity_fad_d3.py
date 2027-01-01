"""Gallery reduction and per-class / pooled tables of analysis/sensitivity_fad_d3.py, synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import sensitivity_fad_d3 as S  # noqa: E402
from analysis.replay import Gallery  # noqa: E402


def test_reduced_gallery_drops_only_the_ids_and_keeps_vectors():
    g = Gallery.from_arrays(np.random.default_rng(0).normal(size=(6, 8)), ['A', 'B', 'A', 'C', 'B', 'C'])
    small = S.reduced_gallery(g, {'B'})
    assert list(small.labels) == ['A', 'A', 'C', 'C']
    assert np.array_equal(small.index.reconstruct_n(0, 4), g.index.reconstruct_n(0, 6)[[0, 2, 3, 5]])


def test_tables_per_class_and_pooled_count_wrong_and_absent():
    rows = [dict(session=s, camera='ALL', rule='B4', n_min=3, vote_norm='candidate', level='session', gallery='full',
                 confirmed_ids=ids, ttc_by_id=';'.join(f'{i}@1' for i in ids.split(';')))
            for s, ids in (('X|a', 'X01;X02;X03'), ('Y|b', 'Y01'))]
    truth = pd.DataFrame([('X|a', 'X01', 1), ('X|a', 'X02', 1), ('X|a', 'X03', 0), ('Y|b', 'Y01', 1),
                          ('Y|b', 'Y02', 1)], columns=['session', 'identity', 'present'])
    audit = pd.DataFrame([('X|a', 'X02')], columns=['session', 'identity'])
    v, d = S.tables(pd.DataFrame(rows), truth, audit, rules=('B4n3vn',), n_boot=50)
    v = v.set_index('class')
    assert d is None and list(v.index) == ['X', 'Y', 'ALL']
    assert (v.loc['X', 'known_absent'], v.loc['X', 'wrong_identity'], v.loc['X', 'correct']) == (1, 1, 1)
    assert v.loc['ALL', 'present_pairs'] == 4 and v.loc['ALL', 'recall_id'] == 0.5
