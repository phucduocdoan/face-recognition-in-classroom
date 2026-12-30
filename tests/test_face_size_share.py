import pandas as pd

from analysis.face_size_share import add_labels, shares
from analysis.quality import add_size_columns


def test_shares_by_population():
    f = pd.DataFrame({
        'log': ['a'] * 4, 'split': ['T07', 'T07', 'T06', 'calib'], 'track_id': [1, 1, 2, 3],
        'aligned': [1, 0, 1, 1], 'x1': [0] * 4, 'y1': [0] * 4,
        'x2': [20, 20, 40, 20], 'y2': [31, 32, 50, 10], 'W': [1920.0] * 4, 'H': [1080.0] * 4,
    })
    tracks = pd.DataFrame({'camera': ['a', 'a'], 'track_id': [1, 2], 'identity': [5.0, None]})
    r = shares(add_labels(add_size_columns(f), tracks)).set_index(['scope', 'rows', 'population', 'size'])
    row = r.loc[('tests', 'logged', 'all', 'h_px')]
    assert (row['n_below'], row['n_total']) == (1, 3)  # 32 px itself is not below 32
    assert r.loc[('tests', 'aligned', 'labelled', 'h_px'), 'n_total'] == 1
    assert r.loc[('calib+tests', 'logged', 'unlabelled', 'sqrt_px'), 'n_total'] == 2
