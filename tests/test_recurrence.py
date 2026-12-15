import numpy as np
import pytest

from analysis import recurrence as R
from analysis.logio import random_identities, write_fake_log


def test_assign_rule():
    nan = float('nan')
    assert R.assign({'X': 0.7, 'Y': 0.1, 'Z': 0.3})[0] == 'X'  # other == 0.30 is allowed
    assert R.assign({'X': 0.7, 'Y': 0.31})[0] == ''
    assert R.assign({'X': 0.59, 'Y': 0.1})[0] == ''
    assert R.assign({'X': 0.6, 'Y': 0.8})[0] == ''  # two classes >= 0.60
    assert R.assign({'X': nan, 'Y': 0.7})[0] == 'Y'  # an own-enroll class is ignored
    assert R.assign({'X': nan})[0] == ''


def test_recurrence_threshold_is_strict():
    a = np.array([[1.0, 0], [0, 1.0]])
    b = np.array([[1.0, 0]])
    assert R.recurrence(a, b, 0.55) == 0.5
    assert R.recurrence(a, b, 1.0) == 0.0  # cosine > 1.0 never
    assert np.isnan(R.recurrence(a, np.zeros((0, 2))))


def test_run_on_synthetic_sessions(tmp_path):
    ids = random_identities(6, seed=3)
    root = tmp_path / 'logs'
    # enrolls of A and B use disjoint people; S1 has A's people, S2 has B's, S3 has both
    write_fake_log(root / 'eA', 'CAM_01__a', ids[:3], n_tracks=3, faces_per_track=15, noise=0.2, seed=1)
    write_fake_log(root / 'eB', 'CAM_01__a', ids[3:], n_tracks=3, faces_per_track=15, noise=0.2, seed=2)
    write_fake_log(root / 'S1', 'CAM_01__a', ids[:3], n_tracks=3, faces_per_track=15, noise=0.2, seed=3)
    write_fake_log(root / 'S2', 'CAM_01__a', ids[3:], n_tracks=3, faces_per_track=15, noise=0.2, seed=4)
    write_fake_log(root / 'S3', 'CAM_01__a', ids, n_tracks=6, faces_per_track=15, noise=0.2, seed=5)
    mat, asg = R.run(root, ['S1', 'S2', 'S3', 'eA'], ['A', 'B'], {'A': 'eA', 'B': 'eB'},
                     min_width=0, min_norm=0)
    a = asg.set_index('session')
    assert a.loc['S1', 'assigned'] == 'A' and a.loc['S2', 'assigned'] == 'B'
    assert a.loc['S3', 'assigned'] == '' and a.loc['S3', 'A'] == pytest.approx(0.5)
    assert np.isnan(a.loc['eA', 'A']) and a.loc['eA', 'assigned'] == ''
    assert list(mat.columns) == ['A', 'B'] and mat.loc['S1', 'B'] == 0.0
