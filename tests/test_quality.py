import numpy as np
import pandas as pd

from analysis import quality
from analysis.logio import random_identities, write_fake_log


def _setup(tmp_path):
    ids = random_identities(4)
    rows = []
    for k, (cam, sess) in enumerate(
        [('A', '2025-07-15 evening'), ('B', '2025-07-15 evening'), ('A', '2025-07-16 morning')]
    ):
        d = tmp_path / f'log{k}'
        write_fake_log(d, f'c{k}', ids, n_tracks=5, faces_per_track=10, seed=k)
        rows.append(
            {
                'log_dir': f'log{k}',
                'camera': f'c{k}',
                'session': sess,
                'camera_name': cam,
                'class_label': 'x',
                'width': 1920,
                'height': 1080,
            }
        )
    idx = tmp_path / 'index.csv'
    pd.DataFrame(rows).to_csv(idx, index=False)
    return idx


def test_tables(tmp_path):
    idx = _setup(tmp_path)
    faces, logs = quality.load_faces(tmp_path, idx)
    assert len(faces) == 150 and len(logs) == 3
    assert set(faces['tod']) == {'evening', 'morning'}
    a, b = quality.tables(faces, logs)
    assert len(a) == 3 and len(b) == 3
    row = b[(b['tod'] == 'evening') & (b['cam'] == 'A')].iloc[0]
    assert row['n_faces'] == 50 and row['n_tracks'] == 5 and row['faces_per_track'] == 10
    assert row['minutes'] > 0 and row['faces_per_min'] > 0


def test_size_definitions(tmp_path):
    f = pd.DataFrame(
        {'x1': [0.0], 'y1': [0.0], 'x2': [27.0], 'y2': [48.0], 'W': [1920.0], 'H': [1080.0]}
    )
    f = quality.add_size_columns(f)
    assert f['h_px'][0] == 48 and abs(f['sqrt_px'][0] - 36) < 1e-9 and f['short_px'][0] == 27
    assert abs(f['h_frac'][0] - 100 * 48 / 1080) < 1e-9
    assert abs(f['sqrt_frac'][0] - 100 * 36 / np.sqrt(1920 * 1080)) < 1e-9
    assert abs(f['h_1080'][0] - 48) < 1e-9


def test_share_below(tmp_path):
    idx = _setup(tmp_path)
    faces, logs = quality.load_faces(tmp_path, idx)
    s = quality.summarize(faces, 1.0)
    assert abs(s['share32_h_px'] - (faces['h_px'] < 32).mean()) < 1e-3
    assert 0 <= s['aligned_share'] <= 1


def test_cli_and_plots(tmp_path):
    import sys

    idx = _setup(tmp_path)
    out = tmp_path / 'out'
    sys.argv = ['quality', '--logs_root', str(tmp_path), '--index', str(idx), '--out_dir', str(out)]
    quality.main()
    assert (out / 'by_tod_camera.csv').exists() and (out / 'summary.md').exists()
    assert (out / 'face_height_by_camera.png').exists()


def test_estimated_size_without_index_sizes(tmp_path):
    idx = _setup(tmp_path)
    df = pd.read_csv(idx).drop(columns=['width', 'height'])
    df.to_csv(idx, index=False)
    faces, logs = quality.load_faces(tmp_path, idx)
    assert logs['size_estimated'].all() and faces['h_frac'].notna().all()
