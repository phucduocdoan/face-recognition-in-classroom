"""Tests for scripts/face_pose.py, analysis/face_pose.py (profile-only IDs) and the pose gate of clean_gallery.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import clean_gallery as cg  # noqa: E402
import face_pose as fp  # noqa: E402

# frontal landmarks of the ArcFace 112 template (le, re, nose, lm, rm)
FRONT = np.array([[38.3, 51.7], [73.5, 51.4], [56.0, 71.7], [41.5, 92.4], [70.7, 92.2]])


def table(kps_list, detected=None, score=0.8):
    rows = []
    for i, k in enumerate(kps_list):
        det = 1 if detected is None else detected[i]
        rows.append(dict(path=f'a/{i}.jpg', detected=det, score=score if det else np.nan,
                         **dict(zip(fp.KPS_COLS, np.asarray(k, float).reshape(-1) if det else [np.nan] * 10))))
    return pd.DataFrame(rows, columns=fp.TABLE_COLS)


def test_frontal_features():
    yaw, height, nose = fp.pose_features(FRONT)
    assert abs(yaw) < 0.05 and 1.0 < height < 1.3 and 0.4 < nose < 0.6


def test_roll_invariant_and_yaw_sign():
    th = np.deg2rad(25)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    a = fp.pose_features(FRONT)
    b = fp.pose_features(FRONT @ rot.T * 1.7 + 30)  # roll, scale and shift do not matter
    assert np.allclose(a, b, atol=1e-6)
    turned = FRONT.copy()
    turned[2, 0] += 12  # nose moves right: positive yaw
    assert fp.pose_features(turned)[0] > 0.3


def test_head_down_squashed_height():
    down = FRONT.copy()
    down[2:, 1] = 51.5 + 0.4 * (down[2:, 1] - 51.5)  # nose and mouth rise toward the eyes
    assert fp.pose_features(down)[1] < 0.6


def test_usable_mask():
    turned = FRONT.copy(); turned[2, 0] += 20
    down = FRONT.copy(); down[2:, 1] = 51.5 + 0.4 * (down[2:, 1] - 51.5)
    df = table([FRONT, turned, down, FRONT, FRONT], detected=[1, 1, 1, 0, 1])
    df.loc[4, 'score'] = 0.1
    ok = fp.usable_mask(df, min_score=0.3, max_yaw=0.5, min_height=0.8)
    assert ok.tolist() == [True, False, False, False, False]
    tall = FRONT.copy(); tall[2:, 1] = 51.5 + 4 * (tall[2:, 1] - 51.5)
    assert not fp.usable_mask(table([tall]), 0.3, 1.0, 0.45, max_height=2.5)[0]
    assert fp.usable_mask(table([tall]), 0.3, 1.0, 0.45)[0]


def test_degenerate_eyes():
    k = FRONT.copy(); k[1] = k[0]
    assert np.isnan(fp.pose_features(k)).all()


def make(n_id=2, per=40, seed=0, dim=32):
    rng = np.random.default_rng(seed)
    cent = cg.unit(rng.standard_normal((n_id, dim)))
    embs, labels, paths = [], [], []
    for i in range(n_id):
        for j in range(per):
            embs.append(cent[i] + 0.5 * rng.standard_normal(dim) / np.sqrt(dim))
            labels.append(f'id{i}'); paths.append(f'id{i}/c{j:03d}.jpg')
    return cg.unit(np.array(embs)), labels, paths


def test_gate_off_is_identical():
    e, l, p = make()
    kw = dict(dup_thr=0.95, outlier_thr=0.0, mislabel_pct=0.0)
    a = cg.clean(e, l, p, **kw)
    b = cg.clean(e, l, p, pose_ok=None, **kw)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)
    assert list(a[1].step) == ['input', *cg.STEPS]


def test_gate_drops_first_and_counts():
    e, l, p = make()
    ok = np.ones(len(p), bool)
    ok[:10] = False  # ten crops of id0
    man, counts, per_id = cg.clean(e, l, p, dup_thr=1.1, outlier_thr=-1, mislabel_abs=-1,
                                   mislabel_pct=0.0, pose_ok=ok)
    assert list(counts.step) == ['input', 'pose', *cg.STEPS]
    assert counts.set_index('step').loc['pose', 'dropped'] == 10
    assert (man[man.dropped_step == 'pose'].label == 'id0').all()
    assert per_id.set_index('label').loc['id0', ['input', 'pose', 'kept']].tolist() == [40, 10, 30]
    assert man.kept.sum() == len(p) - 10


def test_gate_that_empties_an_id():
    e, l, p = make()
    ok = np.array([lab != 'id0' for lab in l])
    man, counts, per_id = cg.clean(e, l, p, pose_ok=ok, dup_thr=1.1, outlier_thr=-1,
                                   mislabel_abs=-1, mislabel_pct=0.0)
    assert man[man.label == 'id0'].kept.sum() == 0 and man[man.label == 'id1'].kept.all()


def test_cli_gate(tmp_path):
    e, l, p = make()
    np.save(tmp_path / 'e.npy', e)
    (tmp_path / 'l.txt').write_text('\n'.join(p) + '\n')
    tab = table([FRONT] * len(p))
    tab['path'] = p
    tab.loc[:4, 'detected'] = 0
    tab.to_csv(tmp_path / 'lm.csv', index=False)
    cg.main(['--gallery_dir', str(tmp_path), '--embeddings', str(tmp_path / 'e.npy'), '--list',
             str(tmp_path / 'l.txt'), '--out_dir', str(tmp_path / 'o'), '--version', 'g',
             '--dup_thr', '1.1', '--pose_csv', str(tmp_path / 'lm.csv')])
    man = pd.read_csv(tmp_path / 'o' / 'manifest_g.csv')
    assert (man.dropped_step == 'pose').sum() == 5
    assert 'pose_min_height' in (tmp_path / 'o' / 'params_g.json').read_text()


class _StubModel:
    def __init__(self):
        self.seen = []

    def detect(self, crop, max_num=1):
        self.seen.append(float(crop.mean()))
        if crop.mean() > 100:  # bright frames: no face
            return np.zeros((0, 5)), None
        return np.array([[0, 0, 1, 1, 0.9]]), FRONT[None].astype(np.float32)


class _StubAligner:
    margin = 0.3

    def __init__(self):
        self.model = _StubModel()


def test_video_landmarks_reads_the_logged_frames(tmp_path):
    import cv2
    path = str(tmp_path / 'v.avi')
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 5, (64, 64))
    for n in range(1, 9):  # frame n has grey level 20 n
        w.write(np.full((64, 64, 3), 20 * n, np.uint8))
    w.release()
    rows = pd.DataFrame(dict(path=['a', 'b', 'c'], frame=[6, 2, 2], x1=10., y1=10., x2=40., y2=40.))
    al = _StubAligner()
    t = fp.video_landmarks(path, rows, aligner=al, log_every=0)
    assert list(t.path) == ['a', 'b', 'c'] and list(t.detected) == [0, 1, 1]  # frame 6 is bright (120)
    assert list(t.columns) == fp.TABLE_COLS and np.isclose(t.score[1], 0.9)
    assert fp.usable_mask(t, 0.3, 1.0, 0.45, 2.5).tolist() == [False, True, True]
    assert abs(al.model.seen[0] - 40) < 6 and abs(al.model.seen[1] - 40) < 6 and abs(al.model.seen[2] - 120) < 6
    import pytest
    with pytest.raises(SystemExit, match='decoding stopped'):
        fp.video_landmarks(path, rows.assign(frame=[9, 2, 2]), aligner=_StubAligner(), log_every=0)


def test_profile_only_counts():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import face_pose as ap
    turned = FRONT.copy(); turned[2, 0] += 20  # |yaw| about 0.57
    slight = FRONT.copy(); slight[2, 0] += 8  # about 0.23: frontal at 0.25 and 0.30, not at 0.20
    kps = [FRONT, slight, turned, FRONT, turned, FRONT]
    found = [1, 1, 1, 0, 1, 1]
    t = table(kps, detected=found)
    faces = pd.DataFrame(dict(log_dir='s', camera='c', track_id=[1, 1, 1, 2, 2, 3], detected=found, yaw=ap.yaw_of(t)))
    assert np.isnan(faces.yaw[3]) and abs(faces.yaw[2]) > 0.4
    tracks = ap.count_tracks(faces)
    assert tracks.n_frontal.tolist() == [2, 0, 1] and tracks.n_frontal_020.tolist() == [1, 0, 1]
    lab = pd.DataFrame(dict(log_dir='s', camera='c', track_id=[1, 2, 3], identity=['X01', 'X02', 'X02']))
    ids = ap.per_id(tracks, lab).set_index('id')
    assert ids.loc['X01', ['n_faces', 'n_frontal', 'profile_only']].tolist() == [3, 2, 0]
    assert ids.loc['X02', ['n_faces', 'n_frontal', 'profile_only']].tolist() == [3, 1, 1]
    assert np.isclose(ids.loc['X02', 'no_landmark_share'], 1 / 3)
