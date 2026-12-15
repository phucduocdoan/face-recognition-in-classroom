import json

import cv2
import numpy as np
import pandas as pd

from scripts.fa_sheet import crop_box, find_cases, main, pick_faces, sheet


def acc_rows():
    cols = dict(camera='c', row=0, frame=5, track_id=1, time=1.0, second_score=-1.0, vote_ratio=1.0)
    rows = []
    for rule, session, label, t, s in [
        ('B2', 's1', '7', 5.0, 0.7), ('B2', 's1', '7', 2.0, 0.65), ('B1', 's1', '9', 1.0, 0.7),
        ('B2', 'bad', '7', 1.0, 0.9), ('B0', 's1', '7', 1.0, 0.9),
    ]:
        rows.append({**cols, 'rule': rule, 'session': session, 'label': label, 'time': t, 'score': s})
    return pd.DataFrame(rows)


def test_find_cases_filters_and_sorts():
    cases = find_cases(acc_rows(), ('B1', 'B2'), ['bad'])
    assert set(cases) == {('B2', 's1', '7'), ('B1', 's1', '9')}
    assert list(cases[('B2', 's1', '7')]['time']) == [2.0, 5.0]


def test_pick_faces_keeps_first_and_best():
    rows = pd.DataFrame({'score': [0.6, 0.9, 0.7, 0.65, 0.8]})
    assert pick_faces(rows, 3) == [0, 1, 4]
    assert pick_faces(rows, 9) == [0, 1, 2, 3, 4]


def test_crop_box_clips_and_rejects_tiny():
    assert crop_box(0, 0, 10, 10, 100, 100) == (0, 0, 11, 11)
    assert crop_box(50, 50, 52, 52, 100, 100) is None


def test_sheet_shape():
    img = np.zeros((20, 30, 3), np.uint8)
    s = sheet([(img, ['a']), (None, ['b'])], [img] * 3, size=32)
    assert s.shape == (64, 96, 3)


def test_main_end_to_end(tmp_path):
    log = tmp_path / 'logs' / 's1'
    log.mkdir(parents=True)
    video = tmp_path / 'v.avi'
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 5, (128, 96))
    for f in range(8):
        img = np.zeros((96, 128, 3), np.uint8)
        img[:, :, 1] = 20 * f
        w.write(img)
    w.release()
    (log / 'c.json').write_text(json.dumps({'video': str(video)}))
    pd.DataFrame([dict(camera='c', frame=5, time_sec=1.0, track_id=1, x1=40, y1=20, x2=80, y2=70)]
                 ).to_csv(log / 'c.csv', index=False)
    pd.DataFrame([dict(session='s1', camera='c', log_dir=str(log))]).to_csv(tmp_path / 'map.csv', index=False)
    gal = tmp_path / 'crops' / '7'
    gal.mkdir(parents=True)
    paths = []
    for k in range(3):
        cv2.imwrite(str(gal / f'{k}.jpg'), np.full((20, 20, 3), 50 * k, np.uint8))
        paths.append(dict(path=f'7/{k}.jpg', label='7', kept=True))
    pd.DataFrame(paths).to_csv(tmp_path / 'man.csv', index=False)
    pd.DataFrame([dict(session='s1', camera='c', row=0, frame=5, track_id=1, time=1.0, label='7',
                       score=0.7, second_score=-1.0, vote_ratio=1.0, rule='B2')]
                 ).to_csv(tmp_path / 'acc.csv', index=False)
    out = tmp_path / 'out'
    main(['--accepted', str(tmp_path / 'acc.csv'), '--mapping', str(tmp_path / 'map.csv'),
          '--index_csv', '', '--manifest', str(tmp_path / 'man.csv'),
          '--crop_root', str(tmp_path / 'crops'), '--exclude', '', '--out', str(out)])  # fmt: skip
    img = cv2.imread(str(out / 'fa_sheet_s1_7.jpg'))
    assert img is not None and img.shape[0] == 320
    assert (out / 'index.html').exists() and 'fa_sheet_s1_7.jpg' in (out / 'index.html').read_text()
    assert len(pd.read_csv(out / 'fa_cases.csv')) == 1
