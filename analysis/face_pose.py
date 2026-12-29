"""Which identity IDs of a class only ever show a side view ("profile_only"), from SCRFD landmarks of logged faces.

  .venv/bin/python analysis/face_pose.py --cls X            -> downloads/labels/X/face_pose{,_tracks,_faces}.csv
  .venv/bin/python analysis/face_pose.py --cls X --sheet    -> ai_trial/pose_check/{frontal,profile}.jpg (from _faces)

Up to --per_track faces per labelled track, evenly spaced over the track, are cut from the source video with the
logged box (crop_with_margin + SCRFD det_10g, as in extract.py). yaw = (nose_x - eye_mid_x) / inter-eye distance,
measured along the eye axis (scripts/face_pose.pose_features); frontal = |yaw| < 0.25 (0.2 and 0.3 also counted);
a face without landmarks is not frontal. profile_only = fewer than 2 frontal faces. labels.csv is only read.
The review hub reads face_pose.csv (presence) and face_pose_tracks.csv (re-summed by current ID, so merges made
later are followed). Re-run after labelling new tracks: a track without a row is never counted as profile.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location('landmark_pose', ROOT / 'scripts/face_pose.py')
lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lp)

THRESHOLDS = {'n_frontal_020': 0.20, 'n_frontal': 0.25, 'n_frontal_030': 0.30}
MIN_FRONTAL = 2  # same rule as tools/review_hub/server.py
KEY = ['log_dir', 'camera', 'track_id']


def yaw_of(table):
    """|yaw| source: signed proxy per row of a landmark table (TABLE_COLS), NaN without landmarks."""
    return np.array([lp.pose_features(k)[0] if d else np.nan
                     for k, d in zip(table[lp.KPS_COLS].to_numpy(float), table['detected'].astype(bool))], float)


def count_tracks(faces):
    """faces: KEY + detected, yaw. One row per track: n_faces, n_no_landmark, n_frontal*."""
    a = np.abs(faces['yaw'].to_numpy(float))
    d = faces[KEY].assign(n_faces=1, n_no_landmark=1 - faces['detected'].astype(int),
                          **{c: (a < t).astype(int) for c, t in THRESHOLDS.items()})  # NaN < t is False
    return d.groupby(KEY, as_index=False, sort=True).sum()


def per_id(tracks, labels):
    """tracks (count_tracks) joined to labels.csv rows -> one row per identity."""
    cols = ['n_faces', 'n_no_landmark', *THRESHOLDS]
    d = labels[labels.identity != ''][KEY + ['identity']].merge(tracks, on=KEY)
    g = d.groupby('identity', sort=True)[cols].sum()
    return pd.DataFrame(dict(id=g.index, n_faces=g.n_faces.values, n_frontal=g.n_frontal.values,
                             frontal_share=(g.n_frontal / g.n_faces).values,
                             no_landmark_share=(g.n_no_landmark / g.n_faces).values,
                             n_frontal_020=g.n_frontal_020.values, n_frontal_030=g.n_frontal_030.values,
                             profile_only=(g.n_frontal < MIN_FRONTAL).astype(int).values))


def read_labels(data, cls):
    d = pd.read_csv(Path(data) / cls / 'labels.csv', dtype=str, keep_default_na=False)
    d['track_id'] = d.track_id.astype(int)
    return d


def clip_rows(logs, log_dir, camera, track_ids, per_track):
    """(video path, up to per_track evenly spaced face rows of every track) of one clip."""
    d = Path(logs) / log_dir
    faces = pd.read_csv(d / f'{camera}.csv')
    picked = []
    for tid, g in faces[faces.track_id.isin(track_ids)].groupby('track_id'):
        ix = np.unique(np.linspace(0, len(g) - 1, min(len(g), per_track)).round().astype(int))
        picked.append(g.iloc[ix])
    rows = pd.concat(picked)[['track_id', 'frame', 'x1', 'y1', 'x2', 'y2']].reset_index(drop=True)
    rows.insert(0, 'camera', camera)
    rows.insert(0, 'log_dir', log_dir)
    rows['path'] = [f'{log_dir}/{camera}/{t}/{f}' for t, f in zip(rows.track_id, rows.frame)]
    return json.loads((d / f'{camera}.json').read_text())['video'], rows


def scan(data, cls, logs, per_track=20, device='cuda'):
    """One row per sampled face of every labelled track: KEY, frame, box, detected, score, yaw."""
    from core.aligner import FaceAligner
    al = FaceAligner(enabled=True, device=device)
    print('onnx providers', al.model.session.get_providers(), flush=True)
    lab = read_labels(data, cls)
    lab = lab[lab.identity != '']
    clips = list(lab.groupby(['log_dir', 'camera']))
    out = []
    for n, ((log_dir, camera), g) in enumerate(clips, 1):
        video, rows = clip_rows(logs, log_dir, camera, set(g.track_id), per_track)
        missing = set(g.track_id) - set(rows.track_id)
        if missing:
            raise SystemExit(f'{log_dir}/{camera}: labelled tracks without log rows: {sorted(missing)}')
        t = lp.video_landmarks(video, rows, aligner=al, log_every=0)
        out.append(rows.drop(columns='path').assign(detected=t.detected.values, score=t.score.values, yaw=yaw_of(t)))
        print(f'{cls} clip {n}/{len(clips)}: {len(rows)} faces', flush=True)
    return pd.concat(out, ignore_index=True)


def sheet(data, cls, logs, n=10, seed=0, min_width=40):
    """Two contact sheets from _faces.csv: |yaw| < 0.05 and |yaw| > 0.4 (random faces, one per track)."""
    import cv2
    from core.aligner import crop_with_margin
    d = Path(data) / cls
    f = pd.read_csv(d / 'face_pose_faces.csv')
    f = f[(f.detected == 1) & (f.x2 - f.x1 >= min_width)]
    out = d / 'ai_trial' / 'pose_check'
    out.mkdir(parents=True, exist_ok=True)
    for name, sub in (('frontal', f[f.yaw.abs() < 0.05]), ('profile', f[f.yaw.abs() > 0.4])):
        pick = sub.sample(frac=1, random_state=seed).drop_duplicates(KEY).head(n)
        tiles = []
        for r in pick.itertuples():
            video = json.loads((Path(logs) / r.log_dir / f'{r.camera}.json').read_text())['video']
            cap = cv2.VideoCapture(video)
            for _ in range(int(r.frame)):
                if not cap.grab():
                    raise SystemExit(f'{video}: cannot reach frame {r.frame}')
            img = cap.retrieve()[1]
            cap.release()
            tile = cv2.resize(crop_with_margin(img, (r.x1, r.y1, r.x2, r.y2), 0.3), (224, 224))
            cv2.putText(tile, f'{r.yaw:+.2f}', (5, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(tile)
        tiles += [np.zeros((224, 224, 3), np.uint8)] * (-len(tiles) % 5)
        cv2.imwrite(str(out / f'{name}.jpg'), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
        print(out / f'{name}.jpg', len(pick), 'faces')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cls', required=True)
    ap.add_argument('--data', default=str(ROOT / 'downloads' / 'labels'))
    ap.add_argument('--logs', default=str(ROOT / 'downloads' / 'logs'))
    ap.add_argument('--per_track', type=int, default=20)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--sheet', action='store_true', help='only write the two check sheets from face_pose_faces.csv')
    a = ap.parse_args(argv)
    d = Path(a.data) / a.cls
    if a.sheet:
        return sheet(a.data, a.cls, a.logs)
    faces = scan(a.data, a.cls, a.logs, a.per_track, a.device)
    tracks = count_tracks(faces)
    ids = per_id(tracks, read_labels(a.data, a.cls))  # labels re-read: merges during the scan are followed
    for name, table in (('face_pose_faces', faces), ('face_pose_tracks', tracks), ('face_pose', ids)):
        tmp = d / f'{name}.csv.tmp'
        table.to_csv(tmp, index=False, float_format='%.4f')
        tmp.replace(d / f'{name}.csv')
    print(f'{a.cls}: {len(ids)} IDs, {ids.profile_only.sum()} profile_only: '
          f'{" ".join(ids.id[ids.profile_only == 1])}')


if __name__ == '__main__':
    main()
