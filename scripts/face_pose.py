"""Pose proxies from the 5 SCRFD landmarks, and a landmark table for gallery crops.

Landmark order (SCRFD / insightface): left eye, right eye, nose, left mouth corner, right mouth
corner, in image coordinates. The proxies are scale free (divided by the inter-eye distance):
  yaw    = signed offset of the nose from the eye midpoint along the eye axis; 0 = frontal.
  height = eye-midpoint to mouth-midpoint distance across the eye axis; about 1.1 for a frontal
           face (ArcFace template), it shrinks when the head tilts down (top of the head to the
           camera) or up.
  nose   = nose position between the eye midpoint (0) and the mouth midpoint (1); about 0.5.
A face is "usable" when SCRFD finds landmarks with score >= min_score, |yaw| <= max_yaw and
min_height <= height <= max_height. Tops of heads and hand-covered faces give no landmarks at all;
wrong landmarks on non-faces give absurd yaw/height (profile-like or squashed), so the geometry
limits only reject failed fits and strongly turned/tilted faces. CPU only (the table is computed with core.aligner's SCRFD model).

  python scripts/face_pose.py table --gallery_dir D --list L --out landmarks.csv
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

KPS_COLS = [f'{n}{a}' for n in ('le', 're', 'no', 'lm', 'rm') for a in ('x', 'y')]
TABLE_COLS = ['path', 'detected', 'score', *KPS_COLS]
# Gate values chosen from montages before any replay (downloads/results/gallery_gate/THRESHOLD_DECISION.md).
GATE_MAIN = dict(min_score=0.30, max_yaw=1.0, min_height=0.45, max_height=2.5)


def pose_features(kps):
    """(yaw, height, nose) from a (5, 2) landmark array; NaNs when the geometry is degenerate."""
    k = np.asarray(kps, float).reshape(5, 2)
    le, re, no, lm, rm = k
    axis = re - le
    d = float(np.hypot(*axis))
    if d < 1e-6:
        return np.nan, np.nan, np.nan
    u = axis / d
    v = np.array([-u[1], u[0]])  # perpendicular, points down the face when the eyes are left to right
    em, mm = (le + re) / 2, (lm + rm) / 2
    yaw = float((no - em) @ u) / d
    height = float((mm - em) @ v) / d
    nose = float((no - em) @ v) / (height * d) if abs(height) > 1e-6 else np.nan
    return yaw, height, nose


def usable_mask(df, min_score, max_yaw, min_height, max_height=np.inf):
    """Boolean array: landmarks found, score >= min_score, |yaw| <= max_yaw and
    min_height <= height <= max_height.

    df needs the TABLE_COLS columns. Faces without landmarks are not usable.
    """
    f = np.array([pose_features(r) if d else (np.nan,) * 3
                  for r, d in zip(df[KPS_COLS].to_numpy(float), df['detected'].astype(bool))])
    ok = df['detected'].astype(bool).to_numpy() & (df['score'].to_numpy(float) >= min_score)
    with np.errstate(invalid='ignore'):
        return ok & (np.abs(f[:, 0]) <= max_yaw) & (f[:, 1] >= min_height) & (f[:, 1] <= max_height)


def landmark_table(gallery_dir, paths, device='cpu', log_every=2000):
    """Runs the aligner's SCRFD on every crop exactly as core.aligner.align does (box = whole crop,
    0.3 margin). Rows without landmarks have detected = 0 and NaN coordinates."""
    import cv2
    from core.aligner import FaceAligner, crop_with_margin
    al = FaceAligner(enabled=True, device=device)
    rows = []
    for n, p in enumerate(paths):
        img = cv2.imread(str(Path(gallery_dir) / p))
        r = dict(path=p, detected=0, score=np.nan, **{c: np.nan for c in KPS_COLS})
        if img is not None:
            h, w = img.shape[:2]
            bb, kpss = al.model.detect(crop_with_margin(img, (0, 0, w, h), al.margin), max_num=1)
            if kpss is not None and len(kpss) > 0:
                r.update(detected=1, score=float(bb[0, 4]), **dict(zip(KPS_COLS, kpss[0].reshape(-1))))
        rows.append(r)
        if log_every and (n + 1) % log_every == 0:
            print(f'{n + 1}/{len(paths)}', flush=True)
    return pd.DataFrame(rows, columns=TABLE_COLS)


def video_landmarks(video, rows, device='cpu', aligner=None, log_every=2000):
    """SCRFD landmarks of faces in the source video, as core.aligner.FaceAligner.align finds them in
    extract.py: crop_with_margin(frame, box, margin) then model.detect(max_num=1). Needed for tracks,
    which have no crop images.

    rows: DataFrame with frame (1-based, as in the extract logs: the n-th frame read), x1, y1, x2, y2
    and path. Returns a table in TABLE_COLS order of rows. The video is decoded once in order; a
    frame that cannot be read raises (a missing frame must not look like a failed detection).
    """
    import cv2
    from core.aligner import FaceAligner, crop_with_margin
    al = aligner or FaceAligner(enabled=True, device=device)
    rows = rows.reset_index(drop=True)
    by_frame = {}
    for i, f in enumerate(rows['frame'].astype(int)):
        by_frame.setdefault(f, []).append(i)
    out = [None] * len(rows)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f'cannot open {video}')
    last, done = max(by_frame), 0
    for n in range(1, last + 1):
        if not cap.grab():
            raise SystemExit(f'{video}: decoding stopped at frame {n}, frame {last} needed')
        if n not in by_frame:
            continue
        ok, img = cap.retrieve()
        if not ok:
            raise SystemExit(f'{video}: frame {n} not readable')
        for i in by_frame[n]:
            r = dict(path=rows.path[i], detected=0, score=np.nan, **{c: np.nan for c in KPS_COLS})
            box = rows.loc[i, ['x1', 'y1', 'x2', 'y2']].to_numpy(float)
            bb, kpss = al.model.detect(crop_with_margin(img, box, al.margin), max_num=1)
            if kpss is not None and len(kpss) > 0:
                r.update(detected=1, score=float(bb[0, 4]), **dict(zip(KPS_COLS, kpss[0].reshape(-1))))
            out[i] = r
            done += 1
            if log_every and done % log_every == 0:
                print(f'{done}/{len(rows)} faces', flush=True)
    cap.release()
    return pd.DataFrame(out, columns=TABLE_COLS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('cmd', choices=['table'])
    ap.add_argument('--gallery_dir', required=True)
    ap.add_argument('--list', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    paths = [p.strip() for p in Path(a.list).read_text().splitlines() if p.strip()]
    if a.limit:
        paths = paths[:a.limit]
    if Path(a.out).exists():
        raise SystemExit(f'{a.out} exists, not overwriting')
    landmark_table(a.gallery_dir, paths).to_csv(a.out, index=False, float_format='%.3f')


if __name__ == '__main__':
    main()
