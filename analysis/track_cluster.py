"""Cluster good tracks across all sessions of a recurring class, for anonymous-ID labelling.

Usage:
  python -m analysis.track_cluster --class X --sessions 2025-07-10_morning 2025-07-15_morning 2025-07-17_morning
Writes downloads/labels/<class>/clusters.csv (+ crops/ with a few face crops per track, cut from
the source video). Clips whose .csv/.npy/.json is missing are skipped; re-running is safe (existing
crops are kept, labels.csv is never touched).
Track key: (log_dir = session name, camera = clip name, track_id). --emb_root points at another
embedder's tree (downloads/logs_emb/<model>) with the same layout as the logs.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


def list_clips(root):
    """Yields (log_dir, camera) for each clip with .csv, .npy and .json (clip names contain dots,
    so analysis.logio.list_logs, which uses with_suffix, cannot be used)."""
    for p in sorted(Path(root).glob('*.csv')):
        if p.with_name(p.name[:-4] + '.npy').exists() and p.with_name(p.name[:-4] + '.json').exists():
            yield p.parent, p.name[:-4]


CLASSES = {
    'X': ['2025-07-10_morning', '2025-07-15_morning', '2025-07-17_morning'],
    'Y': ['2025-07-10_afternoon', '2025-07-17_afternoon'],
    'Z': ['2025-07-11_afternoon', '2025-07-16_afternoon'],
}


def good_tracks(log_dir, camera, emb_dir=None, min_width=40, min_norm=20, min_faces=10):
    """Returns a list of track dicts (key fields, mean embedding, face rows for crops) for one clip."""
    log_dir = Path(log_dir)
    emb_dir = Path(emb_dir) if emb_dir else log_dir
    faces = pd.read_csv(log_dir / f'{camera}.csv')
    emb = np.load(emb_dir / f'{camera}.npy').astype(np.float32)
    if len(faces) != len(emb):
        raise ValueError(f'{log_dir}/{camera}: {len(faces)} rows but {len(emb)} embeddings')
    width = faces.x2 - faces.x1
    ok = (faces.aligned == 1) & (width >= min_width) & (faces.norm > min_norm)
    out = []
    for tid, g in faces[ok].groupby('track_id'):
        if len(g) < min_faces:
            continue
        m = emb[g.index.to_numpy()].mean(0)
        n = np.linalg.norm(m)
        if n == 0:
            continue
        out.append({'log_dir': log_dir.name, 'camera': camera, 'track_id': int(tid),
                    'n_faces': len(g), 'width': float(width[g.index].median()),
                    'emb': m / n, 'rows': g})
    return out


def cluster_embeddings(embs, threshold=0.5):
    """Average-linkage agglomerative clustering on cosine distance. Returns labels 0..k-1, biggest first."""
    n = len(embs)
    if n == 0:
        return np.zeros(0, int)
    if n == 1:
        return np.zeros(1, int)
    z = linkage(np.asarray(embs), method='average', metric='cosine')
    lab = fcluster(z, t=threshold, criterion='distance')
    order = {c: i for i, (c, _) in enumerate(sorted(zip(*np.unique(lab, return_counts=True)),
                                                    key=lambda t: -t[1]))}
    return np.array([order[c] for c in lab])


def crop_name(t, k):
    return f"{t['log_dir']}__{t['camera']}__{t['track_id']}__{k}.jpg"


def pick_rows(rows, k):
    """k face rows evenly spaced in time."""
    rows = rows.sort_values('frame')
    idx = np.unique(np.linspace(0, len(rows) - 1, k).round().astype(int))
    return rows.iloc[idx]


def cut_crops(tracks_by_clip, crop_dir, k=4, size=112, margin=0.25):
    """Cuts k crops per track from the clip's source video (sequential read). Skips existing crops
    and unreadable videos. Returns the number of crops written."""
    crop_dir = Path(crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for (log_dir, camera), tracks in tracks_by_clip.items():
        want = {}  # frame -> [(path, box)]
        for t in tracks:
            for j, (_, r) in enumerate(pick_rows(t['rows'], k).iterrows()):
                p = crop_dir / crop_name(t, j)
                if not p.exists():
                    want.setdefault(int(r.frame), []).append((p, (r.x1, r.y1, r.x2, r.y2)))
        if not want:
            continue
        try:
            video = json.loads((Path(log_dir) / f'{camera}.json').read_text())['video']
        except (OSError, KeyError, ValueError):
            continue
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            continue
        last = max(want)
        f = 0  # the logs count frames from 1 (extract.py: frame_count is incremented after each read)
        while f < last:
            if not cap.grab():
                break
            f += 1
            if f in want:
                ok, img = cap.retrieve()
                if not ok:
                    continue
                h, w = img.shape[:2]
                for p, (x1, y1, x2, y2) in want[f]:
                    s = max(x2 - x1, y2 - y1) * (1 + margin)
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    a, b = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
                    c, d = int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
                    if c - a < 4 or d - b < 4:
                        continue
                    cv2.imwrite(str(p), cv2.resize(img[b:d, a:c], (size, size)))
                    written += 1
        cap.release()
    return written


def run(cls, sessions, logs_root, out_root, emb_root=None, threshold=0.5, min_width=40, min_norm=20,
        min_faces=10, crops=4, min_faces_test=5):
    """sessions[0] is the enroll session (min_faces); the others are test sessions (min_faces_test,
    user decision Q2 of docs/confirmatory_protocol.md)."""
    logs_root, out_root = Path(logs_root), Path(out_root)
    tracks, by_clip = [], {}
    for n_s, s in enumerate(sessions):
        mf = min_faces if n_s == 0 else min_faces_test
        for log_dir, camera in list_clips(logs_root / s):
            emb_dir = Path(emb_root) / s if emb_root else None
            if emb_dir is not None and not (emb_dir / f'{camera}.npy').exists():
                continue
            try:
                ts = good_tracks(log_dir, camera, emb_dir, min_width, min_norm, mf)
            except (OSError, ValueError) as e:
                print('skip', log_dir, camera, e)
                continue
            tracks += ts
            by_clip[(str(log_dir), camera)] = ts
    lab = cluster_embeddings(np.array([t['emb'] for t in tracks]), threshold)
    df = pd.DataFrame([{k: t[k] for k in ('log_dir', 'camera', 'track_id', 'n_faces', 'width')}
                       for t in tracks])
    if len(df):
        df['cluster'] = [f'c{c:03d}' for c in lab]
        df['width'] = df.width.round(1)
    else:
        df = pd.DataFrame(columns=['log_dir', 'camera', 'track_id', 'n_faces', 'width', 'cluster'])
    out = out_root / cls
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'clusters.csv', index=False)
    n_crops = cut_crops(by_clip, out / 'crops', crops) if crops else 0
    n_ses = df.groupby('cluster').log_dir.nunique() if len(df) else pd.Series(dtype=int)
    return {'tracks': len(df), 'clusters': int(df.cluster.nunique()) if len(df) else 0,
            'clusters_ge2_sessions': int((n_ses >= 2).sum()), 'crops_written': n_crops,
            'clips': len(by_clip)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--class', dest='cls', required=True, help='X, Y, Z or a custom name')
    ap.add_argument('--sessions', nargs='*', help='log session dirs (default: preset for X/Y/Z)')
    ap.add_argument('--logs', default='downloads/logs')
    ap.add_argument('--emb_root', default=None, help='e.g. downloads/logs_emb/<model>')
    ap.add_argument('--out', default='downloads/labels')
    ap.add_argument('--threshold', type=float, default=0.5, help='cosine distance cut')
    ap.add_argument('--min_width', type=float, default=40)
    ap.add_argument('--min_norm', type=float, default=20)
    ap.add_argument('--min_faces', type=int, default=10, help='enroll session (first of --sessions)')
    ap.add_argument('--min_faces_test', type=int, default=5, help='test sessions (all but the first)')
    ap.add_argument('--crops', type=int, default=4, help='crops per track (0 = none)')
    a = ap.parse_args()
    sessions = a.sessions or CLASSES[a.cls]
    print(a.cls, run(a.cls, sessions, a.logs, a.out, a.emb_root, a.threshold, a.min_width,
                     a.min_norm, a.min_faces, a.crops, a.min_faces_test))


if __name__ == '__main__':
    main()
