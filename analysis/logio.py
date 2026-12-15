"""Reading and faking the per-camera logs written by extract.py.

A log is three files in one directory, sharing the camera name:
  <camera>.csv   one row per embedded face (columns: extract.COLUMNS)
  <camera>.npy   L2-normalized embeddings, float16, same row order
  <camera>.json  settings and video properties
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ['camera', 'frame', 'time_sec', 'track_id', 'x1', 'y1', 'x2', 'y2',
           'det_conf', 'aligned', 'norm']


def load_log(log_dir, camera):
    """Returns (faces DataFrame, embeddings float32 array, meta dict) for one camera log."""
    log_dir = Path(log_dir)
    faces = pd.read_csv(log_dir / f'{camera}.csv')
    emb = np.load(log_dir / f'{camera}.npy').astype(np.float32)
    meta = json.loads((log_dir / f'{camera}.json').read_text())
    if len(faces) != len(emb):
        raise ValueError(f'{log_dir}/{camera}: {len(faces)} rows but {len(emb)} embeddings')
    return faces, emb, meta


def list_logs(root):
    """Yields (log_dir, camera) for every <camera>.csv under root that has its .npy and .json."""
    for csv_path in sorted(Path(root).rglob('*.csv')):
        cam = csv_path.name[:-len('.csv')]  # camera names contain dots (CAM_05__084324.053)
        d = csv_path.parent
        if (d / f'{cam}.npy').exists() and (d / f'{cam}.json').exists():
            yield d, cam


def write_fake_log(log_dir, camera, identities, n_tracks=10, faces_per_track=20, fps=25.0,
                   frame_skip=5, noise=0.35, seed=0):
    """Writes a synthetic log: each track shows one identity from 'identities'.

    identities: (n_id, 512) array of unit vectors; track t shows identity t % n_id.
    Returns the per-row identity index (ground truth) as an int array.
    """
    rng = np.random.default_rng(seed)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    rows, embs, truth = [], [], []
    for t in range(n_tracks):
        ident = t % len(identities)
        start = int(rng.integers(0, 200)) * frame_skip
        for i in range(faces_per_track):
            frame = start + (i + 1) * frame_skip
            v = identities[ident] + noise * rng.standard_normal(identities.shape[1]) / np.sqrt(identities.shape[1])
            norm = float(np.linalg.norm(v))
            x1, y1 = float(rng.uniform(0, 1800)), float(rng.uniform(0, 1000))
            size = float(rng.uniform(15, 80))
            rows.append([camera, frame, f'{frame / fps:.3f}', t + 1, x1, y1, x1 + size, y1 + size,
                         float(rng.uniform(0.25, 0.95)), int(rng.random() > 0.05), norm * 20])
            embs.append(v / norm)
            truth.append(ident)
    order = np.argsort([r[1] for r in rows], kind='stable')
    pd.DataFrame([rows[i] for i in order], columns=COLUMNS).to_csv(log_dir / f'{camera}.csv', index=False)
    np.save(log_dir / f'{camera}.npy', np.asarray(embs, np.float16)[order])
    (log_dir / f'{camera}.json').write_text(json.dumps({'camera': camera, 'video_fps': fps,
                                                       'frame_skip_recognition': frame_skip,
                                                       'synthetic': True}))
    return np.asarray(truth)[order]


def random_identities(n, dim=512, seed=0):
    """n random unit vectors (stand-ins for gallery identities)."""
    v = np.random.default_rng(seed).standard_normal((n, dim))
    return v / np.linalg.norm(v, axis=1, keepdims=True)
