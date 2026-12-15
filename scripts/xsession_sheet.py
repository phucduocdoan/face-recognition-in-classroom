"""Contact sheets of a session's good tracks that match class_1 gallery IDs (for checking by eye).

  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/xsession_sheet.py
Good tracks = analysis.track_cluster.good_tracks (same filters as analysis.recurrence), clips with
.csv/.npy/.json only (rows/embedding count mismatch = clip still being written, skipped).
Track -> best gallery vector by cosine (faiss IP); its label is the track's best ID, cos = that max.
Per ID: top-N tracks whose best ID is that ID, next to gallery crops (kept rows of the manifest,
evenly spaced). Writes sheet_<ID>.jpg, index.html, matches.csv into --out. No server is started.
"""
import argparse
import html
import pickle
from pathlib import Path

import cv2
import faiss
import numpy as np
import pandas as pd

from analysis.track_cluster import cut_crops, crop_name, good_tracks, list_clips

GAL = 'downloads/results/gallery_source'
CROP_ROOT = 'downloads/drive_videos_2/extracted/fusion_face_label_class_1'


def best_match(embs, gal, labels):
    """embs (n,d), gal (m,d), labels (m,) -> (best label per row, its max cosine)."""
    s = embs @ gal.T
    j = s.argmax(1)
    return np.asarray(labels)[j], s[np.arange(len(embs)), j]


def top_per_id(ids, cos, n=3):
    """{id: indices of the n highest-cos rows whose best id is that id}."""
    out = {}
    for i in sorted(set(ids)):
        idx = np.flatnonzero(np.asarray(ids) == i)
        out[i] = idx[np.argsort(-cos[idx])][:n]
    return out


def pick_even(items, k):
    idx = np.unique(np.linspace(0, len(items) - 1, min(k, len(items))).round().astype(int))
    return [items[i] for i in idx]


def tile(img, size=112):
    if img is None:
        img = np.full((size, size, 3), 60, np.uint8)
    return cv2.resize(img, (size, size))


def label(img, text):
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


def sheet(gal_imgs, track_rows, size=112):
    """gal_imgs: list of images; track_rows: list of (caption, [images]). Returns one image."""
    ncol = max([len(gal_imgs)] + [len(r[1]) for r in track_rows] + [1])
    blank = np.zeros((size, size, 3), np.uint8)
    def row(imgs, cap):
        r = [tile(i, size) for i in imgs] + [blank] * (ncol - len(imgs))
        r = np.hstack(r)
        return label(r, cap)
    rows = [row(gal_imgs, 'gallery')] + [row(ims, cap) for cap, ims in track_rows]
    return np.vstack(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', default='2025-07-17_evening')
    ap.add_argument('--logs', default='downloads/logs')
    ap.add_argument('--out', default='downloads/results/xsession_1707')
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--n_gallery', type=int, default=8)
    ap.add_argument('--n_track_crops', type=int, default=6)
    ap.add_argument('--min_cos', type=float, default=0.55)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    index = faiss.read_index(f'{GAL}/gallery_src07.faiss')
    gal = index.reconstruct_n(0, index.ntotal)
    labels = np.array([str(x) for x in pickle.load(open(f'{GAL}/gallery_src07_labels.pkl', 'rb'))])
    man = pd.read_csv(f'{GAL}/manifest_src07.csv', dtype={'label': str})
    man = man[man.kept & (man.label != '37')]

    tracks, by_clip = [], {}
    for log_dir, cam in list_clips(Path(a.logs) / a.session):
        try:
            ts = good_tracks(log_dir, cam)
        except (OSError, ValueError) as e:
            print('skip', cam, e)
            continue
        tracks += ts
        by_clip[(str(log_dir), cam)] = ts
    embs = np.array([t['emb'] for t in tracks], np.float32)
    ids, cos = best_match(embs, gal, labels)
    # cos to every ID (max over its gallery vectors), for the CSV
    uids = sorted(set(labels), key=int)
    per_id = np.stack([(embs @ gal[labels == u].T).max(1) for u in uids], 1)
    df = pd.DataFrame({'log_dir': [t['log_dir'] for t in tracks], 'camera': [t['camera'] for t in tracks],
                       'track_id': [t['track_id'] for t in tracks], 'n_faces': [t['n_faces'] for t in tracks],
                       'width': [round(t['width'], 1) for t in tracks], 'best_id': ids, 'best_cos': cos.round(4)})
    for k, u in enumerate(uids):
        df['cos_' + u] = per_id[:, k].round(4)
    top = top_per_id(ids, cos, a.top)
    df['top_rank'] = 0
    for i, idx in top.items():
        for r, j in enumerate(idx, 1):
            df.loc[j, 'top_rank'] = r
    df.to_csv(out / 'matches.csv', index=False)

    cut_crops(by_clip, out / 'track_crops', k=a.n_track_crops)
    items = []
    for u in uids:
        paths = sorted(man[man.label == u].path)
        gimgs = [cv2.imread(f'{CROP_ROOT}/{p}') for p in pick_even(paths, a.n_gallery)]
        rows = []
        for j in top.get(u, []):
            t = tracks[j]
            ims = [cv2.imread(str(out / 'track_crops' / crop_name(t, k))) for k in range(a.n_track_crops)]
            ims = [i for i in ims if i is not None] or [None]
            rows.append((f"{t['camera']} t{t['track_id']} cos {cos[j]:.3f} n={t['n_faces']}", ims))
        cv2.imwrite(str(out / f'sheet_{u}.jpg'), sheet(gimgs, rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        n_all = int((ids == u).sum())
        items.append((u, n_all, int(((ids == u) & (cos >= a.min_cos)).sum())))
    body = ''.join(f'<h3>ID {u} - {n} tracks matched, {m} with cos &gt;= {a.min_cos}</h3>'
                   f'<img src="sheet_{html.escape(u)}.jpg"><br>' for u, n, m in items)
    (out / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>xsession %s</title>'
                                    '<body style="background:#222;color:#eee;font-family:sans-serif">%s'
                                    % (a.session, body))
    ok = cos >= a.min_cos
    print('good tracks', len(tracks), '| cos >=', a.min_cos, ':', int(ok.sum()))
    print(pd.Series(ids[ok]).value_counts().to_dict())
    print('->', out)


if __name__ == '__main__':
    main()
