"""Contact sheets of false attendances in a negative benchmark (for checking by eye).

  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/fa_sheet.py
Input: the accepted faces written by analysis.replay (--dump_accepted, or replay(accepted_out=...)),
the mapping CSV of that replay (session, camera -> log_dir) and the gallery manifest. A case is one
(rule, session, label) with at least one accepted face in a session that is not excluded (rules B1 and
B2 by default; B3/B4 accept the same faces as B2 when n_min = 1). Rule B2 confirms at the first
accepted face, so every accepted face listed is a candidate cause of the confirmation (the earliest
one, marked FIRST, is the one that confirmed). Per case, one sheet:
  row 1: up to --n_faces accepted faces cut from the source video (log row -> frame, box), captioned
         with score, vote ratio, face height and camera;
  row 2: --n_gallery crops of the claimed ID (kept rows of the manifest, evenly spaced).
Writes fa_sheet_<session>_<ID>.jpg (_<rule> added if one session/ID occurs under two rules),
cases.csv and index.html (static, no server) into --out. Biometric data: stays under downloads/.
"""
import argparse
import html
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

GAL = 'downloads/results/gallery_source'
CROP_ROOT = 'downloads/drive_videos_2/extracted/fusion_face_label_class_1'
NEG = 'downloads/results/negative'


def find_cases(acc, rules=('B1', 'B2'), exclude=()):
    """{(rule, session, label): rows of the accepted faces, sorted by time}."""
    acc = acc[acc['rule'].isin(rules) & ~acc['session'].isin(exclude)]
    out = {}
    for (rule, session, label), g in acc.groupby(['rule', 'session', 'label'], sort=True):
        out[(rule, session, str(label))] = g.sort_values('time').reset_index(drop=True)
    return out


def pick_faces(rows, n):
    """Indices of at most n rows: the earliest (it confirmed), then the highest scores, time order."""
    if len(rows) <= n:
        return list(range(len(rows)))
    rest = rows.drop(index=0).sort_values('score', ascending=False).index[: n - 1]
    return sorted([0] + list(rest))


def crop_box(x1, y1, x2, y2, w, h, margin=0.25):
    """Square crop box around a face box with a margin, clipped to the frame; None if too small."""
    s = max(x2 - x1, y2 - y1) * (1 + margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    c, d = int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
    return None if c - a < 4 or d - b < 4 else (a, b, c, d)


def tile(img, size=160):
    return np.full((size, size, 3), 60, np.uint8) if img is None else cv2.resize(img, (size, size))


def caption(img, lines):
    """Text lines in the top-left corner, white with a black outline."""
    for k, text in enumerate(lines):
        y = 14 + 14 * k
        cv2.putText(img, text, (3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
        cv2.putText(img, text, (3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return img


def sheet(face_tiles, gal_imgs, size=160):
    """face_tiles: list of (image or None, caption lines); gal_imgs: list of images. One image."""
    ncol = max(len(face_tiles), len(gal_imgs), 1)
    blank = np.zeros((size, size, 3), np.uint8)
    top = [caption(tile(i, size), c) for i, c in face_tiles]
    bot = [caption(tile(i, size), ['gallery %d' % (k + 1)]) for k, i in enumerate(gal_imgs)]
    pad = lambda r: np.hstack(r + [blank] * (ncol - len(r)))  # noqa: E731
    return np.vstack([pad(top), pad(bot)])


def pick_even(items, k):
    idx = np.unique(np.linspace(0, len(items) - 1, min(k, len(items))).round().astype(int))
    return [items[i] for i in idx]


def safe(text):
    return re.sub(r'[^A-Za-z0-9.-]+', '_', str(text))


def cut_faces(wanted):
    """wanted: {(log_dir, camera): [(key, frame, (x1, y1, x2, y2))]} -> {key: BGR crop}.
    One sequential read per video (seeking by frame number is not exact on every codec)."""
    out = {}
    for (log_dir, camera), items in wanted.items():
        try:
            video = json.loads((Path(log_dir) / f'{camera}.json').read_text())['video']
        except (OSError, KeyError, ValueError):
            continue
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            continue
        by_frame = {}
        for key, frame, box in items:
            by_frame.setdefault(int(frame), []).append((key, box))
        f, last = -1, max(by_frame)
        while f < last and cap.grab():
            f += 1
            if f in by_frame:
                ok, img = cap.retrieve()
                if not ok:
                    continue
                for key, box in by_frame[f]:
                    b = crop_box(*box, img.shape[1], img.shape[0])
                    if b:
                        out[key] = img[b[1]:b[3], b[0]:b[2]].copy()
        cap.release()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--accepted', default=f'{NEG}/accepted_all.csv')
    ap.add_argument('--mapping', default=f'{NEG}/mapping_base.csv')
    ap.add_argument('--index_csv', default='downloads/logs/index.csv', help='camera serial / name per clip')
    ap.add_argument('--manifest', default=f'{GAL}/manifest_src07.csv')
    ap.add_argument('--crop_root', default=CROP_ROOT)
    ap.add_argument('--rules', default='B1,B2')
    ap.add_argument('--exclude', default='2025-07-17 evening', help='comma list of sessions to leave out')
    ap.add_argument('--n_faces', type=int, default=8)
    ap.add_argument('--n_gallery', type=int, default=8)
    ap.add_argument('--out', default=NEG)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    acc = pd.read_csv(a.accepted, dtype={'label': str})
    cases = find_cases(acc, tuple(a.rules.split(',')), tuple(x for x in a.exclude.split(',') if x))
    mp = pd.read_csv(a.mapping)
    log_dir_of = {(r.session, r.camera): r.log_dir for r in mp.itertuples()}
    names = {}
    if a.index_csv and Path(a.index_csv).exists():
        ix = pd.read_csv(a.index_csv)
        names = {r.camera: (r.camera_serial, r.camera_name) for r in ix.itertuples()}
    man = pd.read_csv(a.manifest, dtype={'label': str})
    man = man[man.kept]
    logs = {}

    def face_row(session, camera, row):
        key = (log_dir_of[(session, camera)], camera)
        if key not in logs:
            logs[key] = pd.read_csv(Path(key[0]) / f'{camera}.csv')
        return key, logs[key].iloc[int(row)]

    picked, wanted = {}, {}
    for ck, rows in cases.items():
        idx = pick_faces(rows, a.n_faces)
        picked[ck] = idx
        for i in idx:
            r = rows.loc[i]
            key, lr = face_row(r.session, r.camera, r.row)
            if int(lr['frame']) != int(r.frame):
                raise ValueError(f'log row {r.row} of {r.camera} is frame {lr["frame"]}, not {r.frame}')
            wanted.setdefault(key, []).append(((ck, i), r.frame, (lr.x1, lr.y1, lr.x2, lr.y2)))
    crops = cut_faces(wanted)

    summary, seen = [], set()
    for ck, rows in cases.items():
        rule, session, label = ck
        name = f'fa_sheet_{safe(session)}_{safe(label)}'
        if name in seen:
            name += f'_{rule}'
        seen.add(name)
        tiles = []
        for i in picked[ck]:
            r = rows.loc[i]
            key, lr = face_row(r.session, r.camera, r.row)
            h = float(lr.y2 - lr.y1)
            serial, cname = names.get(r.camera, (str(r.camera).split('__')[0], ''))
            cam = cname if isinstance(cname, str) and cname else serial
            first = i == 0
            tiles.append((crops.get((ck, i)), [('FIRST ' if first else '') + f'cos {r.score:.3f}',
                                               f'vote {r.vote_ratio:.2f} h {h:.0f}px', str(cam)]))
            summary.append(dict(rule=rule, session=session, label=label, sheet=name + '.jpg', first=first,
                                camera=r.camera, camera_serial=serial, camera_name=cname if isinstance(cname, str) else '',
                                clip_time=float(lr.time_sec), session_time=r.time, frame=int(r.frame),
                                track_id=int(r.track_id), score=r.score, second_score=r.second_score,
                                vote_ratio=r.vote_ratio, face_h=h, face_w=float(lr.x2 - lr.x1),
                                n_accepted_in_case=len(rows)))
        paths = sorted(man[man.label == label].path)
        gimgs = [cv2.imread(f'{a.crop_root}/{p}') for p in pick_even(paths, a.n_gallery)] if paths else []
        img = sheet(tiles, gimgs)
        cv2.imwrite(str(out / (name + '.jpg')), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    df = pd.DataFrame(summary)
    df.to_csv(out / 'fa_cases.csv', index=False)

    body = []
    for (rule, session, label), g in df.groupby(['rule', 'session', 'label'], sort=False):
        f = g[g['first']].iloc[0]
        body.append(
            f'<h3>{html.escape(rule)} | {html.escape(session)} | claimed class_1 ID {html.escape(label)} | '
            f'{int(f.n_accepted_in_case)} accepted faces (sheet shows {len(g)})</h3>'
            f'<p>Top row: accepted faces cut from the video (first = confirming face). '
            f'Bottom row: gallery crops of the claimed ID.</p>'
            f'<img src="{html.escape(f.sheet)}"><br>'
            + g[['camera', 'clip_time', 'frame', 'track_id', 'score', 'second_score', 'vote_ratio', 'face_h', 'face_w']]
            .round(3).to_html(index=False))
    (out / 'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>False attendances</title>'
        '<body style="background:#222;color:#eee;font-family:sans-serif">'
        '<style>td,th{padding:2px 8px;border:1px solid #666}table{border-collapse:collapse}</style>'
        + ''.join(body))
    print(len(cases), 'cases ->', out)


if __name__ == '__main__':
    main()
