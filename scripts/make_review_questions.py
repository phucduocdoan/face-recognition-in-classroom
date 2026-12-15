"""Builds downloads/review/questions.json (+ images under downloads/review/img) for tools/review_hub.

  CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/make_review_questions.py [--no_images]
Reads existing results only; writes nothing outside downloads/review. Question format (also usable by hand,
or put extra files named downloads/review/questions_*.json next to it; the hub reads them all):
  {"id": str (unique), "group": heading, "text": question,
   "images": [{"src": path relative to downloads/ (under review/, results/ or labels/), "caption": str}],
   "options": [{"value": str, "label": str}]}
Sets: (1) one question per track of results/gallery_source/inspect_id30_id18.jpg (track strips re-cut from the
source video with the logic of inspect_sheet.py.txt), (2) one per track row of the xsession_1707 sheets,
(3) one per false-accept sheet of results/negative. Questions whose images cannot be made are skipped with a message.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DL = Path('downloads')
GAL = DL / 'results/gallery_source'
CROP_ROOT = DL / 'drive_videos_2/extracted/fusion_face_label_class_1'
REVIEW = DL / 'review'
INSPECT_LOGS = DL / 'logs/2025-07-15_evening'
INSPECT_IDS = ['30', '6', '37', '18']
INSPECT_TRACKS = [('CAM_07__200028.932', 4), ('CAM_07__200028.932', 2350), ('CAM_07__200028.932', 2927),
                  ('CAM_07__200028.932', 543), ('CAM_07__195523.468', 2390), ('CAM_07__195019.394', 176),
                  ('CAM_06__192643.635', 588), ('CAM_07__195523.468', 1636), ('CAM_07__195019.394', 742)]
S = 128


def opts(*pairs):
    return [{'value': v, 'label': l} for v, l in pairs]


YNU = opts(('yes', 'Đúng'), ('no', 'Không'), ('unsure', 'Không rõ'))


def strip(imgs, size=S):
    """Images (None allowed) -> one horizontal strip image; None if no image at all."""
    import cv2
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return None
    return np.hstack([cv2.resize(i, (size, size)) for i in imgs])


def pick_even(items, k):
    idx = np.unique(np.linspace(0, len(items) - 1, min(k, len(items))).round().astype(int))
    return [items[i] for i in idx]


def gallery_strip(man, label, k=10):
    import cv2
    paths = sorted(man[man.label == str(label)].path)
    return strip([cv2.imread(str(CROP_ROOT / p)) for p in pick_even(paths, k)]) if paths else None


def video_track_strip(cam, tid, k=8):
    """Face crops of one track cut from the source video (logic of inspect_sheet.py.txt)."""
    import cv2
    df = pd.read_csv(INSPECT_LOGS / f'{cam}.csv')
    meta = json.load(open(INSPECT_LOGS / f'{cam}.json'))
    r = df[df.track_id == tid]
    if r.empty or not os.path.exists(meta['video']):
        return None
    r = r.iloc[np.linspace(0, len(r) - 1, min(k, len(r))).astype(int)]
    cap = cv2.VideoCapture(meta['video'])
    out = []
    for _, x in r.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(x.frame) - 1)
        ok, f = cap.read()
        if not ok:
            continue
        w, h = x.x2 - x.x1, x.y2 - x.y1
        x1, y1 = int(max(0, x.x1 - .2 * w)), int(max(0, x.y1 - .2 * h))
        out.append(f[y1:int(x.y2 + .2 * h), x1:int(x.x2 + .2 * w)])
    return strip(out)


def save(img, rel):
    import cv2
    p = DL / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return rel


def q_inspect(man, images=True):
    out = []
    gal = {}
    for i in INSPECT_IDS:
        g = gallery_strip(man, i) if images else None
        if g is not None:
            gal[i] = save(g, f'review/img/gal_{i}.jpg')
    for cam, tid in INSPECT_TRACKS:
        s = video_track_strip(cam, tid) if images else None
        if s is None:
            print('skip (no video or track):', cam, tid)
            continue
        ims = [{'src': save(s, f'review/img/inspect_{cam}_{tid}.jpg'), 'caption': f'Track: {cam} #{tid}'}]
        ims += [{'src': gal[i], 'caption': f'Gallery ID {i}'} for i in INSPECT_IDS if i in gal]
        out.append({'id': f'inspect_{cam}_{tid}', 'group': 'Track nào là ai? (lớp 15/07 tối)',
                    'text': 'Track này là ai?', 'images': ims,
                    'options': opts(*[(i, f'ID {i}') for i in INSPECT_IDS], ('other', 'người khác'), ('unsure', 'không rõ'))})
    return out


def q_xsession(man, matches, images=True):
    """One question per track row of the sheets (top_rank > 0, same rows as sheet_<ID>.jpg)."""
    out = []
    xs = 'results/xsession_1707'
    for _, r in matches[matches.top_rank > 0].sort_values(['best_id', 'top_rank'], key=lambda c: c.astype(float)).iterrows():
        i = str(int(r.best_id))
        name = f"{r.log_dir}__{r.camera}__{r.track_id}"
        crops = [f'{xs}/track_crops/{name}__{k}.jpg' for k in range(6)]
        crops = [c for c in crops if (DL / c).exists()]
        if not crops:
            print('skip (no crops):', name)
            continue
        ims = []
        if images:
            import cv2
            g = gallery_strip(man, i)
            if g is not None:
                ims.append({'src': save(g, f'review/img/gal_{i}.jpg'), 'caption': f'Gallery SV ID {i} (lớp 15/07 tối)'})
            s = strip([cv2.imread(str(DL / c)) for c in crops])
            ims.append({'src': save(s, f'review/img/xs_{i}_{name}.jpg'),
                        'caption': f"Track 17/07 tối: {r.camera} #{r.track_id}, cos {r.best_cos:.3f}"})
        else:
            ims = [{'src': c, 'caption': ''} for c in crops[:1]]
        out.append({'id': f'xs_{i}_{name}', 'group': 'SV lớp 15/07 tối có đi học tối 17/07 không?',
                    'text': f'Có đúng là SV ID {i} của lớp 15/07 tối đi học buổi tối 17/07 không?',
                    'images': ims, 'options': YNU})
    return out


def q_fa(cases):
    out = []
    for sheet, g in cases.groupby('sheet', sort=True):
        i = str(g.label.iloc[0])
        out.append({'id': f'fa_{Path(sheet).stem}', 'group': 'Nhận nhầm? (kiểm tra âm tính)',
                    'text': f'Mặt ở hàng trên có phải SV ID {i} (ảnh gallery hàng dưới) không?',
                    'images': [{'src': f'results/negative/{sheet}', 'caption': f'{g.session.iloc[0]}, ID {i}'}],
                    'options': opts(('same', 'Đúng là SV đó'), ('other', 'Người khác'), ('unsure', 'Không rõ'))})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--no_images', action='store_true', help='do not (re)make strips; skips the inspect set')
    a = ap.parse_args(argv)
    man = pd.read_csv(GAL / 'manifest_src07.csv', dtype={'label': str})
    man = man[man.kept]
    qs = q_inspect(man, not a.no_images)
    qs += q_xsession(man, pd.read_csv(DL / 'results/xsession_1707/matches.csv', dtype={'best_id': str}), not a.no_images)
    qs += q_fa(pd.read_csv(DL / 'results/negative/fa_cases.csv', dtype={'label': str}))
    REVIEW.mkdir(parents=True, exist_ok=True)
    (REVIEW / 'questions.json').write_text(json.dumps(qs, ensure_ascii=False, indent=1))
    ids = [q['id'] for q in qs]
    assert len(ids) == len(set(ids)), 'duplicate question ids'
    print(len(qs), 'questions ->', REVIEW / 'questions.json')


if __name__ == '__main__':
    main()
