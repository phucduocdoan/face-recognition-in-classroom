"""Rebuilds the lost paper gallery of class_1 (15/07 evening) and labels the test tracks.

The paper's gallery list was lost. The labelled crops (one folder per ID, 110,492 crops) came
from every evening clip, test clips included, so they cannot be used as they are. Stages:

  gallery  crop -> source clip: each crop gets the clip whose log has, at the crop's frame number,
           the face with the highest cosine (crop embeddings = the index built from the crop folder,
           same order as core.embedder.process_folder: sorted label dirs, sorted files).
           Keep crops with cosine > --thr from the paper's gallery clips (GALLERY_CLIPS), run
           scripts/clean_gallery.py (4 steps), drop --exclude_ids (latecomer), write the FAISS index.
           Crops with cosine <= thr have an ambiguous source and are left out, so no test-clip
           crop can enter the gallery.
  tracks   label log rows: a row gets the label of the crop matched to it (same clip and frame,
           cosine > --thr, greedy by cosine, one crop per row and one row per crop). A track gets
           an identity if >= 2 labelled faces and >= 80 % of them agree (paper rule).
  check    replay paper_b2 on the splits (calib, T07, T06, T02) with the rebuilt gallery and ask,
           for each confirmation, whether the face that caused it (the first accepted face of that
           ID, B2 confirms on one face) comes from a track labelled with that identity.
  all      the three stages.

Deterministic: no randomness, ties go to the lowest index. CPU only.
Example: python scripts/reconstruct_gallery.py all
"""
import argparse
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

# The paper's gallery clips (44.5 min, Table 2): CAM_07 x8, CAM_06 x2, CAM_03 x1.
GALLERY_CLIPS = ('CAM_07__184848.927', 'CAM_07__184906.152', 'CAM_07__190456.214',
                 'CAM_07__191602.554', 'CAM_07__192125.825', 'CAM_07__193505.783',
                 'CAM_07__194007.339', 'CAM_07__194510.246', 'CAM_06__185410.893',
                 'CAM_06__191005.100', 'CAM_03__185719.212')
# Evaluation splits of 15/07 evening: log (camera) -> split.
SPLIT_OF = {'CAM_07__195019.394': 'calib', 'CAM_07__195523.468': 'calib',
            'CAM_07__200028.932': 'T07', 'CAM_07__200529.369': 'T07',
            'CAM_06__192643.635': 'T06', 'CAM_02__185944.939': 'T02'}
PAPER = {'T07': (16, 16), 'T06': (11, 12), 'T02': (5, 7)}  # (confirmed, labelled present)
D = 'downloads'
GAL_DIR = f'{D}/drive_videos_2/extracted/fusion_face_label_class_1'


# ---------------------------------------------------------------- crops and logs
def list_crops(crop_dir):
    """(paths relative to crop_dir, labels, frame numbers) in core.embedder.process_folder order."""
    paths, labels = [], []
    for lab in sorted(os.listdir(crop_dir)):
        d = Path(crop_dir) / lab
        if d.is_dir():
            for p in sorted(d.glob('*.*')):
                paths.append(f'{lab}/{p.name}')
                labels.append(lab)
    frames = np.array([int(p.rsplit('_frame_', 1)[1].split('.')[0]) for p in paths], dtype=int)
    return paths, labels, frames


def load_clip_logs(log_dir):
    """{clip: (faces DataFrame, float32 embeddings)} for every log in log_dir, sorted by name."""
    out = {}
    for c in sorted(p.stem for p in Path(log_dir).glob('*.csv')):
        out[c] = (pd.read_csv(Path(log_dir) / f'{c}.csv'),
                  np.load(Path(log_dir) / f'{c}.npy').astype(np.float32))
    return out


def match_crops(E, frames, logs):
    """Best source clip per crop. Returns (clip names, best cos, second-best cos), -1 if none.

    For every clip and every crop whose frame number occurs in the clip's log, the score is the
    max cosine to the faces of that frame; the clip with the highest score wins.
    """
    names = list(logs)
    best = np.full(len(E), -1.0)
    second = np.full(len(E), -1.0)
    arg = np.full(len(E), -1)
    by_frame = defaultdict(list)
    for i, f in enumerate(frames):
        by_frame[int(f)].append(i)
    for ci, c in enumerate(names):
        df, X = logs[c]
        for f, g in df.groupby('frame').groups.items():
            ii = by_frame.get(int(f))
            if not ii:
                continue
            ii = np.asarray(ii)
            s = (E[ii] @ X[np.asarray(g)].T).max(1)
            better = s > best[ii]
            second[ii] = np.where(better, best[ii], np.maximum(second[ii], s))
            arg[ii] = np.where(better, ci, arg[ii])
            best[ii] = np.where(better, s, best[ii])
    return [names[a] if a >= 0 else '' for a in arg], best, second


def crop_source_table(paths, labels, frames, E, logs):
    clip, best, second = match_crops(E, frames, logs)
    return pd.DataFrame({'path': paths, 'label': labels, 'frame': frames, 'clip': clip,
                         'cos': best, 'cos2': second})


def read_crop_embeddings(index_path, labels_path, labels):
    import faiss
    idx = faiss.read_index(str(index_path))
    with open(labels_path, 'rb') as f:
        saved = [str(x) for x in pickle.load(f)]
    if saved != list(labels):
        raise SystemExit('crop labels.pkl does not match the crop folder order '
                         f'({len(saved)} vs {len(labels)}); the index was built from another folder')
    return idx.reconstruct_n(0, idx.ntotal)


# ---------------------------------------------------------------- stage gallery
def select_gallery(src, clips, thr):
    """Boolean mask of crops from the gallery clips with cosine > thr."""
    return (src['clip'].isin(set(clips)) & (src['cos'] > thr)).to_numpy()


def build_faiss(manifest, E, paths, exclude_ids):
    """(embeddings, labels) of kept crops of the manifest, without exclude_ids."""
    k = manifest[manifest.kept & ~manifest.label.isin([str(x) for x in exclude_ids])]
    pos = {p: i for i, p in enumerate(paths)}
    return E[[pos[p] for p in k.path]].astype(np.float32), [str(x) for x in k.label]


def stage_gallery(a):
    import faiss
    import clean_gallery
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths, labels, frames = list_crops(a.crop_dir)
    E = read_crop_embeddings(a.crop_index, a.crop_labels, labels)
    src = crop_source_table(paths, labels, frames, E, load_clip_logs(a.logs))
    src.to_csv(out / 'crop_source.csv', index=False)
    m = select_gallery(src, a.gallery_clips, a.thr)
    print(f'crop_source: {len(src)} crops, {int((src["cos"] > a.thr).sum())} with cos > {a.thr}, '
          f'{int(m.sum())} from the {len(a.gallery_clips)} gallery clips')
    v = a.version
    np.save(out / f'emb_{v}.npy', E[m])
    sel = [p for p, k in zip(paths, m) if k]
    (out / f'list_{v}.txt').write_text('\n'.join(sel) + '\n')
    clean_gallery.main(['--gallery_dir', a.crop_dir, '--embeddings', str(out / f'emb_{v}.npy'),
                        '--list', str(out / f'list_{v}.txt'), '--out_dir', str(out), '--version', v])
    man = pd.read_csv(out / f'manifest_{v}.csv', dtype={'label': str})
    X, lab = build_faiss(man, E[m], sel, a.exclude_ids)
    idx = faiss.IndexFlatIP(X.shape[1])
    idx.add(X)
    faiss.write_index(idx, str(out / f'gallery_{v}.faiss'))
    with open(out / f'gallery_{v}_labels.pkl', 'wb') as f:
        pickle.dump(lab, f)
    print(f'gallery_{v}: {idx.ntotal} vectors, {len(set(lab))} IDs '
          f'(excluded {a.exclude_ids}), per ID min/median/max '
          f'{pd.Series(lab).value_counts().agg(["min", "median", "max"]).tolist()}')


# ---------------------------------------------------------------- stage tracks
def label_rows(src, E, logs, clips, thr):
    """Row labels: DataFrame(camera, row, label, cos) for rows that matched a crop.

    Per clip, the crops whose source clip is that clip (cos > thr) are matched to the rows of
    their frame by descending cosine, each crop and each row used once.
    """
    out = []
    for c in clips:
        df, X = logs[c]
        crops = src[(src['clip'] == c) & (src['cos'] > thr)]
        rows_of = df.groupby('frame').indices
        for f, g in crops.groupby('frame'):
            r = rows_of.get(int(f))
            if r is None:
                continue
            ci = g.index.to_numpy()
            S = E[ci] @ X[r].T
            while S.size and S.max() > thr:
                i, j = np.unravel_index(np.argmax(S), S.shape)
                out.append((c, int(r[j]), str(src.label[ci[i]]), float(S[i, j])))
                S[i, :] = -2
                S[:, j] = -2
    return pd.DataFrame(out, columns=['camera', 'row', 'label', 'cos'])


def label_tracks(logs, rows, clips, min_faces=2, min_frac=0.8):
    """One row per (camera, track): labelled-face counts and the identity by the paper rule."""
    out = []
    lab = {c: g.groupby('row').label.first() for c, g in rows.groupby('camera')}
    for c in clips:
        df = logs[c][0]
        tl = lab.get(c, pd.Series(dtype=str)).reindex(np.arange(len(df)))
        tl.index = df.index
        for t, g in df.groupby('track_id'):
            labs = tl.loc[g.index].dropna()
            vc = labs.value_counts()
            top, n_top = (sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[0]
                          if len(vc) else ('', 0))
            frac = n_top / len(labs) if len(labs) else 0.0
            ident = top if len(labs) >= min_faces and frac >= min_frac else ''
            out.append((c, int(t), len(g), len(labs), top, n_top, round(frac, 4), ident,
                        float(g.time_sec.min()), float(g.time_sec.max())))
    return pd.DataFrame(out, columns=['camera', 'track_id', 'n_rows', 'n_labelled', 'top_label',
                                      'n_top', 'frac', 'identity', 't_first', 't_last'])


def stage_tracks(a):
    out = Path(a.out)
    paths, labels, frames = list_crops(a.crop_dir)
    E = read_crop_embeddings(a.crop_index, a.crop_labels, labels)
    logs = load_clip_logs(a.logs)
    src = pd.read_csv(out / 'crop_source.csv', dtype={'label': str}, keep_default_na=False)
    if list(src.path) != paths:
        raise SystemExit('crop_source.csv does not match the crop folder; run stage gallery')
    clips = list(SPLIT_OF)
    rows = label_rows(src, E, logs, clips, a.thr)
    rows.to_csv(out / 'row_labels.csv', index=False)
    tr = label_tracks(logs, rows, clips)
    tr.to_csv(out / 'track_labels.csv', index=False)
    n = len(tr)
    print(f'rows labelled {len(rows)} of {sum(len(logs[c][0]) for c in clips)}; '
          f'tracks {n}, with identity {int((tr.identity != "").sum())}')
    return tr


# ---------------------------------------------------------------- stage check
def make_mapping(src_mapping, out_csv):
    mp = pd.read_csv(src_mapping)
    mp = mp[mp.camera.isin(SPLIT_OF)].copy()
    mp['session'] = mp.camera.map(SPLIT_OF)
    mp.to_csv(out_csv, index=False)


def trace_confirmations(res, acc, tracks, enrolled):
    """Per session and confirmed ID: was the confirming face on a track labelled with that ID?

    res: replay result (rows camera == 'ALL'), acc: accepted faces, tracks: track_labels.
    The confirming face is the earliest accepted face of the ID in the session (rule B2 confirms
    on one accepted face, so that face is the cause). Also counts all accepted faces of the ID by
    the identity of their track: same ID, another ID, or no identity.
    """
    ident = {(r.camera, r.track_id): r.identity for r in tracks.itertuples()}
    acc = acc.assign(track_identity=[ident.get((c, t), '') or '' for c, t in
                                     zip(acc.camera, acc.track_id)])
    cam_split = SPLIT_OF
    present = {}
    for r in tracks.itertuples():
        if r.identity:
            present.setdefault(cam_split[r.camera], set()).add(r.identity)
    det, summ = [], []
    for r in res[res.camera == 'ALL'].itertuples():
        s = r.session
        conf = [x for x in str(r.confirmed_ids).split(';') if x and x != 'nan']
        pres = {x for x in present.get(s, set()) if x in enrolled}
        for lab in conf:
            g = acc[(acc.session == s) & (acc.label == lab)].sort_values(['time', 'camera', 'row'])
            f = g.iloc[0]
            det.append(dict(session=s, label=lab, present=lab in pres,
                            first_camera=f.camera, first_track=int(f.track_id),
                            first_time=float(f.time), first_track_identity=f.track_identity,
                            first_correct=f.track_identity == lab,
                            n_accepted=len(g), n_same_id=int((g.track_identity == lab).sum()),
                            n_other_id=int(((g.track_identity != lab) & (g.track_identity != '')).sum()),
                            n_no_identity=int((g.track_identity == '').sum())))
        d = pd.DataFrame([x for x in det if x['session'] == s])
        summ.append(dict(
            session=s, confirmed=len(conf),
            confirmed_present=sum(x in pres for x in conf), confirmed_not_present=sum(x not in pres for x in conf),
            present=len(pres), present_missed=len(pres - set(conf)),
            present_incl_unenrolled=len(present.get(s, set())),
            first_correct=int(d.first_correct.sum()) if len(d) else 0,
            first_wrong_id=int(((d.first_track_identity != d.label) & (d.first_track_identity != '')).sum()) if len(d) else 0,
            first_no_identity=int((d.first_track_identity == '').sum()) if len(d) else 0,
            any_same_id=int((d.n_same_id > 0).sum()) if len(d) else 0,
            majority_same_id=int((d.n_same_id > d.n_other_id).sum()) if len(d) else 0,
            not_present_ids=';'.join(sorted(x for x in conf if x not in pres)),
            missed_ids=';'.join(sorted(pres - set(conf)))))
    return pd.DataFrame(det), pd.DataFrame(summ)


def stage_check(a):
    from analysis.replay import Gallery, param_points, read_entries, replay
    from config.settings import PRESETS
    out = Path(a.out)
    mapping = out / 'mapping_split.csv'
    if a.sanity_mapping:
        make_mapping(a.sanity_mapping, mapping)
    p = dict(PRESETS[a.preset])
    grid = {k: [v] for k, v in p.items() if k != 'rule'}
    gal = Gallery.from_files(out / f'gallery_{a.version}.faiss', out / f'gallery_{a.version}_labels.pkl')
    pts = param_points([p['rule']], {**dict(d_min=[1.0], n_min=[1], min_gap=[0.0]), **grid})
    if p['rule'] != 'B2' or p.get('n_min', 1) != 1:
        raise SystemExit('check traces the single confirming face; use rule B2')
    acc = []
    res = replay(gal, read_entries(mapping=mapping), pts, accepted_out=acc)
    res.to_csv(out / 'b2_split.csv', index=False)
    acc = pd.concat(acc, ignore_index=True)
    acc.to_csv(out / 'b2_split_accepted.csv', index=False)
    tracks = pd.read_csv(out / 'track_labels.csv', dtype={'identity': str, 'top_label': str},
                         keep_default_na=False)
    det, summ = trace_confirmations(res, acc, tracks, set(gal.labels))
    det.to_csv(out / 'identity_correct.csv', index=False)
    summ.to_csv(out / 'identity_correct_summary.csv', index=False)
    print(summ.to_string(index=False))
    for s, (pc, pp) in PAPER.items():
        r = summ[summ.session == s]
        if len(r):
            r = r.iloc[0]
            print(f'{s}: confirmed {r.confirmed} ({r.confirmed_present} present, '
                  f'{r.confirmed_not_present} not), present {r.present} (+{r.present_incl_unenrolled - r.present} '
                  f'unenrolled); paper {pc} confirmed / {pp} present')


# ---------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('stage', choices=['gallery', 'tracks', 'check', 'all'])
    ap.add_argument('--crop_dir', default=str(ROOT / GAL_DIR))
    ap.add_argument('--crop_index', default=str(ROOT / D / 'gallery/class_1_all/index.faiss'))
    ap.add_argument('--crop_labels', default=str(ROOT / D / 'gallery/class_1_all/labels.pkl'))
    ap.add_argument('--logs', default=str(ROOT / D / 'logs/2025-07-15_evening'))
    ap.add_argument('--out', default=str(ROOT / D / 'results/gallery_source'))
    ap.add_argument('--version', default='src07')
    ap.add_argument('--thr', type=float, default=0.7, help='min crop-to-face cosine')
    ap.add_argument('--gallery_clips', default=','.join(GALLERY_CLIPS))
    ap.add_argument('--exclude_ids', default='37', help='comma list (latecomer, not enrolled)')
    ap.add_argument('--preset', default='paper_b2')
    ap.add_argument('--sanity_mapping', help='mapping.csv with offsets; (re)writes mapping_split.csv')
    a = ap.parse_args(argv)
    a.gallery_clips = [c for c in a.gallery_clips.split(',') if c]
    a.exclude_ids = [c for c in a.exclude_ids.split(',') if c]
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    if a.stage in ('gallery', 'all'):
        stage_gallery(a)
    if a.stage in ('tracks', 'all'):
        stage_tracks(a)
    if a.stage in ('check', 'all'):
        stage_check(a)


if __name__ == '__main__':
    main()
