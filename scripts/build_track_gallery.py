"""Gallery from the labelled enroll tracks of a class (docs/confirmatory_protocol.md section 9).

Step 1 (source): every face of every labelled track of the enroll session (status empty, identity
non-empty; all cameras, UNIDENTIFIED included; roll-call clips never) that passes the good-track face
filter (aligned = 1, box width >= --min_width, norm > --min_norm) becomes one gallery vector.
Pseudo-path <identity>/<camera>__<track_id>__<row:06d>; the list is written in sorted path order.
  python scripts/build_track_gallery.py --class X --labels downloads/labels/X/labels.csv \
      --logs downloads/logs --enroll_session 2025-07-10_morning --index downloads/logs/index.csv \
      --out_dir downloads/confirmatory/X/gallery_src [--exclude_serial F90136126 ...] [--emb_root DIR]
  Writes embeddings.npy (float32), list.txt, faces.csv, summary.csv, removed_identities.txt (identities
  that lose all their faces to --exclude_serial; leave-camera-out roster).
  --landmarks: also landmarks.csv, the SCRFD landmarks of every source face found in its video frame
  (same crop and margin as extract.py), the input of clean_gallery --pose_csv (the optional pose gate).
Step 2: scripts/clean_gallery.py (unchanged).
Step 3 (index): kept rows of the manifest -> FAISS inner-product index + labels.pkl.
  python scripts/build_track_gallery.py --class X --from_manifest <dir>/manifest_v1.csv --out_dir <dir>
  The source embeddings and list are found through params_<version>.json (gallery_dir) next to the
  manifest, and checked against its embeddings_sha1; --src_dir overrides gallery_dir.
--emb_root: embeddings of another embedder, <emb_root>/<session>/<camera>.npy (scripts/reembed.py).
"""
import argparse
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

UNIDENTIFIED = 'UNIDENTIFIED'
CAMERA_OVERRIDES = ROOT / 'docs' / 'camera_overrides.csv'  # log_dir, camera, camera_serial, basis


def read_overrides(path=CAMERA_OVERRIDES):
    """{(session dir name, camera): serial} of the tracked camera override table (clips whose serial was
    found by looking at the frames; index.csv is not rewritten). No file: no overrides."""
    if not path or not Path(path).exists():
        return {}
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    return {(Path(r.log_dir).name, r.camera): r.camera_serial.strip() for r in df.itertuples()
            if r.camera_serial.strip()}


def clip_table(index_csv, overrides=CAMERA_OVERRIDES):
    """{(session dir name, camera): row dict} of index.csv (serial, roll_call, start, duration...); the
    serial of a clip in the override table (docs/camera_overrides.csv, or a path; None: no overrides)
    replaces the index value."""
    idx = pd.read_csv(index_csv, keep_default_na=False)
    ov = read_overrides(overrides)
    out = {}
    for r in idx.to_dict('records'):
        r['session_dir'] = Path(r['log_dir']).name
        r['roll_call'] = str(r['roll_call']).strip().lower() in ('1', 'true', 't', 'yes')
        r['serial'] = ov.get((r['session_dir'], str(r['camera']))) or r.get('camera_serial') or UNIDENTIFIED
        out[(r['session_dir'], str(r['camera']))] = r
    return out


def read_labels(path):
    """labels.csv -> DataFrame; the labelled (status empty, identity set) rows have .labelled True."""
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    for c in ('log_dir', 'camera', 'track_id', 'identity', 'status'):
        if c not in df:
            raise SystemExit(f'{path}: missing column {c}')
    df['log_dir'] = df.log_dir.map(lambda p: Path(p).name)
    df['track_id'] = df.track_id.astype(int)
    # the label tools write a blank status for a plain label; 'empty' is accepted too
    df['labelled'] = df.status.str.strip().isin(['', 'empty']) & (df.identity.str.strip() != '')
    return df


def source_faces(labels, logs, enroll_session, clips, exclude_serials=(), emb_root=None,
                 min_width=40, min_norm=20):
    """Returns (embeddings, faces DataFrame) of the labelled enroll tracks, sorted by path."""
    lab = labels[labels.labelled & (labels.log_dir == enroll_session)]
    emb_dir = (Path(emb_root) if emb_root else Path(logs)) / enroll_session
    rows, embs = [], []
    for camera, g in lab.groupby('camera'):
        clip = clips.get((enroll_session, camera), {})
        if clip.get('roll_call'):
            continue
        serial = clip.get('serial', UNIDENTIFIED)
        if serial in exclude_serials:
            continue
        faces = pd.read_csv(Path(logs) / enroll_session / f'{camera}.csv')
        if not (emb_dir / f'{camera}.npy').exists():
            raise SystemExit(f'{emb_dir / (camera + ".npy")} missing: re-embed the clip first')
        emb = np.load(emb_dir / f'{camera}.npy').astype(np.float32)
        if len(faces) != len(emb):
            raise SystemExit(f'{camera}: {len(faces)} rows but {len(emb)} embeddings')
        ident = dict(zip(g.track_id, g.identity.str.strip()))
        ok = ((faces.aligned == 1) & (faces.x2 - faces.x1 >= min_width) & (faces.norm > min_norm)
              & faces.track_id.isin(ident))
        for i in np.flatnonzero(ok.to_numpy()):
            t = int(faces.track_id[i])
            rows.append(dict(path=f'{ident[t]}/{camera}__{t}__{i:06d}', identity=ident[t],
                             camera=camera, serial=serial, track_id=t, row=int(i), frame=int(faces.frame[i]),
                             x1=float(faces.x1[i]), y1=float(faces.y1[i]), x2=float(faces.x2[i]),
                             y2=float(faces.y2[i])))
            embs.append(emb[i])
    if not rows:
        return np.zeros((0, 512), np.float32), pd.DataFrame(
            columns=['path', 'identity', 'camera', 'serial', 'track_id', 'row', 'frame', 'x1', 'y1', 'x2', 'y2'])
    df = pd.DataFrame(rows)
    order = np.argsort(df.path.to_numpy(), kind='stable')
    return np.asarray(embs, np.float32)[order], df.iloc[order].reset_index(drop=True)


def source_landmarks(faces, clips, session, aligner=None):
    """SCRFD landmark table (scripts/face_pose.py TABLE_COLS) of the source faces, read from the source
    videos: the logs keep only aligned and norm, and tracks have no crop images. The pose gate of
    clean_gallery (--pose_csv) uses it."""
    import face_pose
    frames = []
    for camera, g in faces.groupby('camera'):
        video = Path(clips[(session, camera)]['video_path'])
        video = video if video.is_absolute() else ROOT / video
        if not video.exists():
            raise SystemExit(f'source video of {camera} not found: {video}')
        print(f'landmarks {camera}: {len(g)} faces', flush=True)
        frames.append(face_pose.video_landmarks(video, g[['path', 'frame', 'x1', 'y1', 'x2', 'y2']], aligner=aligner))
    return pd.concat(frames, ignore_index=True).set_index('path').loc[faces.path].reset_index()


def build_source(a):
    clips = clip_table(a.index, a.camera_overrides)
    labels = read_labels(a.labels)
    emb, faces = source_faces(labels, a.logs, a.enroll_session, clips, set(a.exclude_serial or ()),
                              a.emb_root, a.min_width, a.min_norm)
    if not len(faces):
        print('no gallery faces: no labelled enroll tracks pass the filter', file=sys.stderr)
        sys.exit(3)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'embeddings.npy', emb)
    (out / 'list.txt').write_text('\n'.join(faces.path) + '\n')
    faces.to_csv(out / 'faces.csv', index=False)
    if a.landmarks:
        source_landmarks(faces, clips, a.enroll_session).to_csv(out / 'landmarks.csv', index=False,
                                                                 float_format='%.3f')
    elif a.landmarks_csv:  # a table computed before (same faces: same paths); the pose gate reads it
        tab = pd.read_csv(a.landmarks_csv)
        miss = set(faces.path) - set(tab.path)
        if miss:
            raise SystemExit(f'{a.landmarks_csv} lacks {len(miss)} source faces, e.g. {sorted(miss)[0]}')
        tab.set_index('path').loc[faces.path].reset_index().to_csv(out / 'landmarks.csv', index=False,
                                                                     float_format='%.3f')
    summ = faces.groupby(['identity', 'serial']).size().rename('faces').reset_index()
    summ.to_csv(out / 'summary.csv', index=False)
    enrolled = set(labels[labels.labelled & (labels.log_dir == a.enroll_session)].identity.str.strip())
    removed = sorted(enrolled - set(faces.identity))
    (out / 'removed_identities.txt').write_text(''.join(f'{i}\n' for i in removed))
    print(f'{a.cls}: {len(faces)} faces, {faces.identity.nunique()} identities, '
          f'{len(removed)} removed by --exclude_serial -> {out}')


def build_index(a):
    import faiss
    from analysis.replay import Gallery
    man_path = Path(a.from_manifest)
    version = re.fullmatch(r'manifest_(.+)\.csv', man_path.name)
    if not version:
        raise SystemExit('--from_manifest must be manifest_<version>.csv')
    version = version.group(1)
    if a.same_faces and not a.src_dir:
        raise SystemExit('--same_faces needs --src_dir (the other embedder\'s source folder)')
    man = pd.read_csv(man_path, keep_default_na=False)
    if a.same_faces:
        src = Path(a.src_dir)
        emb = np.load(src / 'embeddings.npy')
    else:
        params = json.loads((man_path.parent / f'params_{version}.json').read_text())
        src = Path(a.src_dir or params['gallery_dir'])
        emb = np.load(src / 'embeddings.npy')
        sha = hashlib.sha1(np.ascontiguousarray(emb).tobytes()).hexdigest()
        if sha != params['embeddings_sha1']:
            raise SystemExit(f'{src}/embeddings.npy is not the file that was cleaned (sha1 differs)')
    paths = [p for p in (src / 'list.txt').read_text().splitlines() if p.strip()]
    if a.same_faces and (len(emb) != len(paths) or set(paths) != set(man.path) or len(set(paths)) != len(paths)):
        raise SystemExit(f'{man_path} and {src}/list.txt are not the same faces: a baseline gallery must reuse '
                         'embedder A\'s kept-face manifest on exactly its faces')
    pos = {p: i for i, p in enumerate(paths)}
    kept = man[man.kept.astype(str).str.lower() == 'true']
    rows = [pos[p] for p in kept.path]  # manifest order = clean() order; row index by path
    gal = Gallery.from_arrays(emb[rows], list(kept.label))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(gal.index, str(out / 'index.faiss'))
    with open(out / 'labels.pkl', 'wb') as f:
        pickle.dump([str(x) for x in gal.labels], f)
    kept.label.value_counts().sort_index().rename('vectors').rename_axis('identity').reset_index() \
        .to_csv(out / 'gallery_vectors.csv', index=False)
    print(f'{a.cls}: {gal.index.ntotal} vectors, {kept.label.nunique()} identities -> {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--class', dest='cls', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--labels')
    ap.add_argument('--logs', default='downloads/logs')
    ap.add_argument('--enroll_session')
    ap.add_argument('--index', default='downloads/logs/index.csv')
    ap.add_argument('--camera_overrides', default=str(CAMERA_OVERRIDES),
                    help='camera serials of clips that index.csv lacks (default docs/camera_overrides.csv)')
    ap.add_argument('--exclude_serial', nargs='*', help='camera serials left out (leave-camera-out)')
    ap.add_argument('--emb_root', help='other embedder: <emb_root>/<session>/<camera>.npy')
    ap.add_argument('--min_width', type=float, default=40)
    ap.add_argument('--min_norm', type=float, default=20)
    ap.add_argument('--landmarks', action='store_true',
                    help='also write landmarks.csv (SCRFD on the source video frames) for the pose gate of clean_gallery')
    ap.add_argument('--landmarks_csv', help='use this landmark table (e.g. of the embedder-A run) instead of --landmarks')
    ap.add_argument('--from_manifest', help='manifest_<version>.csv of clean_gallery: write index.faiss')
    ap.add_argument('--src_dir', help='with --from_manifest: folder of embeddings.npy and list.txt')
    ap.add_argument('--same_faces', action='store_true',
                    help='with --from_manifest and --src_dir: the manifest was made with another embedder on the '
                    'same faces (baselines): skip the sha1 check, require the same face list')
    a = ap.parse_args(argv)
    if a.from_manifest:
        build_index(a)
    else:
        if not (a.labels and a.enroll_session):
            ap.error('--labels and --enroll_session are needed to build the source')
        build_source(a)


if __name__ == '__main__':
    main()
