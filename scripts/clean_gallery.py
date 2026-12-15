"""Four-step gallery cleaning from the paper (Sec 3.3), as a manifest. Never touches the crops.

Input: a gallery folder <label>/<crop>.jpg and precomputed embeddings (--embeddings .npy plus
--list, one crop path per line, relative to --gallery_dir or absolute, same row order). With
--compute the embeddings are made on the CPU with core.embedder and saved next to the manifest.

Steps, applied per identity in this order (each sees only the survivors of the previous one):
  1 near-duplicates: crops sorted by path; a crop is dropped when its cosine to an already kept
    crop is >= --dup_thr (0.8).
  2 outliers: drop crops whose cosine to the (re-normalised) mean of the survivors is
    < --outlier_thr (0.2).
  3 cap: keep --max_per_id (1000) crops by farthest-point sampling (start = crop nearest the
    mean, then repeatedly the crop with the smallest max-cosine to the selected set).
  4 mislabels: medoid = crop with the highest mean cosine to its identity's survivors. Drop a crop
    if a different identity's medoid is closer than its own, or its cosine to its own medoid is
    below min(--mislabel_abs (0.3), the --mislabel_pct (2nd) percentile of its identity).
Ties: lowest index in the path-sorted order. No randomness is used.

Optional step 0, off by default (--pose_csv): a pose gate that drops crops whose face is not
usable (no SCRFD landmarks, low landmark score, strong yaw, or squashed eye-mouth height, see
scripts/face_pose.py) before the four steps. Without the option nothing changes (outputs are
byte for byte the same); with it the step counts get a 'pose' row/column and params_<version>.json
the gate values.

Outputs in --out_dir: manifest_<version>.csv, step_counts_<version>.csv, params_<version>.json
and, with --symlink, kept_<version>/<label>/<crop> symlinks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

STEPS = ['dedup', 'outlier', 'cap', 'mislabel']
MANIFEST_COLS = ['path', 'label', 'kept', 'dropped_step', 'reason', 'dup_of', 'max_cos_to_kept',
                 'cos_to_mean', 'fps_rank', 'cos_own_medoid', 'cos_best_other_medoid',
                 'best_other_label']


def unit(x):
    """Row-normalise to float32 unit vectors."""
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def step_dedup(e, thr):
    """Greedy near-duplicate removal in index order. Returns (keep mask, dup_of, max cos)."""
    n = len(e)
    keep = np.zeros(n, bool)
    dup_of = np.full(n, -1)
    maxcos = np.full(n, np.nan, np.float32)
    kept = []
    buf = np.empty_like(e)  # embeddings of the kept rows, filled in order (no per-step copy)
    for i in range(n):
        if kept:
            s = buf[:len(kept)] @ e[i]
            j = int(np.argmax(s))
            maxcos[i] = s[j]
            if s[j] >= thr:
                dup_of[i] = kept[j]
                continue
        keep[i] = True
        buf[len(kept)] = e[i]
        kept.append(i)
    return keep, dup_of, maxcos


def step_outlier(e, thr):
    """Cosine to the mean direction; returns (keep mask, cosines)."""
    cos = e @ unit(e.mean(0))
    return cos >= thr, cos


def step_cap(e, cap):
    """Farthest-point sampling of at most cap rows. Returns (keep mask, rank (-1 = unselected))."""
    n = len(e)
    rank = np.full(n, -1)
    if n <= cap:
        rank[:] = np.arange(n)
        return np.ones(n, bool), rank
    first = int(np.argmax(e @ unit(e.mean(0))))
    sel = [first]
    best = e @ e[first]  # max cosine to the selected set
    for _ in range(cap - 1):
        best_masked = best.copy()
        best_masked[sel] = np.inf
        j = int(np.argmin(best_masked))
        sel.append(j)
        best = np.maximum(best, e @ e[j])
    rank[sel] = np.arange(len(sel))
    keep = np.zeros(n, bool)
    keep[sel] = True
    return keep, rank


def medoid(e):
    """Index of the row with the highest mean cosine to all rows (lowest index on ties)."""
    return int(np.argmax(e @ e.sum(0)))


def clean(embs, labels, paths, dup_thr=0.8, outlier_thr=0.2, max_per_id=1000, mislabel_abs=0.3,
          mislabel_pct=2.0, pose_ok=None):
    """Runs the four steps. Returns (manifest DataFrame, step counts DataFrame, per-ID counts).

    paths/labels/embs are in the order given; rows are processed in path-sorted order per label.
    pose_ok: optional bool array (one per row); rows with False are dropped first, at step 'pose'.
    """
    all_steps = (['pose'] if pose_ok is not None else []) + STEPS
    embs = unit(embs)
    n = len(paths)
    cols = {c: np.full(n, np.nan) for c in ['max_cos_to_kept', 'cos_to_mean', 'fps_rank',
                                            'cos_own_medoid', 'cos_best_other_medoid']}
    dup_of = [''] * n
    best_other = [''] * n
    dropped = [''] * n
    reason = [''] * n
    def mark(l, rows, drop_mask, step, why):
        for i, d in zip(rows, drop_mask):
            if d:
                dropped[i], reason[i] = step, why(i)

    labs = sorted(set(labels))
    idx = {l: sorted((i for i in range(n) if labels[i] == l), key=lambda i: paths[i]) for l in labs}
    alive = {l: np.array(idx[l]) for l in labs}
    if pose_ok is not None:
        pose_ok = np.asarray(pose_ok, bool)
        if len(pose_ok) != n:
            raise ValueError('pose_ok needs one value per row')
        for l in labs:
            mark(l, alive[l], ~pose_ok[alive[l]], 'pose', lambda i: 'pose gate: face not usable')
            alive[l] = alive[l][pose_ok[alive[l]]]
    for l in labs:  # step 1
        rows = alive[l]
        if not len(rows):
            continue
        keep, dof, mc = step_dedup(embs[rows], dup_thr)
        cols['max_cos_to_kept'][rows] = mc
        for k, i in enumerate(rows):
            if not keep[k]:
                dup_of[i] = paths[rows[dof[k]]]
        mark(l, rows, ~keep, 'dedup',
             lambda i: f'cos {cols["max_cos_to_kept"][i]:.3f} >= {dup_thr}')
        alive[l] = rows[keep]
    for step in STEPS[1:]:
        if step == 'mislabel':
            med = {l: alive[l][medoid(embs[alive[l]])] for l in labs if len(alive[l])}
        for l in labs:
            rows = alive[l]
            if not len(rows):
                continue
            e = embs[rows]
            if step == 'outlier':
                keep, cos = step_outlier(e, outlier_thr)
                cols['cos_to_mean'][rows] = cos
                mark(l, rows, ~keep, step,
                     lambda i: f'cos to mean {cols["cos_to_mean"][i]:.3f} < {outlier_thr}')
            elif step == 'cap':
                keep, rank = step_cap(e, max_per_id)
                cols['fps_rank'][rows] = rank
                mark(l, rows, ~keep, step, lambda i: f'beyond {max_per_id} farthest-point samples')
            else:
                own = e @ embs[med[l]]
                others = [m for m in labs if m != l and m in med]
                if others:
                    oc = e @ embs[[med[m] for m in others]].T
                    jb = np.argmax(oc, axis=1)  # first max = alphabetical label on ties
                    oc_best = oc[np.arange(len(rows)), jb]
                    for k, i in enumerate(rows):
                        best_other[i] = others[jb[k]]
                else:
                    oc_best = np.full(len(rows), -np.inf)
                thr = min(mislabel_abs, float(np.percentile(own, mislabel_pct)))
                closer = oc_best > own
                low = own < thr
                keep = ~(closer | low)
                cols['cos_own_medoid'][rows] = own
                cols['cos_best_other_medoid'][rows] = oc_best
                mark(l, rows, ~keep, step, lambda i: (
                    f'closer to medoid of {best_other[i]}' if cols['cos_best_other_medoid'][i] >
                    cols['cos_own_medoid'][i] else
                    f'cos to own medoid {cols["cos_own_medoid"][i]:.3f} < {thr:.3f}'))
            alive[l] = rows[keep]
    counts, rem = [{'step': 'input', 'dropped': 0, 'remaining': n}], n
    for st in all_steps:
        d = sum(1 for x in dropped if x == st)
        rem -= d
        counts.append({'step': st, 'dropped': d, 'remaining': rem})
    man = pd.DataFrame({'path': paths, 'label': labels, 'kept': [d == '' for d in dropped],
                        'dropped_step': dropped, 'reason': reason, 'dup_of': dup_of,
                        'best_other_label': best_other, **cols})
    man = man[MANIFEST_COLS].sort_values(['label', 'path'], kind='stable').reset_index(drop=True)
    cnt_id = pd.DataFrame([dict(label=l, input=len(idx[l]), **{s: sum(
        1 for i in idx[l] if dropped[i] == s) for s in all_steps}, kept=len(alive[l])) for l in labs])
    return man, pd.DataFrame(counts), cnt_id


def parse_merge(text):
    """'37:30,5:6' -> {'37': '30', '5': '6'} (label map; empty string -> {})."""
    out = {}
    for item in [x for x in str(text or '').split(',') if x.strip()]:
        src, _, dst = item.partition(':')
        if not src.strip() or not dst.strip():
            raise SystemExit(f'bad --merge item {item!r}, expected SRC:DST')
        out[src.strip()] = dst.strip()
    return out


def read_list(list_path, gallery_dir):
    """Reads the crop list; returns (paths as given, labels = parent folder names)."""
    paths = [p.strip() for p in Path(list_path).read_text().splitlines() if p.strip()]
    labels = [Path(p).parent.name for p in paths]
    return paths, labels


def compute_embeddings(gallery_dir, device='cpu'):
    """Embeds every crop on the CPU with core.embedder; returns (embeddings, paths)."""
    import cv2
    from core.aligner import FaceAligner
    from core.embedder import FaceEmbedder
    aligner = FaceAligner(enabled=True, device=device)
    emb = FaceEmbedder('buffalo_l', 0.0, device)
    paths = sorted(str(p.relative_to(gallery_dir)) for p in Path(gallery_dir).glob('*/*.*'))
    out, ok = [], []
    for p in paths:
        img = cv2.imread(str(Path(gallery_dir) / p))
        if img is None:
            continue
        h, w = img.shape[:2]
        face, _ = aligner.align(img, (0, 0, w, h))
        out.append(emb.extract_embeddings([face])[0][0])
        ok.append(p)
    return np.asarray(out, np.float32), ok


def sha1(path):
    """SHA1 of a file."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--gallery_dir', required=True)
    ap.add_argument('--embeddings', help='.npy, one row per line of --list')
    ap.add_argument('--list', help='text file: crop paths (relative to gallery_dir or absolute)')
    ap.add_argument('--compute', action='store_true', help='embed on CPU instead (slow)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--version', default='v1')
    ap.add_argument('--dup_thr', type=float, default=0.8)
    ap.add_argument('--outlier_thr', type=float, default=0.2)
    ap.add_argument('--max_per_id', type=int, default=1000)
    ap.add_argument('--mislabel_abs', type=float, default=0.3)
    ap.add_argument('--mislabel_pct', type=float, default=2.0)
    ap.add_argument('--symlink', action='store_true', help='also write kept_<version>/ symlinks')
    ap.add_argument('--pose_csv', help='optional pose gate (step 0): landmark table from scripts/face_pose.py')
    ap.add_argument('--pose_min_score', type=float, default=0.3, help='SCRFD landmark score')
    ap.add_argument('--pose_max_yaw', type=float, default=1.0, help='|nose offset| / eye distance')
    ap.add_argument('--pose_min_height', type=float, default=0.45, help='eye-mouth height / eye distance')
    ap.add_argument('--pose_max_height', type=float, default=2.5)
    ap.add_argument('--merge', default='', help='label map applied before cleaning, e.g. 37:30 (comma list)')
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gdir = Path(a.gallery_dir)
    if a.compute:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        embs, paths = compute_embeddings(gdir)
        np.save(out / f'embeddings_{a.version}.npy', embs)
        (out / f'list_{a.version}.txt').write_text('\n'.join(paths) + '\n')
        labels = [Path(p).parent.name for p in paths]
    elif a.embeddings and a.list:
        embs = np.load(a.embeddings)
        paths, labels = read_list(a.list, gdir)
        if len(paths) != len(embs):
            raise SystemExit(f'{len(paths)} paths but {len(embs)} embeddings')
    else:
        raise SystemExit('give --embeddings and --list, or --compute')
    if len(set(paths)) != len(paths):
        raise SystemExit('duplicate paths in list')
    mp = parse_merge(a.merge)
    labels = [mp.get(l, l) for l in labels]
    kw = dict(dup_thr=a.dup_thr, outlier_thr=a.outlier_thr, max_per_id=a.max_per_id,
              mislabel_abs=a.mislabel_abs, mislabel_pct=a.mislabel_pct)
    pose_ok = None
    if a.pose_csv:
        import face_pose
        tab = pd.read_csv(a.pose_csv).set_index('path')
        miss = [p for p in paths if p not in tab.index]
        if miss:
            raise SystemExit(f'{len(miss)} crops missing from {a.pose_csv}, e.g. {miss[0]}')
        pose_ok = face_pose.usable_mask(tab.loc[paths].reset_index(), a.pose_min_score,
                                        a.pose_max_yaw, a.pose_min_height, a.pose_max_height)
    man, counts, cnt_id = clean(embs, labels, paths, pose_ok=pose_ok, **kw)
    man.to_csv(out / f'manifest_{a.version}.csv', index=False, float_format='%.5f')
    counts.to_csv(out / f'step_counts_{a.version}.csv', index=False)
    cnt_id.to_csv(out / f'step_counts_per_id_{a.version}.csv', index=False)
    params = dict(version=a.version, gallery_dir=str(gdir), n_input=len(paths), **kw, merge=mp,
                  embeddings_sha1=hashlib.sha1(np.ascontiguousarray(embs).tobytes()).hexdigest())
    if a.pose_csv:
        params.update(pose_csv=str(a.pose_csv), pose_min_score=a.pose_min_score,
                      pose_max_yaw=a.pose_max_yaw, pose_min_height=a.pose_min_height, pose_max_height=a.pose_max_height)
    (out / f'params_{a.version}.json').write_text(json.dumps(params, indent=1))
    if a.symlink:
        for _, row in man[man.kept].iterrows():
            src = (Path(row.path) if os.path.isabs(row.path) else gdir / row.path).resolve()
            dst = out / f'kept_{a.version}' / row.label / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_symlink():
                dst.symlink_to(src)
    print(counts.to_string(index=False))
    return man, counts


if __name__ == '__main__':
    main()
