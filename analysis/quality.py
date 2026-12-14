"""Label-free per-camera / per-time-of-day quality statistics from extract.py logs.

Usage:
  python -m analysis.quality --logs_root downloads/logs --index downloads/logs/index.csv \
      [--manifest downloads/manifest.csv] --out_dir downloads/analysis/quality

Face-size definitions (box = x1,y1,x2,y2 of the detector; frame = W x H of the video):
  h_px          box height in pixels (y2 - y1), native resolution
  sqrt_px       sqrt(box area) in pixels, sqrt(w * h)
  short_px      min(box width, box height) in pixels
  h_frac        box height / frame height (reported in %)
  sqrt_frac     sqrt(box area / frame area) (reported in %)
  h_1080        h_frac * 1080, i.e. height as if every video were 1080p
"Share below T px" is the fraction of rows with size < T for T in 20/32/48, for h_px and
sqrt_px (all faces); also for h_px, sqrt_px, short_px and h_1080 at T=32 over four populations:
  all      every logged face row (one per embedded face, every 5th frame)
  aligned  only rows with aligned == 1 (landmarks found; the rows the paper keeps)
  track    tracks with the median h_px of each track as its size (one value per track)
  conf     rows with det_conf >= 0.5
The paper reports 3.3% (of "all faces"), 7.67% (3,046 / 39,700 enrolled test faces) and 6.38%
(over 47,754 enrolled + non-enrolled faces). Compare these with the share32_* columns; the
numerator/denominator of each must be checked against the population and definition above.
Faces per minute uses video duration (meta frames / video_fps; else the last logged time).
Index columns: log_dir, camera (log name), session ('YYYY-MM-DD morning|afternoon|evening'),
camera_name, class_label, width, height (or video_width / video_height). Missing frame size is
filled from --manifest (join on 'path' or 'video' when the index has it), else estimated from
the largest x2 / y2 seen (flag size_estimated).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.logio import list_logs, load_log

THRESHOLDS = (20, 32, 48)
TODS = ('morning', 'afternoon', 'evening')


def _find_dir(root, log_dir):
    p = Path(str(log_dir))
    return p if p.is_absolute() or p.exists() else Path(root) / p


def _size_cols(index):
    for w, h in (('width', 'height'), ('video_width', 'video_height')):
        if w in index.columns and h in index.columns:
            return w, h
    return None, None


def load_faces(logs_root, index_csv=None, manifest_csv=None):
    """Returns (faces, logs): faces = all rows with derived size columns; logs = one row per log."""
    if index_csv is not None and Path(index_csv).exists():
        index = pd.read_csv(index_csv)
    else:
        index = pd.DataFrame([{'log_dir': str(d), 'camera': c} for d, c in list_logs(logs_root)])
    wcol, hcol = _size_cols(index)
    if wcol is None and manifest_csv is not None and Path(manifest_csv).exists():
        man = pd.read_csv(manifest_csv)
        key = next((k for k in ('path', 'video') if k in index.columns and k in man.columns), None)
        if key:
            index = index.merge(man[[key, 'width', 'height']], on=key, how='left')
            wcol, hcol = 'width', 'height'
    parts, logs = [], []
    for i, row in index.iterrows():
        d = _find_dir(logs_root, row['log_dir'])
        try:
            f, _, meta = load_log(d, row['camera'])
        except (FileNotFoundError, ValueError):
            continue
        W = float(row[wcol]) if wcol and pd.notna(row[wcol]) else np.nan
        H = float(row[hcol]) if hcol and pd.notna(row[hcol]) else np.nan
        est = not (W > 0 and H > 0)
        if est:
            W, H = (f['x2'].max(), f['y2'].max()) if len(f) else (np.nan, np.nan)
        fps = meta.get('video_fps') or 25.0
        dur = meta['frames'] / fps if meta.get('frames') else (f['time_sec'].max() if len(f) else 0)
        session = str(row.get('session', 'unknown'))
        cam = row.get('camera_name')
        cam = str(cam) if pd.notna(cam) else str(row['camera'])
        f = f.copy()
        f['log_id'] = i
        f['session'] = session
        f['tod'] = next((t for t in TODS if t in session.lower()), 'unknown')
        f['cam'] = cam
        f['class_label'] = row.get('class_label', '')
        f['W'], f['H'] = W, H
        parts.append(f)
        logs.append(
            {
                'log_id': i,
                'session': session,
                'tod': f['tod'].iloc[0] if len(f) else 'unknown',
                'cam': cam,
                'duration_s': float(dur),
                'size_estimated': est,
            }
        )
    faces = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return add_size_columns(faces), pd.DataFrame(logs)


def add_size_columns(f):
    """Adds the face-size columns defined in the module docstring."""
    if len(f) == 0:
        return f
    w, h = f['x2'] - f['x1'], f['y2'] - f['y1']
    f['h_px'], f['sqrt_px'], f['short_px'] = h, np.sqrt(w * h), np.minimum(w, h)
    f['h_frac'] = 100 * h / f['H']
    f['sqrt_frac'] = 100 * np.sqrt(w * h / (f['W'] * f['H']))
    f['h_1080'] = f['h_frac'] / 100 * 1080
    return f


def _q(x, name, out, nd=3):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    for k, p in (('median', 50), ('q25', 25), ('q75', 75)):
        out[f'{name}_{k}'] = round(float(np.percentile(x, p)), nd) if len(x) else np.nan


def _share(x, t):
    x = np.asarray(x, float)
    return round(float((x < t).mean()), 4) if len(x) else np.nan


def summarize(f, minutes):
    """One row of statistics for a group of face rows (columns from load_faces)."""
    out = {'n_faces': len(f), 'minutes': round(minutes, 2)}
    out['faces_per_min'] = round(len(f) / minutes, 2) if minutes > 0 else np.nan
    tr = f.groupby(['log_id', 'track_id'])
    n_tr = tr.ngroups
    out['n_tracks'] = n_tr
    out['faces_per_track'] = round(len(f) / n_tr, 2) if n_tr else np.nan
    dur = tr['time_sec'].agg(lambda s: s.max() - s.min()) if n_tr else pd.Series(dtype=float)
    _q(dur, 'track_dur_s', out, 2)
    tr_h = tr['h_px'].median() if n_tr else pd.Series(dtype=float)
    _q(f['h_px'], 'h_px', out, 1)
    _q(f['h_frac'], 'h_frac_pct', out, 2)
    _q(f['sqrt_frac'], 'sqrt_frac_pct', out, 2)
    for t in THRESHOLDS:
        out[f'share{t}_h_px'] = _share(f['h_px'], t)
        out[f'share{t}_sqrt_px'] = _share(f['sqrt_px'], t)
    al = f[f['aligned'] == 1]
    pops = {'all': f, 'aligned': al, 'conf': f[f['det_conf'] >= 0.5]}
    for pn, p in pops.items():
        for col in ('h_px', 'sqrt_px', 'short_px', 'h_1080'):
            out[f'share32_{col}_{pn}'] = _share(p[col], 32)
    for col in ('h_px', 'h_1080'):
        out[f'share32_{col}_track'] = _share(tr_h if col == 'h_px' else tr[col].median(), 32)
    _q(f['det_conf'], 'det_conf', out, 3)
    out['aligned_share'] = round(float((f['aligned'] == 1).mean()), 4) if len(f) else np.nan
    _q(f['norm'], 'norm', out, 2)
    return out


def tables(faces, logs):
    """Returns (by_session_camera, by_tod_camera) DataFrames."""
    res = []
    for keys in (['session', 'cam'], ['tod', 'cam']):
        rows = []
        for k, g in faces.groupby(keys):
            lg = logs[(logs[keys[0]] == k[0]) & (logs['cam'] == k[1])]
            row = dict(zip(keys, k))
            row['n_logs'] = len(lg)
            row['class_labels'] = ';'.join(sorted(set(map(str, g['class_label']))))
            row['size_estimated'] = bool(lg['size_estimated'].any())
            row.update(summarize(g, lg['duration_s'].sum() / 60))
            rows.append(row)
        res.append(pd.DataFrame(rows))
    return tuple(res)


def plots(faces, out_dir):
    """Writes PNG plots; returns list of file names, or [] when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    out = []
    cams = sorted(faces['cam'].unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([faces.loc[faces['cam'] == c, 'h_px'] for c in cams], showfliers=False)
    ax.set_xticks(range(1, len(cams) + 1), cams)
    for t in THRESHOLDS:
        ax.axhline(t, ls=':', c='gray', lw=0.8)
    ax.set_ylabel('face box height (px)')
    ax.set_title('Face height by camera')
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(Path(out_dir) / 'face_height_by_camera.png', dpi=120)
    plt.close(fig)
    out.append('face_height_by_camera.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in cams:
        ax.hist(
            faces.loc[faces['cam'] == c, 'h_frac'], bins=60, histtype='step', density=True, label=c
        )
    ax.set_xlabel('face height / frame height (%)')
    ax.set_ylabel('density')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / 'face_height_frac_hist.png', dpi=120)
    plt.close(fig)
    out.append('face_height_frac_hist.png')
    g = faces.groupby(['tod', 'cam'])['h_px'].apply(lambda s: (s < 32).mean()).unstack('cam')
    fig, ax = plt.subplots(figsize=(7, 4))
    g.plot.bar(ax=ax)
    ax.set_ylabel('share of faces with height < 32 px')
    ax.set_xlabel('time of day')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / 'share_below_32_by_tod.png', dpi=120)
    plt.close(fig)
    out.append('share_below_32_by_tod.png')
    return out


def write_markdown(path, a, b, pngs):
    cols = [
        'n_faces',
        'n_tracks',
        'faces_per_track',
        'h_px_median',
        'h_frac_pct_median',
        'share32_h_px',
        'share32_h_px_aligned',
        'share32_h_px_track',
        'aligned_share',
        'faces_per_min',
    ]
    cols = [c for c in cols if c in b.columns]
    lines = [
        '# Quality statistics (label-free)',
        '',
        'Definitions of the size metrics: see the docstring of analysis/quality.py.',
        '',
        '## By time of day x camera',
        '',
        (
            b[['tod', 'cam'] + cols].to_markdown(index=False)
            if hasattr(b, 'to_markdown') and _has_tabulate()
            else b[['tod', 'cam'] + cols].to_string(index=False)
        ),
        '',
        f'Per session x camera: {len(a)} rows in by_session_camera.csv.',
        '',
    ]
    if pngs:
        lines += ['## Plots', ''] + [f'![{p}]({p})' for p in pngs]
    else:
        lines += ['Plots skipped: matplotlib not available.']
    Path(path).write_text('\n'.join(lines) + '\n')


def _has_tabulate():
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--logs_root', required=True)
    ap.add_argument('--index', default=None)
    ap.add_argument('--manifest', default=None)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    faces, logs = load_faces(args.logs_root, args.index, args.manifest)
    if len(faces) == 0:
        raise SystemExit('no logs found')
    a, b = tables(faces, logs)
    a.to_csv(out / 'by_session_camera.csv', index=False)
    b.to_csv(out / 'by_tod_camera.csv', index=False)
    pngs = plots(faces, out)
    write_markdown(out / 'summary.md', a, b, pngs)
    print(json.dumps({'faces': len(faces), 'logs': len(logs), 'plots': pngs}))


if __name__ == '__main__':
    main()
