"""Share of pilot faces below a size threshold, for every population of the v1 numbers (R1.3).

Size is the detector box at native resolution (analysis/quality.py). Definitions: h (box height),
sqrt (sqrt of box area), short (shorter side), h1080 (height rescaled to a 1080p frame).
"Below T" is size < T. A face is one logged row (every 5th frame).

Usage: python -m analysis.face_size_share --mapping <mapping_split.csv> \
           --tracks <track_labels.csv> [<track_labels.csv> ...] --out <csv>
"""
import argparse
from pathlib import Path

import pandas as pd

from analysis.logio import load_log
from analysis.quality import add_size_columns

SIZES = ('h_px', 'sqrt_px', 'short_px', 'h_1080')
TESTS = ('T07', 'T06', 'T02')


def shares(faces, threshold=32):
    """faces: rows with columns split, aligned, labelled and the size columns.

    Returns one row per (scope, rows, label population, size) with n, d, share."""
    scopes = {s: [s] for s in ('calib',) + TESTS}
    scopes['tests'] = list(TESTS)
    scopes['calib+tests'] = ['calib', *TESTS]
    out = []
    for scope, splits in scopes.items():
        base = faces[faces['split'].isin(splits)]
        for rows, f in (('logged', base), ('aligned', base[base['aligned'] == 1])):
            pops = {
                'all': f,
                'labelled': f[f['labelled']],
                'unlabelled': f[~f['labelled']],
            }
            for pop, p in pops.items():
                for col in SIZES:
                    n, d = int((p[col] < threshold).sum()), len(p)
                    out.append({'scope': scope, 'rows': rows, 'population': pop, 'size': col,
                                'n_below': n, 'n_total': d,
                                'share_pct': round(100 * n / d, 3) if d else float('nan')})
    return pd.DataFrame(out)


def add_labels(faces, tracks):
    """labelled = the face's (log, track_id) has a non-empty identity in the track table."""
    t = tracks[tracks['identity'].notna()]
    keys = set(zip(t['camera'], t['track_id']))
    return faces.assign(labelled=[k in keys for k in zip(faces['log'], faces['track_id'])])


def load_split_faces(mapping_csv):
    parts = []
    for _, r in pd.read_csv(mapping_csv).iterrows():
        f, _, _ = load_log(Path(r['log_dir']), r['camera'])
        f = f.assign(log=r['camera'], split=r['session'], W=float(r['width']), H=float(r['height']))
        parts.append(add_size_columns(f))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mapping', required=True)
    ap.add_argument('--tracks', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    faces = load_split_faces(args.mapping)
    res = [shares(add_labels(faces, pd.read_csv(t))).assign(labels=Path(t).name) for t in args.tracks]
    pd.concat(res).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
