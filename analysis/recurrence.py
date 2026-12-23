"""Cross-session recurrence of good tracks (protocol section 3).

A good track is one of analysis.track_cluster.good_tracks (aligned, box width >= 40 px, norm > 20,
>= 10 faces), represented by its L2-normalized mean embedding. Recurrence of session S with class c
= share of S's good tracks whose best cosine to a good track of c's enroll session is > --min_cos.

Assignment rule (fixed in the protocol): S joins class c if recurrence(S, c) >= --join_min (0.60)
and recurrence(S, c') <= --other_max (0.30) for every other class c'; otherwise S is not assigned.
A class whose enroll session is S itself is skipped for S (recurrence of a session with itself is
trivially 1). A session with no good track is never assigned.

Example:
  CUDA_VISIBLE_DEVICES= python -m analysis.recurrence --logs downloads/logs \
      --sessions 2025-07-17_evening 2025-07-18_morning 2025-07-25_morning \
      --classes X Y Z class_1 --min_cos 0.55
Writes <out>/recurrence_matrix.csv (rows = sessions, columns = classes, fraction) and
<out>/recurrence_assignment.csv (session, n_good_tracks, one column per class, assigned, reason).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.track_cluster import CLASSES, good_tracks, list_clips

# Enroll session of each class: first session of the preset; class_1 is the paper pilot.
ENROLL = {**{c: s[0] for c, s in CLASSES.items()}, 'class_1': '2025-07-15_evening'}


def session_embeddings(logs_root, session, min_width=40, min_norm=20, min_faces=10):
    """(n, d) array of good-track mean embeddings of one session (all readable clips)."""
    embs = []
    for log_dir, camera in list_clips(Path(logs_root) / session):
        try:
            embs += [t['emb'] for t in good_tracks(log_dir, camera, None, min_width, min_norm,
                                                   min_faces)]
        except (OSError, ValueError) as e:
            print('skip', log_dir, camera, e)
    return np.array(embs, np.float32).reshape(len(embs), -1)


def recurrence(a, b, min_cos=0.55):
    """Share of rows of a whose best cosine to a row of b is > min_cos (nan if a or b is empty)."""
    if len(a) == 0 or len(b) == 0:
        return float('nan')
    return float(((a @ b.T).max(1) > min_cos).mean())


def assign(rec, join_min=0.60, other_max=0.30):
    """rec: {class: recurrence or nan}. Returns (class or '', reason)."""
    vals = {c: v for c, v in rec.items() if not np.isnan(v)}
    if not vals:
        return '', 'no good tracks or no class to compare'
    cands = [c for c, v in vals.items() if v >= join_min]
    if not cands:
        return '', f'no class with recurrence >= {join_min}'
    if len(cands) > 1:
        return '', 'several classes with recurrence >= %s: %s' % (join_min, ','.join(cands))
    c = cands[0]
    bad = [o for o, v in vals.items() if o != c and v > other_max]
    if bad:
        return '', f'recurrence with {",".join(bad)} > {other_max}'
    return c, f'recurrence {vals[c]:.2f} with {c}; every other class <= {other_max}'


def run(logs_root, sessions, classes, enroll=None, min_cos=0.55, join_min=0.60, other_max=0.30,
        **filters):
    """Returns (matrix DataFrame, assignment DataFrame)."""
    enroll = {**ENROLL, **(enroll or {})}
    cache = {}

    def emb(s):
        if s not in cache:
            cache[s] = session_embeddings(logs_root, s, **filters)
        return cache[s]

    rows = []
    for s in sessions:
        x = emb(s)
        rec = {c: (float('nan') if enroll[c] == s else recurrence(x, emb(enroll[c]), min_cos))
               for c in classes}
        who, why = assign(rec, join_min, other_max)
        rows.append({'session': s, 'n_good_tracks': len(x), **{c: round(v, 2) if v == v else v
                                                              for c, v in rec.items()},
                     'assigned': who, 'reason': why})
    asg = pd.DataFrame(rows)
    return asg[['session', *classes]].set_index('session'), asg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--logs', default='downloads/logs')
    ap.add_argument('--sessions', nargs='+', required=True, help='sessions to assign')
    ap.add_argument('--classes', nargs='+', default=['X', 'Y', 'Z', 'W', 'class_1'])
    ap.add_argument('--enroll', nargs='*', default=[], metavar='CLASS=SESSION',
                    help='override the enroll session of a class')
    ap.add_argument('--min_cos', type=float, default=0.55)
    ap.add_argument('--join_min', type=float, default=0.60)
    ap.add_argument('--other_max', type=float, default=0.30)
    ap.add_argument('--min_width', type=float, default=40)
    ap.add_argument('--min_norm', type=float, default=20)
    ap.add_argument('--min_faces', type=int, default=10)
    ap.add_argument('--out', default='downloads/recurrence')
    a = ap.parse_args(argv)
    enroll = dict(kv.split('=', 1) for kv in a.enroll)
    mat, asg = run(a.logs, a.sessions, a.classes, enroll, a.min_cos, a.join_min, a.other_max,
                   min_width=a.min_width, min_norm=a.min_norm, min_faces=a.min_faces)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mat.to_csv(out / 'recurrence_matrix.csv')
    asg.to_csv(out / 'recurrence_assignment.csv', index=False)
    pd.set_option('display.width', 250)
    print(asg.to_string(index=False))
    print('->', out)


if __name__ == '__main__':
    main()
