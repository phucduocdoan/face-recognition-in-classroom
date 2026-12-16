"""Secondary endpoints of the confirmatory protocol, section 12.2: non-enrolled probes and per-face rates.

Per variant (rule, tau, delta, rho, top_k, n_min, min_gap, d_min, hits, sample_interval, fad_prototypes,
vote_norm, preset, class, gallery: the columns analysis/audit_confirmations.py uses), over the test sessions of the
session level (session strings "<class>|<session>", not the per-camera ones), pooled over classes:

Per face (paper Table 5). Faces = the aligned faces of the labelled test tracks (the replay skips the
unaligned ones). Enrolled person = track labelled with an identity of the gallery roster (status empty);
non-enrolled person = track of another identity, or status not_student. unsure and unlabelled tracks are
left out. A face is accepted when the rule's decision accepts it (replay --dump_accepted).
  TPIR   = accepted with the right identity / faces of enrolled people
  Wrong  = accepted with another identity / faces of enrolled people
  FRIR   = 1 - TPIR - Wrong (not accepted)
  FPIR   = accepted (any identity) / faces of non-enrolled people
Faces are pooled for the estimate only; the 95 percent percentile interval resamples students (enrolled
identities for TPIR/Wrong/FRIR, non-enrolled units for FPIR).

Non-enrolled probes. Unit = a non-enrolled identity (all its tracks) or one not_student track.
  share_accepted  = units with at least one accepted face / units
  share_confirmed = units with at least one face traced to a confirmation / units
A face is traced to a confirmation as in the audit (protocol section 8): the first accepted face for
B0-B2, the accepted faces up to the confirmation time for B3/B4, the hits of the one track for FAD.
Resampling unit: the unit.

  python -m analysis.probes --accepted accepted_all.csv --replay replay_all.csv --labels L1.csv L2.csv \
      --truth truth_all.csv --mapping X/mapping.csv Y/mapping.csv --out probes [--n_boot 10000]
Outputs in --out: face_rates.csv, nonenrolled_probes.csv (one row per variant group and metric: estimate,
lo, hi, n_units, n_faces or n_units_hit).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.audit_confirmations import (SIMPLE_RULES, blank_unused, fad_hits, norm, read_labels,
                                          session_log_dirs, variant_columns)

SEED = 20260101


def session_level(df):
    """Rows of the session strings "<class>|<session>" (one '|'), not the per-camera ones."""
    return df[df.session.astype(str).str.count(r'\|') == 1]


def unit_of(labels, roster, key):
    """(kind, unit, identity) of a track: enrolled / non_enrolled / None (unsure, unlabelled)."""
    status, ident = labels.get(key, ('', ''))
    if status == 'not_student':
        return 'non_enrolled', f'{key[0]}/{key[1]}/{key[2]}', ''
    if status in ('', 'empty') and ident:
        return ('enrolled', ident, ident) if ident in roster else ('non_enrolled', ident, '')
    return None, '', ''


class _Clip:
    """What analysis.replay.sampled_mask reads of a LogData: all logged frame times, the clip times of
    the (aligned) faces, the recognition interval."""

    def __init__(self, all_times, clip_time, interval):
        self.frame_times, self.clip_time, self.interval = np.unique(all_times), clip_time, interval
        self.time = clip_time


def read_interval(log_dir, camera):
    """Recognition interval in seconds (frame_skip_recognition / fps) of a clip, from its json."""
    meta = json.loads((Path(log_dir) / f'{camera}.json').read_text())
    return float(meta.get('frame_skip_recognition', 5)) / float(meta.get('video_fps') or 25.0)


def sample_col(interval):
    return f'samp_{float(interval):g}'


def universe(mapping, labels, roster, read_faces=None, intervals=(), read_interval=read_interval):
    """One row per aligned face of a labelled test track at session level: session, camera, row,
    track_id, kind, unit, identity. read_faces(log_dir, camera) -> log DataFrame (default: the csv).
    For every FAD sample interval in intervals (seconds, > 0) a bool column samp_<interval>: the face is
    in a frame that variant samples (analysis.replay.sampled_mask), the denominator of that variant."""
    from analysis.replay import sampled_mask
    read_faces = read_faces or (lambda d, c: pd.read_csv(Path(d) / f'{c}.csv'))
    parts = []
    for m in session_level(mapping).itertuples():
        full = read_faces(m.log_dir, m.camera)
        f = full[full.aligned == 1]
        log = Path(str(m.log_dir)).name
        info = {t: unit_of(labels, roster, (log, m.camera, int(t))) for t in f.track_id.unique()}
        kind = f.track_id.map(lambda t: info[t][0])
        keep = kind.notna()
        d = pd.DataFrame(dict(
            session=m.session, camera=m.camera, row=f.index[keep], track_id=f.track_id[keep].to_numpy(),
            kind=kind[keep].to_numpy(), unit=f.track_id[keep].map(lambda t: info[t][1]).to_numpy(),
            identity=f.track_id[keep].map(lambda t: info[t][2]).to_numpy()))
        if len(intervals):
            clip = _Clip(full.time_sec.to_numpy(float), f.time_sec.to_numpy(float), read_interval(m.log_dir, m.camera))
            for iv in intervals:
                d[sample_col(iv)] = sampled_mask(clip, float(iv))[keep.to_numpy()]
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=['session', 'camera', 'row', 'track_id', 'kind', 'unit', 'identity',
                 *[sample_col(i) for i in intervals]])


def boot_ratio(units, nums, den, n_boot, seed=SEED):
    """{num: (estimate, lo, hi)} of sum(num) / sum(den) with units resampled with replacement."""
    n = len(units)
    if n == 0 or units[den].sum() == 0:
        return {c: (np.nan, np.nan, np.nan) for c in nums}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = units[den].to_numpy(float)[idx].sum(1)
    out = {}
    for c in nums:
        v = units[c].to_numpy(float)
        r = np.where(d > 0, v[idx].sum(1) / np.where(d > 0, d, 1), np.nan)
        lo, hi = np.nanpercentile(r, [2.5, 97.5])
        out[c] = (float(v.sum() / units[den].sum()), float(lo), float(hi))
    return out


def face_rates(uni, acc, n_boot, seed=SEED):
    """Rows (metric, estimate, lo, hi, n_units, n_faces) for one variant; acc = its accepted faces."""
    a = acc[['session', 'camera', 'row', 'label']].astype({'label': str}).drop_duplicates(['session', 'camera', 'row'])
    f = uni.merge(a, on=['session', 'camera', 'row'], how='left')
    f['acc'] = f.label.notna()
    f['tp'] = f.acc & (f.label == f.identity)
    f['wrong'] = f.acc & ~f.tp
    f['n'] = 1
    f['rej'] = ~f.acc
    rows = []
    enr, non = f[f.kind == 'enrolled'], f[f.kind == 'non_enrolled']
    u = enr.groupby('unit')[['n', 'tp', 'wrong', 'rej']].sum()
    for name, col in (('TPIR', 'tp'), ('Wrong', 'wrong'), ('FRIR', 'rej')):
        e, lo, hi = boot_ratio(u, [col], 'n', n_boot, seed)[col]
        rows.append(dict(metric=name, estimate=e, lo=lo, hi=hi, n_units=len(u), n_faces=int(u.n.sum())))
    u = non.groupby('unit')[['n', 'acc']].sum()
    e, lo, hi = boot_ratio(u, ['acc'], 'n', n_boot, seed)['acc']
    rows.append(dict(metric='FPIR', estimate=e, lo=lo, hi=hi, n_units=len(u), n_faces=int(u.n.sum())))
    return rows


def traced_faces(acc, replay=None):
    """The accepted faces behind each confirmation of one variant (same tracing as the audit):
    DataFrame session, camera, row. acc and replay hold one variant (and one rule)."""
    rule = str(acc.rule.iloc[0]) if len(acc) else ''
    ttc = {}
    if replay is not None:
        for r in replay[replay.camera.astype(str) == 'ALL'].itertuples():
            for part in ('' if pd.isna(r.ttc_by_id) else str(r.ttc_by_id)).split(';'):
                if '@' in part:
                    k, _, v = part.rpartition('@')
                    ttc[(r.session, k)] = float(v)
    used = []
    for (session, ident), f in acc.assign(label=acc.label.astype(str)).groupby(['session', 'label']):
        f = f.sort_values(['time', 'camera', 'row'])
        if rule in SIMPLE_RULES:
            used.append(f.iloc[:1])
            continue
        t = ttc.get((session, ident))
        if t is None:
            continue  # accepted faces, never confirmed
        used.append(fad_hits(f, f.hits.iloc[0], t, session, ident) if rule == 'FAD' else f[f.time <= t + 0.006])
    return pd.concat(used)[['session', 'camera', 'row']] if used else pd.DataFrame(columns=['session', 'camera', 'row'])


def nonenrolled_probes(uni, acc, traced, n_boot, seed=SEED):
    """Rows for share_accepted and share_confirmed over the non-enrolled units."""
    non = uni[uni.kind == 'non_enrolled']
    key = ['session', 'camera', 'row']
    acc_k = acc[key].drop_duplicates().assign(accepted=1)
    tr_k = traced[key].drop_duplicates().assign(confirmed=1)
    f = non.merge(acc_k, on=key, how='left').merge(tr_k, on=key, how='left').fillna({'accepted': 0, 'confirmed': 0})
    u = f.groupby('unit')[['accepted', 'confirmed']].max().assign(n=1)
    rows = []
    for name, col in (('share_accepted', 'accepted'), ('share_confirmed', 'confirmed')):
        e, lo, hi = boot_ratio(u, [col], 'n', n_boot, seed)[col]
        rows.append(dict(metric=name, estimate=e, lo=lo, hi=hi, n_units=len(u), n_units_hit=int(u[col].sum())))
    return rows


def norm_columns(df, cols):
    """{column: object array of norm(value)} computed once per distinct value (norm per row is slow on
    millions of rows; Series.map would turn None into NaN)."""
    out = {}
    for c in cols:
        codes, uniq = pd.factorize(df[c])
        out[c] = np.array([*[norm(u) for u in uniq], None], dtype=object)[codes]  # code -1 (NaN) -> None
    return out


class Keyed:
    """df with its rows indexed by the normalised values of some columns: rows(key) is O(1)."""

    def __init__(self, df, norms, cols):
        self.df, self.cols = df, list(cols)
        self.pos = {}
        for i, k in enumerate(zip(*[norms[c] for c in self.cols])):
            self.pos.setdefault(k, []).append(i)

    def rows(self, rest):
        return self.df.iloc[self.pos.get(tuple(norm(rest[c]) for c in self.cols), [])]


def run(accepted, replay, labels, roster, mapping, n_boot, read_faces=None, read_interval=read_interval):
    """(face_rates DataFrame, probes DataFrame): one block per variant and class, and one pooled over
    the classes (class "ALL"). The variants are those of the replay (so a variant that accepted no face
    stays in the tables as zeros), plus any in the accepted table. A FAD variant with a sample interval
    uses only the faces of the frames it samples as denominator (and as the units' faces)."""
    acc = blank_unused(session_level(accepted))
    acc['log_dir'] = session_log_dirs(acc, mapping)
    rp = None if replay is None else blank_unused(session_level(replay))
    gcols = variant_columns(acc)
    kcols = [c for c in gcols if rp is not None and c in rp.columns] if rp is not None else gcols
    variants = {}
    for df in (rp, acc):
        if df is not None:
            for r in df[kcols].drop_duplicates().to_dict('records'):
                variants.setdefault(tuple(norm(r[c]) for c in kcols), r)
    intervals = sorted({norm(r['sample_interval']) for r in variants.values()
                        if str(r.get('rule')) == 'FAD' and norm(r.get('sample_interval')) not in (None, 0.0)})
    uni = universe(mapping, labels, roster, read_faces, intervals, read_interval)
    pcols_ = [c for c in kcols if c != 'class']
    an = norm_columns(acc, kcols)
    rn = None if rp is None else norm_columns(rp, kcols)
    index = {cols_key: (Keyed(acc, an, c_), None if rp is None else Keyed(rp, rn, c_))
             for cols_key, c_ in (('k', kcols), ('p', pcols_))}
    fr, pr = [], []

    def block(rest, cls_filter, class_tag, cols):
        ka, kr = index['k' if cols is kcols else 'p']
        g = ka.rows(rest)
        r = None if kr is None else kr.rows(rest)
        tag = {c: ('' if pd.isna(rest[c]) else rest[c]) for c in cols}
        for c in gcols:  # columns the replay lacks: carried from the accepted rows (blank if none)
            if c not in tag:
                tag[c] = g[c].iloc[0] if len(g) and not pd.isna(g[c].iloc[0]) else ''
        if class_tag:
            tag['class'] = class_tag
        u = uni if cls_filter is None else uni[uni.session.str.startswith(f'{cls_filter}|')]
        iv = norm(rest.get('sample_interval'))
        if str(rest.get('rule')) == 'FAD' and iv not in (None, 0.0):
            u = u[u[sample_col(iv)]]
        fr.extend(dict(**tag, **x) for x in face_rates(u, g, n_boot))
        pr.extend(dict(**tag, **x) for x in nonenrolled_probes(u, g, traced_faces(g, r), n_boot))

    for key in sorted(variants, key=repr):
        rest = variants[key]
        block(rest, rest['class'] if 'class' in kcols and not pd.isna(rest['class']) else None, None, kcols)
    if 'class' in kcols:  # pooled over classes: the same variant with the class column left out
        pooled = {}
        for key, rest in variants.items():
            pooled.setdefault(tuple(k for c, k in zip(kcols, key) if c != 'class'), rest)
        pcols = pcols_
        for key in sorted(pooled, key=repr):
            block(pooled[key], None, 'ALL', pcols)
    return pd.DataFrame(fr), pd.DataFrame(pr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--accepted', required=True)
    ap.add_argument('--replay', help='needed for rules B3, B4 and FAD (confirmation times)')
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--truth', nargs='+', required=True, help='truth.csv files: their identities are the roster')
    ap.add_argument('--mapping', nargs='+', required=True, help='mapping.csv of each class')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_boot', type=int, default=10000)
    a = ap.parse_args(argv)
    mapping = pd.concat([pd.read_csv(p) for p in a.mapping], ignore_index=True)
    roster = set(pd.concat([pd.read_csv(p) for p in a.truth]).identity.astype(str))
    fr, pr = run(pd.read_csv(a.accepted), pd.read_csv(a.replay) if a.replay else None, read_labels(a.labels),
                 roster, mapping, a.n_boot)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr.to_csv(out / 'face_rates.csv', index=False)
    pr.to_csv(out / 'nonenrolled_probes.csv', index=False)
    print(f'{len(fr)} face-rate rows, {len(pr)} probe rows -> {out}')


if __name__ == '__main__':
    main()
