"""Trace each confirmation to the tracks of its accepted faces (protocol section 8).

Inputs
  --accepted  replay --dump_accepted table (session, camera, row, track_id, time, label, rule,
              top_k, tau, delta, rho, ...; extra columns such as class or gallery are carried
              and also separate the groups).
  --labels    labels.csv (log_dir, camera, track_id, cluster, identity, status), repeatable.
  --mapping   optional mapping.csv (log_dir, camera, session): session string -> log_dir. Without
              it the log_dir is read from the session string "<class>|<log_dir>[|<serial>]" (or
              the whole string when it has no "|").
  --replay    replay CSV (rows camera == ALL). Needed for rules B3 and B4 (confirmation time =
              ttc_by_id); for B0, B1, B2 every identity with an accepted face is confirmed on
              its first accepted face, so it is optional.

A confirmation of identity i in a session under a rule is traced to its accepted faces of label i:
the first accepted face (earliest time, then camera, then row; as scripts/reconstruct_gallery.py
trace_confirmations) for B0/B1/B2; all accepted faces up to the confirmation time for B3/B4 (carried
labels are not faces and are not traced); for FAD only the `hits` accepted faces of the one
(camera, track_id) whose count reached `hits` at the confirmation time. An identity with accepted
faces but no confirmation under B3/B4/FAD is not a confirmation and is skipped.
Variants are kept apart: rows are grouped by session and every parameter column present (rule, tau,
delta, rho, top_k, n_min, min_gap, d_min, hits, sample_interval, fad_prototypes, vote_norm, preset,
class, gallery); the vote normalisation (k = count / K, candidate = count / min(K, vectors of the
candidate)) is a variant column, so the two are never merged; parameters a rule does not use are blanked as in the replay CSV.
Each face takes the class of its track: correct (track labelled i, status empty), wrong (track
labelled another identity, or status not_student), unresolved (status unsure, no identity, or not in
labels.csv). The confirmation is the class with the most faces; ties go to the worse class (order
wrong, unresolved, correct). With at least half of the faces in one class this is the protocol rule.

Outputs (--out DIR)
  audit_full.csv    one row per confirmation: session, identity, rule, verdict, n_faces, n_correct,
                    n_wrong, n_unresolved, first track, carried columns.
  audit.csv         rows of verdict wrong and unresolved only (strict reading, unresolved = wrong):
                    session, identity and the variant columns above; the input of analysis.stats
                    --audit, which matches on every one of these columns that the replay has.
  audit_summary.csv counts per group (variant columns, level, block): confirmations, correct, wrong, unresolved.
                    block = session (per class and session), class (pooled over the sessions of a class),
                    all (pooled over classes, class ALL).
                    level is session (strings "<class>|<session>") or camera ("<class>|<session>|<serial>"): the
                    same confirmation is counted at both levels, so levels are never added together.
                    With --truth (truth.csv: session, identity, present) the unresolved and wrong counts are
                    split by whether the confirmed student was present or absent in that session string
                    (columns unresolved_present, unresolved_absent, wrong_present, wrong_absent; protocol
                    sections 5 and 12.1); a confirmation with no truth row stops the run.
"""
import argparse
from pathlib import Path

import pandas as pd

VERDICTS = ('wrong', 'unresolved', 'correct')  # tie order: worse first
SIMPLE_RULES = ('B0', 'B1', 'B2')
GROUP_PARAMS = ('rule', 'tau', 'delta', 'rho', 'top_k', 'n_min', 'min_gap', 'd_min', 'hits',
                'sample_interval', 'fad_prototypes', 'vote_norm', 'preset')  # vote_norm: k | candidate
TAGS = ('class', 'gallery')
# parameters each rule uses (mirror of analysis.replay.RULE_PARAMS; tests/test_audit_confirmations.py
# checks they agree); the others are blanked so audit rows and replay rows carry the same variant key
RULE_PARAMS = {
    'B0': ('top_k', 'tau'),
    'B1': ('top_k', 'tau', 'delta'),
    'B2': ('top_k', 'tau', 'delta', 'rho'),
    'B3': ('top_k', 'tau', 'delta', 'rho', 'd_min'),
    'B4': ('top_k', 'tau', 'delta', 'rho', 'n_min', 'min_gap'),
    'FAD': ('top_k', 'tau', 'hits', 'sample_interval'),
}
PARAMS = ('top_k', 'tau', 'delta', 'rho', 'd_min', 'n_min', 'min_gap', 'hits', 'sample_interval')


def norm(v):
    """Hashable, comparable form of a variant value (blank and NaN are None, numbers are floats)."""
    if v is None or (not isinstance(v, str) and pd.isna(v)) or v == '':
        return None
    try:
        return round(float(v), 9)
    except (TypeError, ValueError):
        return str(v)


def variant_columns(df):
    return [c for c in df.columns if c in GROUP_PARAMS or c in TAGS]


def blank_unused(df):
    """Copy of df with the parameters that the row's rule does not use set to NaN."""
    df = df.copy()
    if 'rule' not in df:
        return df
    for c in PARAMS:
        if c in df:
            used = df['rule'].map(lambda r, c=c: c in RULE_PARAMS.get(str(r), PARAMS))
            df[c] = df[c].where(used)
    return df


def read_labels(paths):
    """{(log_dir, camera, track_id): (status, identity)} from labels.csv files."""
    out = {}
    for p in paths:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        for r in df.itertuples():
            out[(r.log_dir, r.camera, int(r.track_id))] = (r.status.strip().lower(),
                                                          r.identity.strip())
    return out


def session_log_dirs(accepted, mapping=None):
    """Column of log_dir names for the accepted table."""
    if mapping is not None:
        m = {(s, c): str(Path(str(l)).name)
             for s, c, l in zip(mapping.session, mapping.camera, mapping.log_dir)}
        return [m.get((s, c)) for s, c in zip(accepted.session, accepted.camera)]
    return [(s.split('|')[1] if '|' in s else s) for s in accepted.session.astype(str)]


def face_class(labels, key, identity):
    """correct / wrong / unresolved for one accepted face on track key, candidate identity."""
    status, ident = labels.get(key, ('', ''))
    if status == 'not_student':
        return 'wrong'
    if status in ('', 'empty') and ident:  # label tools write a blank status
        return 'correct' if ident == identity else 'wrong'
    return 'unresolved'


def verdict(n_correct, n_wrong, n_unres):
    counts = {'wrong': n_wrong, 'unresolved': n_unres, 'correct': n_correct}
    top = max(counts.values())
    return next(v for v in VERDICTS if counts[v] == top)


def fad_hits(f, hits, t, session, ident):
    """The faces behind a FAD confirmation: the accepted faces of the (camera, track_id) whose count
    reached `hits` at time t (same counting as replay.confirm_by_track_hits; untracked faces never
    count). f = accepted faces of one identity, sorted by time."""
    if hits is None or pd.isna(hits):
        raise ValueError('rule FAD: the accepted table needs a hits column')
    counts = {}
    for r in f.itertuples():
        if int(r.track_id) < 0:
            continue
        key = (r.camera, int(r.track_id))
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= int(hits):
            if abs(r.time - t) > 0.006:
                raise ValueError(f'FAD {ident} in {session!r}: hit {int(hits)} on {key} is at '
                                 f'{r.time:.2f} s but the replay confirmed at {t:.2f} s')
            return f[(f.camera == key[0]) & (f.track_id == key[1]) & (f.time <= t + 0.006)]
    raise ValueError(f'FAD {ident} in {session!r}: no track reaches {int(hits)} hits by the '
                     f'replay confirmation time {t:.2f} s')


def level_of(session):
    """session (one '|' or none) or camera (two '|')."""
    return 'camera' if str(session).count('|') >= 2 else 'session'


def audit(accepted, labels, mapping=None, replay=None):
    """Returns the per-confirmation DataFrame (see module doc)."""
    acc = blank_unused(accepted)
    acc['label'] = acc['label'].astype(str)
    acc['log_dir'] = session_log_dirs(acc, mapping)
    acc['cls'] = [face_class(labels, (l, c, int(t)), i)
                  for l, c, t, i in zip(acc.log_dir, acc.camera, acc.track_id, acc.label)]
    gcols = variant_columns(acc)
    ttc, seen, vcols = {}, set(), []
    if replay is not None:
        rp = replay[replay['camera'].astype(str) == 'ALL'] if 'camera' in replay else replay
        rp = blank_unused(rp)
        vcols = [c for c in gcols if c in rp.columns]
        for r in rp.to_dict('records'):
            vk = (r['session'], *(norm(r[c]) for c in vcols))
            seen.add(vk)
            ttc_text = r.get('ttc_by_id')
            for part in ('' if pd.isna(ttc_text) else str(ttc_text)).split(';'):
                if '@' in part:
                    k, _, v = part.rpartition('@')
                    ttc[(*vk, k)] = float(v)
    rows = []
    for key, g in acc.groupby(['session', *gcols], dropna=False, sort=True):
        session, rest = key[0], dict(zip(gcols, key[1:]))
        rule = str(rest.get('rule', ''))
        vk = (session, *(norm(rest[c]) for c in vcols))
        if rule not in SIMPLE_RULES:
            if replay is None:
                raise ValueError(f'rule {rule}: pass --replay (confirmation times) for {session!r}')
            if vk not in seen:
                raise ValueError(f'rule {rule}: no replay row (camera ALL) for {session!r} and '
                                 f'variant {rest}; pass --replay with the matching rows')
        for ident, f in g.groupby('label', sort=True):
            f = f.sort_values(['time', 'camera', 'row'])
            if rule in SIMPLE_RULES:
                used = f.iloc[:1]
            else:
                t = ttc.get((*vk, ident))
                if t is None:  # accepted faces but never confirmed: not a confirmation
                    continue
                if rule == 'FAD':
                    used = fad_hits(f, rest.get('hits'), t, session, ident)
                else:
                    used = f[f.time <= t + 0.006]
            n = used.cls.value_counts()
            nc, nw, nu = (int(n.get(k, 0)) for k in ('correct', 'wrong', 'unresolved'))
            first = f.iloc[0]
            rows.append({'session': session, 'level': level_of(session), 'identity': ident, **rest,
                         'verdict': verdict(nc, nw, nu), 'n_faces': len(used), 'n_correct': nc,
                         'n_wrong': nw, 'n_unresolved': nu, 'first_camera': first.camera,
                         'first_track': int(first.track_id), 'first_time': float(first.time)})
    return pd.DataFrame(rows)


def with_presence(full, truth):
    """full with a present column (1/0) from truth (session, identity, present); a missing row is an error."""
    t = truth.assign(session=truth.session.astype(str), identity=truth.identity.astype(str))
    t = t.drop_duplicates(['session', 'identity']).set_index(['session', 'identity']).present
    keys = list(zip(full.session.astype(str), full.identity.astype(str)))
    miss = [k for k in keys if k not in t.index]
    if miss:
        raise ValueError(f'{len(miss)} confirmations have no truth row, e.g. {miss[0]}')
    return full.assign(present=[int(t[k]) for k in keys])


def summarize(full, truth=None):
    """Counts per variant and level (session and camera rows are never mixed), in three blocks (column
    block): "session" = per class and session (protocol 12.1), "class" = pooled over the sessions of a
    class, "all" = pooled over classes too (class column ALL). Without a class column only "session"
    and "all"."""
    base = [*variant_columns(full), 'level']
    extra = ('unresolved_present', 'unresolved_absent', 'wrong_present', 'wrong_absent') if truth is not None else ()
    cols = [*base, 'block', 'session', 'confirmations', *VERDICTS[::-1], *extra]
    if full.empty:
        return pd.DataFrame(columns=cols)
    if truth is not None:
        full = with_presence(full, truth)
    has_class = 'class' in base

    def count(df, keys):
        g = df.groupby(keys, dropna=False)
        s = g.size().rename('confirmations').to_frame()
        for v in ('correct', 'wrong', 'unresolved'):
            s[v] = g['verdict'].apply(lambda x, v=v: int((x == v).sum()))
        if truth is not None:
            for v in ('unresolved', 'wrong'):
                for name, flag in (('present', 1), ('absent', 0)):
                    s[f'{v}_{name}'] = g.apply(
                        lambda x, v=v, flag=flag: int(((x.verdict == v) & (x.present == flag)).sum()))
        return s.reset_index()

    parts = [count(full, [*base, 'session']).assign(block='session')]
    if has_class:
        parts.append(count(full, base).assign(block='class', session=''))
    pooled = [c for c in base if c != 'class']
    parts.append(count(full, pooled).assign(block='all', session='', **({'class': 'ALL'} if has_class else {})))
    return pd.concat(parts, ignore_index=True)[cols]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--accepted', required=True)
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--mapping')
    ap.add_argument('--replay')
    ap.add_argument('--truth', help='truth.csv (session, identity, present): splits unresolved/wrong by present/absent')
    ap.add_argument('--out', required=True, help='output directory')
    a = ap.parse_args(argv)
    rd = lambda p: pd.read_csv(p) if p else None  # noqa: E731
    full = audit(rd(a.accepted), read_labels(a.labels), rd(a.mapping), rd(a.replay))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    full.to_csv(out / 'audit_full.csv', index=False)
    bad = full[full.verdict != 'correct'] if len(full) else pd.DataFrame(columns=['session', 'identity'])
    cols = ['session', 'identity', *variant_columns(bad)]
    bad[cols].to_csv(out / 'audit.csv', index=False)
    summ = summarize(full, rd(a.truth))
    summ.to_csv(out / 'audit_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(summ.to_string(index=False))
    print('->', out)


if __name__ == '__main__':
    main()
