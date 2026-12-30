"""Every table and figure of the confirmatory test from finished runs (docs/confirmatory_protocol.md section 17).

  python scripts/make_paper_tables.py                      # downloads/confirmatory + the _Q, _E, _D runs beside it
  python scripts/make_paper_tables.py --run                # first runs scripts/run_confirmatory.py (A and the
      --emb QCFace=downloads/logs_emb/QCFace_ir100 ...     # --emb baselines) where the run does not exist yet

Reads the output folders of scripts/run_confirmatory.py and writes, per table, <name>.csv, .md and .tex into
--out (default <run>/paper_tables), plus README.md (which file feeds which table, and what is missing).
Numbers come from the statistics the runner wrote; only what the protocol asks for and the runner does not
write is computed here, with the same analysis.stats functions, seed and student clusters: the per-camera-serial
table (T4), the full minus leave-out differences of B2 (T5) and all embedders side by side (T6).
--alt_labels downloads/labels_alt adds the sensitivity table T11 (the columns of T2; primary rule and B2 on the
alternative labels, run in <run>_alt).
--run goes through run_confirmatory, so its guards apply; unknown arguments are passed on to it.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import stats as ST  # noqa: E402
from scripts import run_confirmatory as RC  # noqa: E402

HEAD = ('B4n3vn', 'B2', 'FAD_h3_s5')  # primary rule, paper rule, Fadhilla: next to each other in every table
EMBEDDERS = {'A': 'ArcFace buffalo_l (A)', 'Q': 'QCFace', 'E': 'AdaFace', 'D': 'ArcFace R100'}
M_ID = ('recall_id', 'precision_id', 'f1_id')
M_ROSTER = ('recall_roster', 'precision_roster', 'f1_roster')
SPECS = dict(ST.parse_spec(s) for s in RC.rule_specs())  # name -> {replay column: value}


def read(path):
    if not Path(path).is_file():
        raise SystemExit(f'{path} not found: the run is not complete')
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def rule_name(row):
    """Name of the rule a replay / audit / probes row belongs to (None: no paper rule). As in
    analysis.stats, a spec that does not name vote_norm means k, and a blank vote_norm is k."""
    for name, spec in SPECS.items():
        want = {'vote_norm': 'k', **spec}
        have = {**row, 'vote_norm': 'k' if ST._norm(row.get('vote_norm')) is None else row['vote_norm']}
        if all(ST._norm(have.get(k)) == ST._norm(v) for k, v in want.items() if k != 'gallery' or k in have):
            return name
    return None


def named(df):
    """Adds the rule name, drops rows of no rule. The accepted / audit / probes tables carry no n_min, so it
    comes from the preset (without it the B4 variants, the primary rule among them, would match nothing)."""
    if 'preset' in df and 'n_min' not in df:
        df = df.assign(n_min=[RC.PRESETS.get(p, {}).get('n_min') for p in df.preset])
    df = df.assign(name=[rule_name(r) for r in df.to_dict('records')])
    return df[df['name'].notna()]


def headline(metrics, zero, truth, rules, cols=M_ID):
    """One row per rule: counts behind P1 and P2 (protocol 12.1) and the metrics with their intervals."""
    rows = []
    for name in rules:
        m = metrics[metrics.rule == name].set_index('metric')
        z = zero[zero.rule == name].set_index('category')
        wrong, ka = int(z.n_events['wrong_identity']), int(z.n_events['known_absent'])
        row = dict(rule=name, present_pairs=int(truth.present.sum()),
                   correct=int(z.n_units['wrong_identity']) - wrong)
        for k in cols:
            row.update({k: m.estimate[k], f'{k}_lo': m.ci_lo[k], f'{k}_hi': m.ci_hi[k]})
        row.update(P2=ka + wrong, known_absent=ka, wrong_identity=wrong)
        for cat, n in (('known_absent', ka), ('wrong_identity', wrong)):  # cluster bound only for zero counts
            row[f'{cat}_upper'] = z.cluster_upper[cat] if n == 0 else float('nan')
            row[f'{cat}_students_at_risk'] = int(z.n_clusters[cat])
        rows.append(row)
    return pd.DataFrame(rows)


def stats(replay, truth, audit, specs, n_boot):
    res = ST.analyze(replay, truth, specs, None, audit, n_boot, 0.95, RC.SEED, 101, 'identity')
    return res['metrics'], res['diffs'], res['zero_events']


def diff_rows(diffs, metrics=M_ID + ('recall_roster',)):
    d = diffs[diffs.metric.isin(metrics)]
    return d[['rule', 'reference', 'metric', 'diff', 'ci_lo', 'ci_hi']].rename(
        columns={'ci_lo': 'diff_lo', 'ci_hi': 'diff_hi'})


# ------------------------------------------------------------------ formats
def cells(df):
    """Text cells for md / tex: x, x_lo, x_hi become "x [lo, hi]"; NaN is "-"."""
    def fmt(v):
        if v is pd.NA:
            return '-'
        if isinstance(v, float):
            return '-' if pd.isna(v) else f'{v:.3f}' if v != int(v) or abs(v) <= 1 else str(int(v))
        return str(v)
    out = {}
    for c in df.columns:
        if c.endswith(('_lo', '_hi')) and c[:-3] in df.columns:
            continue
        if f'{c}_lo' in df.columns:
            out[c] = [fmt(x) if pd.isna(lo) else f'{fmt(x)} [{fmt(lo)}, {fmt(hi)}]'
                      for x, lo, hi in zip(df[c], df[f'{c}_lo'], df[f'{c}_hi'])]
        else:
            out[c] = [fmt(x) for x in df[c]]
    return pd.DataFrame(out)


def md(t):
    esc = lambda s: str(s).replace('|', '\\|')  # noqa: E731
    lines = [t.columns, ['---'] * len(t.columns), *t.values.tolist()]
    return '\n'.join('| ' + ' | '.join(esc(x) for x in r) + ' |' for r in lines) + '\n'


def tex(t):
    def esc(s):
        s = str(s)
        for c in '&%#_':
            s = s.replace(c, '\\' + c)
        return s.replace('|', '\\textbar{}')
    row = lambda r: ' & '.join(esc(x) for x in r) + ' \\\\'  # noqa: E731
    return '\n'.join([f"\\begin{{tabular}}{{{'l' * len(t.columns)}}}", '\\hline', row(t.columns), '\\hline',
                      *[row(r) for r in t.values.tolist()], '\\hline', '\\end{tabular}']) + '\n'


class Tables:
    def __init__(self, out):
        self.out, self.index, self.missing = Path(out), [], []
        self.out.mkdir(parents=True, exist_ok=True)

    def add(self, name, title, df, source):
        df = df.reset_index(drop=True)
        t = cells(df)
        df.to_csv(self.out / f'{name}.csv', index=False)
        (self.out / f'{name}.md').write_text(f'# {title}\n\n' + md(t))
        (self.out / f'{name}.tex').write_text(f'% {title}\n' + tex(t))
        self.index.append((name, title, source))

    def readme(self, head):
        lines = ['# Paper tables', '', *head, '', '| files (.csv .md .tex) | content | made from |', '|---|---|---|',
                 *[f'| {n} | {t} | {s} |' for n, t, s in self.index], '']
        if self.missing:
            lines += ['## Missing', '', *[f'- {m}' for m in self.missing], '']
        (self.out / 'README.md').write_text('\n'.join(lines))


# ------------------------------------------------------------------ tables
def primary_table(run, T, rules, label):
    """P1 and P2 of one run per class x session and pooled, one row per rule (the columns of T2)."""
    truth, audit = read(run / 'truth_all.csv'), run / 'audit' / 'audit_summary.csv'
    aud = read(audit) if audit.is_file() else pd.DataFrame()
    if len(aud):
        aud = named(aud[aud.level == 'session'])
    else:
        T.missing.append(f'{label}: no audit/audit_summary.csv (no unresolved counts)')
    sessions = list(dict.fromkeys(truth.session[truth.session.str.count(r'\|') == 1]))
    parts = []
    for scope in [*sessions, 'pooled']:
        d = run / 'stats_pooled' if scope == 'pooled' else run / 'stats_sessions' / scope.replace('|', '_')
        tr = truth[truth.session.isin(sessions if scope == 'pooled' else [scope])]
        h = headline(read(d / 'metrics.csv'), read(d / 'zero_events.csv'), tr, rules)
        if len(aud):
            a = aud[aud.block == 'all'] if scope == 'pooled' else aud[(aud.block == 'session') & (aud.session == scope)]
            for c in ('unresolved_present', 'unresolved_absent'):
                h[c] = [int(a[a['name'] == r][c].sum()) for r in h.rule]
        cls, ses = ('ALL', 'pooled') if scope == 'pooled' else scope.split('|')
        h.insert(0, 'class', cls)
        h.insert(1, 'session', ses)
        parts.append(h)
    return pd.concat(parts)


PRIMARY_SOURCE = 'stats_pooled/, stats_sessions/*/ (metrics.csv, zero_events.csv), audit/audit_summary.csv, truth_all.csv'


def t2_primary(run, T):
    T.add('T2_primary', 'P1 identity-correct recall and P2 false attendance, per class x session and pooled',
          primary_table(run, T, HEAD, 'T2/T8'), PRIMARY_SOURCE)


def t11_alt_labels(alt_run, alt_labels, T):
    """Sensitivity (protocol deviation D3): the primary rule and B2 on the alternative labels."""
    info = json.loads((alt_run / 'run_info.json').read_text()) if (alt_run / 'run_info.json').is_file() else {}
    if not info.get('statistics_run') or (info.get('guarded_classes') and not info.get('stats_cluster_by_identity')):
        raise SystemExit(f'{alt_run}: no finished run with statistics on the alternative labels; no T11 from it')
    classes = list(info.get('labels_sha1') or {})
    if not classes or info['labels_sha1'] != RC.labels_sha1(alt_labels, classes):
        raise SystemExit(f'{alt_run} was not run on the labels in {alt_labels} (labels_sha1 in its run_info.json)')
    T.add('T11_alt_labels', 'Sensitivity: primary rule and B2 on the alternative labels',
          primary_table(alt_run, T, RC.HEADLINE, 'T11'), f'{alt_run}: {PRIMARY_SOURCE}; labels {alt_labels}')


def t3_rules(run, T):
    d = run / 'stats_pooled'
    m, z, truth = read(d / 'metrics.csv'), read(d / 'zero_events.csv'), read(run / 'truth_all.csv')
    truth = truth[truth.session.str.count(r'\|') == 1]
    T.add('T3_rules', 'All rules, pooled over the test sessions', headline(m, z, truth, list(dict.fromkeys(m.rule))),
          'stats_pooled/metrics.csv, zero_events.csv')
    T.add('T3_diffs', 'Paired differences against the primary rule (rule minus B4n3vn)',
          diff_rows(read(d / 'diffs.csv')), 'stats_pooled/diffs.csv')


def t4_camera(run, T, n_boot):
    rep, truth = read(run / 'replay_all.csv'), read(run / 'truth_all.csv')
    cams = read(run / 'cameras_all.csv')
    aud = read(run / 'audit_all.csv') if (run / 'audit_all.csv').is_file() else None
    rep = rep[(rep.level == 'camera') & (rep.gallery == 'full')]
    seen = {f"{r['class']}|{r['session']}|{r['serial']}": r['seen'] for r in cams.to_dict('records')}
    parts = []
    for serial in sorted({s.split('|')[2] for s in rep.session}):
        rp = rep[rep.session.str.split('|').str[2] == serial]
        ss = set(rp.session)
        tr = truth[truth.session.isin(ss)]
        specs = [(n, {**SPECS[n], 'level': 'camera'}) for n in HEAD]
        m, _, z = stats(rp, tr, None if aud is None else aud[aud.session.isin(ss)], specs, n_boot)
        h = headline(m, z, tr, HEAD)
        h.insert(0, 'camera_serial', serial)
        h.insert(1, 'sessions', len(ss))
        h.insert(2, 'seen_sessions', sum(seen.get(s, 0) for s in ss))
        parts.append(h)
    T.add('T4_camera', 'Per camera (serial), truth of that camera', pd.concat(parts),
          'replay_all.csv (level camera), truth_all.csv, audit_all.csv, cameras_all.csv')
    groups = []
    for label in ('seen', 'unseen'):
        d = run / 'stats_camera' / label
        if d.is_dir():
            ss = {s for s, v in seen.items() if v == (label == 'seen')}
            h = headline(read(d / 'metrics.csv'), read(d / 'zero_events.csv'), truth[truth.session.isin(ss)], HEAD)
            h.insert(0, 'camera_group', label)
            groups.append(h)
    if len(groups) == 2:
        T.add('T4_seen_unseen', 'Seen vs unseen cameras', pd.concat(groups), 'stats_camera/{seen,unseen}/')


def t5_lco(run, T, n_boot):
    d = run / '_inputs' / 'lco'
    if not (d / 'replay.csv').is_file():
        T.missing.append('T5 leave-camera-out: the run has no leave-camera-out replays (--skip_lco?)')
        return
    rep, truth = read(d / 'replay.csv'), read(d / 'truth.csv')
    aud = read(d / 'audit.csv') if (d / 'audit.csv').is_file() else None
    values, diffs = [], []
    for name in RC.HEADLINE:  # reference = leave-out, so the difference is full minus leave-out
        specs = [(f'{name}_lco', {**SPECS[name], 'gallery': 'lco'}), (name, SPECS[name])]
        m, df, z = stats(rep, truth, aud, specs, n_boot)
        h = headline(m, z, truth, [name, f'{name}_lco'], M_ID + ('recall_roster',))
        values.append(h)
        diffs.append(diff_rows(df))
    T.add('T5_leave_camera_out', 'Full gallery and gallery without the camera, same clips and students',
          pd.concat(values), '_inputs/lco/{replay,truth,audit}.csv (= replay_lco.csv, truth_lco.csv, audit_lco_all.csv)')
    T.add('T5_lco_diffs', 'Paired differences, full minus leave-camera-out', pd.concat(diffs), 'same as T5')
    removed = [dict(**{'class': f.parent.parent.name}, camera_serial=f.parent.name[len('gallery_lco_'):-len('_src')],
                    removed=';'.join(f.read_text().split()) or '-')
               for f in sorted(run.glob('*/gallery_lco_*_src/removed_identities.txt'))]
    if removed:
        T.add('T5_lco_removed', 'Students removed from a leave-camera-out roster', pd.DataFrame(removed),
              '<class>/gallery_lco_*_src/removed_identities.txt')


def t6_baselines(run, baselines, T, n_boot):
    info = json.loads((run / 'run_info.json').read_text())
    truth = read(run / 'truth_all.csv')
    rows = lambda t: set(zip(t.session, t.identity, t.present))  # noqa: E731
    reps, auds, specs = [], [], []
    for emb, d in [('A', run), *baselines.items()]:
        if emb != 'A':
            other = json.loads((d / 'run_info.json').read_text())
            if other.get('labels_sha1') != info.get('labels_sha1') or rows(read(d / 'truth_all.csv')) != rows(truth):
                raise SystemExit(f'baseline {emb} ({d}): labels or truth differ from {run}')
        rep = read(d / 'replay_all.csv')
        reps.append(rep[(rep.level == 'session') & (rep.gallery == 'full')].assign(embedder=emb))
        auds.append(read(d / 'audit_all.csv').assign(embedder=emb))
        specs += [(f'{n}_{emb}', {**SPECS[n], 'embedder': emb, 'level': 'session'})
                  for n in ('B4n3vn', 'B2', 'B0', 'FAD_h3_s5')]
    m, diffs, z = stats(pd.concat(reps, ignore_index=True), truth, pd.concat(auds, ignore_index=True), specs, n_boot)
    h = headline(m, z, truth[truth.session.str.count(r'\|') == 1], [n for n, _ in specs])
    h.insert(1, 'embedder', [EMBEDDERS.get(s['embedder'], s['embedder']) for _, s in specs])
    T.add('T6_baselines', 'Embedders and rules side by side, same gallery faces, pooled', h,
          'replay_all.csv, audit_all.csv, truth_all.csv of ' + ', '.join(f'{e}={d}' for e, d in
                                                                        [('A', run), *baselines.items()]))
    T.add('T6_diffs', 'Paired differences against the primary rule on embedder A (row minus B4n3vn_A)',
          diff_rows(diffs), 'same as T6')


def t7_secondary(run, T):
    d = run / 'stats_pooled'
    m = read(d / 'metrics.csv')
    m = m[m.metric.isin(M_ROSTER + M_ID[1:])]
    wide = {'rule': list(dict.fromkeys(m.rule))}
    for k in M_ROSTER + M_ID[1:]:
        g = m[m.metric == k].set_index('rule')
        for col, src in ((k, 'estimate'), (f'{k}_lo', 'ci_lo'), (f'{k}_hi', 'ci_hi')):
            wide[col] = [g[src][r] for r in wide['rule']]
    T.add('T7_roster', 'Roster completion and identity-correct precision / F1, pooled', pd.DataFrame(wide),
          'stats_pooled/metrics.csv')
    ttc = read(d / 'ttc.csv').rename(columns={'median_a': 'median_reference_s', 'median_b': 'median_rule_s',
                                              'median_diff': 'diff_s', 'ci_lo': 'diff_s_lo', 'ci_hi': 'diff_s_hi'})
    T.add('T7_time_to_confirm', 'Time to confirm, on students correct under both rules', ttc, 'stats_pooled/ttc.csv')
    for name, title, stem, keep in (
            ('T7_face_rates', 'Per-face rates on labelled tracks', 'face_rates', ['metric', 'estimate', 'lo', 'hi',
                                                                                 'n_units', 'n_faces']),
            ('T7_probes', 'Non-enrolled probes', 'nonenrolled_probes', ['metric', 'estimate', 'lo', 'hi', 'n_units',
                                                                       'n_units_hit'])):
        f = run / 'probes' / f'{stem}.csv'
        if not f.is_file():
            T.missing.append(f'{name}: no probes/{stem}.csv')
            continue
        p = named(read(f).assign(gallery='full'))
        p = p[['class', 'name', *keep]].rename(columns={'name': 'rule', 'lo': 'estimate_lo', 'hi': 'estimate_hi'})
        T.add(name, title, p.sort_values(['class', 'rule', 'metric'], kind='stable'), f'probes/{stem}.csv')


def t8_audit(run, T):
    f = run / 'audit' / 'audit_summary.csv'
    if not f.is_file():
        T.missing.append('T8: no audit/audit_summary.csv')
        return
    a = read(f)
    a = named(a[a.level == 'session'])
    cols = [c for c in ('class', 'session', 'block', 'name', 'confirmations', 'correct', 'wrong', 'unresolved',
                        'unresolved_present', 'unresolved_absent', 'wrong_present', 'wrong_absent') if c in a]
    T.add('T8_audit', 'Audit of confirmations: correct / wrong / unresolved', a[cols].rename(
        columns={'name': 'rule'}).fillna(''), 'audit/audit_summary.csv')


def figure(run, T):
    cov = read(run / 'stats_pooled' / 'coverage.csv')
    for ext in ('png', 'pdf'):
        ST.plot_coverage(cov[cov.rule.isin(HEAD)], T.out / f'fig_coverage.{ext}')
    shutil.copy(run / 'stats_pooled' / 'coverage.png', T.out / 'fig_coverage_all_rules.png')


def t9_gallery(run, classes, T):
    steps, per_id = [], []
    for c in classes:
        d = run / c / 'gallery_full'
        steps.append(read(d / 'step_counts_v1.csv').assign(**{'class': c}))
        per_id.append(read(d / 'step_counts_per_id_v1.csv').assign(**{'class': c}).merge(
            read(d / 'gallery_vectors.csv').rename(columns={'identity': 'label', 'vectors': 'final_vectors'}),
            on='label', how='left'))
    first = lambda df: df[['class', *[c for c in df if c != 'class']]]  # noqa: E731
    T.add('T9_gallery_steps', 'Gallery faces per cleaning step', first(pd.concat(steps)),
          '<class>/gallery_full/step_counts_v1.csv')
    T.add('T9_gallery_students', 'Gallery vectors per student and cleaning step', first(pd.concat(per_id)),
          '<class>/gallery_full/step_counts_per_id_v1.csv, gallery_vectors.csv')
    T.add('T9_floor', 'Students below the plain-vote floor (rho x K vectors)', read(run / 'floor_table.csv'),
          'floor_table.csv')


def without_thresholds(args):
    """The passed-on arguments without the baseline thresholds (embedder A refuses them); "--x v" and "--x=v"."""
    out, skip = [], False
    for x in args:
        if skip:
            skip = False
        elif x.split('=')[0] in ('--tau', '--delta', '--rho', '--top_k', '--tau_b0', '--thresholds_file'):
            skip = '=' not in x
        else:
            out.append(x)
    return out


def make(run, baselines, out, n_boot, alt=None):
    """alt: (output folder of the run on the alternative labels, those labels) for T11, or None."""
    run, T = Path(run), Tables(out)
    if not (run / 'run_info.json').is_file():
        raise SystemExit(f'{run}/run_info.json not found: not a finished run of scripts/run_confirmatory.py')
    info = json.loads((run / 'run_info.json').read_text())
    if not info.get('statistics_run') or (info.get('guarded_classes') and not info.get('stats_cluster_by_identity')):
        raise SystemExit(f'{run}: the statistics did not run with student clusters; no tables from it')
    s = read(run / 'summary_all.csv').convert_dtypes()  # counts stay integers beside the enroll rows' blanks
    classes = list(dict.fromkeys(s['class']))
    T.add('T1_design', 'Sessions, clips, minutes, cameras, tracks and students', s, 'summary_all.csv')
    t2_primary(run, T)
    if alt:
        info_alt = alt[0] / 'run_info.json'
        if info_alt.is_file() and set(json.loads(info_alt.read_text()).get('labels_sha1') or {}) != set(classes):
            raise SystemExit(f'{alt[0]}: its classes differ from those of {run}')
        t11_alt_labels(*alt, T)
    t3_rules(run, T)
    t4_camera(run, T, n_boot)
    t5_lco(run, T, n_boot)
    if baselines:
        t6_baselines(run, baselines, T, n_boot)
    for e in ('Q', 'E', 'D'):
        if e not in baselines and not any(k.startswith(EMBEDDERS[e]) for k in baselines):
            T.missing.append(f'T6: no {EMBEDDERS[e]} run given or found (--baseline {e}=<out_root>)')
    t7_secondary(run, T)
    t8_audit(run, T)
    figure(run, T)
    T.index.append(('fig_coverage.png/.pdf, fig_coverage_all_rules.png', 'Coverage over time (headline rules; all)',
                    'stats_pooled/coverage.csv, coverage.png'))
    t9_gallery(run, classes, T)
    T.add('T10_low_vectors', f'Students with fewer than {RC.LOW_VECTORS} gallery vectors',
          read(run / 'low_vector_table.csv'), 'low_vector_table.csv')
    T.readme([f'Run: {run} (commit {info.get("commit")}, {info.get("time")}). Classes: {", ".join(classes)}. '
              f'Intervals: student-cluster bootstrap, seed {RC.SEED}; tables computed here use {n_boot} draws.',
              '', 'Not produced by any script: the adjudicated numbers of section 12.3 (manual, after the strict ones).'])
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument('--run_root', default=str(ROOT / RC.DEFAULT_OUT), help='embedder A output folder')
    ap.add_argument('--baseline', action='append', default=[], metavar='NAME=DIR',
                    help='baseline output folder (default: <run_root>_Q, _E, _D if they exist)')
    ap.add_argument('--out', help='default <run_root>/paper_tables')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--run', action='store_true', help='first run run_confirmatory.py where the output is missing')
    ap.add_argument('--emb', action='append', default=[], metavar='NAME=DIR',
                    help='with --run: embeddings of baseline NAME (Q, E or D take their recorded thresholds file; '
                    'other names need --tau ... in the passed-on arguments)')
    ap.add_argument('--alt_labels', help='alternative labels (downloads/labels_alt): table T11, from the run in '
                    '<run_root>_alt (made with --run where missing)')
    a, rest = ap.parse_known_args(argv)
    if rest and not a.run:
        ap.error(f'unknown arguments {rest} (only --run passes arguments on)')
    run = Path(a.run_root).resolve()
    pairs = lambda xs: {k: Path(v).resolve() for k, v in (x.split('=', 1) for x in xs)}  # noqa: E731
    baselines, embs = pairs(a.baseline), pairs(a.emb)
    for e in ('Q', 'E', 'D'):
        d = run.parent / f'{run.name}_{e}'
        if e not in baselines and (e in embs or (d / 'run_info.json').is_file()):
            baselines[e] = d
    for e in embs:
        baselines.setdefault(e, run.parent / f'{run.name}_{e}')
    alt = (run.parent / f'{run.name}_alt', Path(a.alt_labels).resolve()) if a.alt_labels else None
    if alt and not a.run and not (alt[0] / 'run_info.json').is_file():
        raise SystemExit(f'{alt[0]} has no run on the alternative labels: add --run')
    if a.run:
        common = [*rest, '--n_boot', str(a.n_boot)]
        if not (run / 'run_info.json').is_file():
            RC.main([*common, '--out_root', str(run)])
        if alt and not (alt[0] / 'run_info.json').is_file():  # the same runner, so the same guards
            RC.main([*without_thresholds(common), '--labels_root', str(alt[1]), '--set', 'primary', '--skip_lco', '--out_root', str(alt[0])])
        for e, emb in embs.items():
            if not (baselines[e] / 'run_info.json').is_file():
                thr = [] if '--tau' in rest else ['--thresholds_file', str(ROOT / RC.CALIB_DIR / f'thresholds_{e}.txt')]
                RC.main([*common, *thr, '--emb_root', str(emb), '--ref_root', str(run),
                         '--out_root', str(baselines[e])])
    T = make(run, baselines, a.out or run / 'paper_tables', a.n_boot, alt)
    print(f'{len(T.index)} tables / figures -> {T.out}' + ''.join(f'\nMISSING {m}' for m in T.missing))


if __name__ == '__main__':
    main()
