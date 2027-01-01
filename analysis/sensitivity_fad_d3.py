"""Two follow-up tables of the confirmatory test, from the finished runs (nothing under downloads/confirmatory*
or downloads/labels* is written).

  CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.sensitivity_fad_d3 fad_alt
  CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.sensitivity_fad_d3 d3

fad_alt: the Fadhilla rule (hits 3 / 5 s) on the alternative labels. The T11 run (downloads/confirmatory_alt)
already replayed and audited it; T11 only printed B4n3vn and B2. Same make_paper_tables code, FAD rows.
d3: results with and without the profile-only IDs (protocol deviation D3; flags of analysis/face_pose.py,
labels/<class>/face_pose.csv). "Without" = their vectors are dropped from the cleaned gallery (the other
vectors are bit-identical, no re-cleaning) and their rows from the truth; their labelled tracks stay in
labels.csv, so a confirmation caused by them still counts as wrong. Only classes with an enrolled flagged ID
are replayed again; the others keep the locked run's rows.
"""
import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

import faiss
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import stats as ST  # noqa: E402
from analysis.replay import Gallery  # noqa: E402
from scripts import make_paper_tables as MPT  # noqa: E402
from scripts import run_confirmatory as RC  # noqa: E402

RULES = ('B4n3vn', 'B2', 'FAD_h3_s5')  # the first is the reference of the paired differences
RUNS = [('b4n3vn', 'conf_b4_n3_vn', ['--preset', 'conf_b4_n3_vn']),
        ('b2', 'paper_b2', ['--preset', 'paper_b2']),
        ('fad', 'fad', ['--rule', 'FAD', '--tau', '0.62', '--sample_interval', '5', '--hits', '3'])]
N_BOOT = 10000
CLASSES = ('X', 'Y', 'Z', 'W')


def reduced_gallery(gallery, drop):
    """The gallery without the identities in drop; the remaining vectors are copied bit for bit."""
    keep = [i for i, lab in enumerate(gallery.labels) if lab not in drop]
    vecs = gallery.index.reconstruct_n(0, gallery.index.ntotal)[keep]
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return Gallery(index, gallery.labels[keep])


def cls_of(sessions):
    return sessions.astype(str).str.split('|').str[0]


def tables(replay, truth, audit, rules=RULES, n_boot=N_BOOT):
    """(values, diffs): per class (its sessions pooled) and pooled (class ALL), session-level rows."""
    specs = [(n, {**MPT.SPECS[n], 'level': 'session'}) for n in rules]
    values, diffs = [], []
    present_classes = [c for c in CLASSES if (cls_of(truth.session) == c).any()]
    for c in [*present_classes, 'ALL']:
        sel = lambda df, c=c: df if c == 'ALL' else df[cls_of(df.session) == c]  # noqa: E731
        tr = sel(truth)
        tr = tr[tr.session.str.count(r'\|') == 1]
        m, d, z = MPT.stats(sel(replay), tr, sel(audit), specs, n_boot)
        h = MPT.headline(m, z, tr, list(rules))
        h.insert(0, 'class', c)
        values.append(h)
        if len(rules) > 1:
            diffs.append(MPT.diff_rows(d, MPT.M_ID).assign(**{'class': c}))
    return pd.concat(values, ignore_index=True), pd.concat(diffs, ignore_index=True) if diffs else None


def load_run(run):
    return tuple(MPT.read(Path(run) / f) for f in ('replay_all.csv', 'truth_all.csv', 'audit_all.csv'))


def fad_alt(out):
    run = ROOT / 'downloads' / 'confirmatory_alt'
    T = MPT.Tables(out / '_unused')
    (out / '_unused').rmdir()
    t2 = MPT.primary_table(run, T, ('FAD_h3_s5', 'B4n3vn', 'B2'), 'T11')
    t2.to_csv(out / 'per_session.csv', index=False)
    replay, truth, audit = load_run(run)
    values, _ = tables(replay, truth, audit)
    values.to_csv(out / 'per_class.csv', index=False)
    # paired FAD - primary: the runner's own diffs.csv for pooled and per session
    parts = []
    for scope, d in [('pooled', run / 'stats_pooled'),
                     *[(p.name, p) for p in sorted((run / 'stats_sessions').iterdir())]]:
        x = MPT.diff_rows(MPT.read(d / 'diffs.csv'), MPT.M_ID)
        parts.append(x[x.rule == 'FAD_h3_s5'].assign(scope=scope))
    for c in CLASSES:
        _, d = tables(replay[cls_of(replay.session) == c], truth[cls_of(truth.session) == c],
                      audit[cls_of(audit.session) == c])
        parts.append(d[(d.rule == 'FAD_h3_s5') & (d['class'] == c)].drop(columns='class').assign(scope=c))
    pd.concat(parts, ignore_index=True).to_csv(out / 'diffs_fad_minus_primary.csv', index=False)


def flagged_ids(labels_root):
    out = {}
    for c in CLASSES:
        f = pd.read_csv(Path(labels_root) / c / 'face_pose.csv')
        out[c] = sorted(f.id[f.profile_only == 1])
    return out


def run_replay(cls_dir, gal_dir, out_dir, mapping):
    """The runner's replay commands for the three rules on one gallery -> (replay, accepted)."""
    reps, accs = [], []
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'REPLAY_STATS_CACHE': str(out_dir.parent / 'stats_cache')}
    for short, preset, extra in RUNS:
        out_csv, dump = out_dir / f'replay_{short}.csv', out_dir / f'accepted_{short}.csv'
        subprocess.run([sys.executable, '-m', 'analysis.replay', '--mapping', str(mapping), '--index',
                        str(gal_dir / 'index.faiss'), '--labels', str(gal_dir / 'labels.pkl'), *extra,
                        '--dump_accepted', str(dump), '--out', str(out_csv)], cwd=ROOT, env=env, check=True)
        tags = {'class': cls_dir.name, 'gallery': 'full', 'preset': preset, 'fad_prototypes': 0}
        reps.append(RC.tag(pd.read_csv(out_csv), **tags))
        accs.append(RC.tag(pd.read_csv(dump), **tags))
    return pd.concat(reps, ignore_index=True), pd.concat(accs, ignore_index=True)


def d3(out):
    run, labels_root = ROOT / 'downloads' / 'confirmatory', ROOT / 'downloads' / 'labels'
    flagged = flagged_ids(labels_root)
    replay, truth, audit = load_run(run)
    replay = replay[(replay.level == 'session') & (replay.gallery == 'full')]
    truth = truth[truth.session.str.count(r'\|') == 1]
    audit = audit[audit.session.str.count(r'\|') == 1]
    info, new_rep, new_acc, redo = [], [], [], []
    for c in CLASSES:
        g = Gallery.from_files(run / c / 'gallery_full' / 'index.faiss', run / c / 'gallery_full' / 'labels.pkl')
        labs = pd.read_csv(labels_root / c / 'labels.csv', dtype=str, keep_default_na=False)
        for i in flagged[c]:
            t = truth[(truth.identity == i)]
            info.append(dict(**{'class': c}, id=i, gallery_vectors=int((g.labels == i).sum()),
                             present_test_sessions=int(t.present.sum()), truth_rows=len(t),
                             labelled_sessions=';'.join(sorted(set(labs.log_dir[labs.identity == i])))))
        drop = set(flagged[c]) & set(g.labels)
        if not drop:
            continue
        redo.append(c)
        work = out / 'work' / c
        gal = work / 'gallery'
        gal.mkdir(parents=True, exist_ok=True)
        small = reduced_gallery(g, drop)
        faiss.write_index(small.index, str(gal / 'index.faiss'))
        with open(gal / 'labels.pkl', 'wb') as f:
            pickle.dump(list(small.labels), f)
        mapping = MPT.read(run / c / 'mapping.csv')
        mapping[mapping.session.str.count(r'\|') == 1].to_csv(work / 'mapping.csv', index=False)
        rp, ac = run_replay(run / c, gal, work, work / 'mapping.csv')
        new_rep.append(rp)
        new_acc.append(ac)
    pd.DataFrame(info).to_csv(out / 'flagged_ids.csv', index=False)
    drop_all = {i for v in flagged.values() for i in v}
    truth_b = truth[~truth.identity.isin(drop_all)]
    replay_b, audit_b = replay, audit
    if redo:
        work = out / 'work'
        rp, ac = pd.concat(new_rep, ignore_index=True), pd.concat(new_acc, ignore_index=True)
        for name, df in (('replay', rp), ('accepted', ac), ('truth', truth_b[cls_of(truth_b.session).isin(redo)])):
            df.to_csv(work / f'{name}_all.csv', index=False)
        subprocess.run([sys.executable, '-m', 'analysis.audit_confirmations', '--accepted', str(work / 'accepted_all.csv'),
                        '--replay', str(work / 'replay_all.csv'), '--labels',
                        *[str(labels_root / c / 'labels.csv') for c in redo], '--truth', str(work / 'truth_all.csv'),
                        '--out', str(work / 'audit')], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        replay_b = pd.concat([replay[~replay['class'].isin(redo)], rp], ignore_index=True)
        audit_b = pd.concat([audit[~cls_of(audit.session).isin(redo)], MPT.read(work / 'audit' / 'audit.csv')],
                            ignore_index=True)
    values, diffs = [], []
    for label, args in (('all_ids', (replay, truth, audit)), ('without_profile_only', (replay_b, truth_b, audit_b))):
        v, d = tables(*args)
        v.insert(1, 'ids', label)
        values.append(v)
        diffs.append(d.assign(ids=label))
    pd.concat(values, ignore_index=True).to_csv(out / 'results.csv', index=False)
    pd.concat(diffs, ignore_index=True).to_csv(out / 'diffs_vs_primary.csv', index=False)
    # did any accepted face of the locked run sit on a track of a flagged ID? (test sessions only)
    acc = MPT.read(run / 'accepted_all.csv')
    acc = acc[(acc.level == 'session') & acc.preset.isin([p for _, p, _ in RUNS])]
    if 'fad_prototypes' in acc:
        acc = acc[(acc.preset != 'fad') | ((acc.fad_prototypes == 0) & (acc.sample_interval == 5) & (acc.hits == 3))]
    lab = pd.concat([pd.read_csv(labels_root / c / 'labels.csv') for c in CLASSES])
    lab = lab[lab.identity.isin(drop_all)][['log_dir', 'camera', 'track_id', 'identity']]
    hit = acc.assign(log_dir=cls_log(acc.session)).merge(lab, on=['log_dir', 'camera', 'track_id'])
    (hit.groupby(['preset', 'identity', 'label']).size().rename('accepted_faces').reset_index()
     .to_csv(out / 'accepted_on_flagged_tracks.csv', index=False))


def cls_log(sessions):
    return sessions.astype(str).str.split('|').str[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('task', choices=['fad_alt', 'd3'])
    a = ap.parse_args(argv)
    out = ROOT / 'downloads' / 'results' / {'fad_alt': 'fad_alt', 'd3': 'd3_profile_only'}[a.task]
    out.mkdir(parents=True, exist_ok=True)
    {'fad_alt': fad_alt, 'd3': d3}[a.task](out)
    print('->', out)


if __name__ == '__main__':
    main()
