"""Confirmatory test end to end (docs/confirmatory_protocol.md sections 9, 10, 11, 13, 14, 17).

Per class: gallery (scripts/build_track_gallery.py --landmarks, scripts/clean_gallery.py with the frozen
defaults and the pose gate of scripts/face_pose.py GATE_MAIN, build_track_gallery --from_manifest), inputs
(scripts/make_confirmatory_inputs.py), replay of the primary preset conf_b4_n3 (B4, n_min 3, gap 0) and of
the secondary ones: paper_b0..paper_b4 and the FAD rule (tau 0.62; sample_interval 5 and 0; hits 3 and 2;
with and without --fad_prototypes), and the leave-camera-out replays (one gallery per seen camera,
conf_b4_n3 and paper_b2). Then the tables: pooled, per class x session, seen/unseen camera,
leave-camera-out, all through analysis.stats, plus analysis.probes (section 12.2).
--set primary runs only the headline rules (conf_b4_n3, paper_b2, FAD hits 3 / 5 s, no prototypes).
The gallery is gated by default (landmarks from the source video frames, so the videos named in
index.csv must be present); --no_pose_gate (sensitivity, own --out_root) leaves the gate out;
--landmarks_root reuses the landmark tables of an earlier run (baselines: same faces, same gate).
Only calls the commands of the protocol; every command is printed. CPU only (CUDA_VISIBLE_DEVICES= ).

  python scripts/run_confirmatory.py [--classes X Y Z] [--out_root downloads/confirmatory]

Baseline embedders (--emb_root): refused unless the thresholds are explicit and the output is separate.
Give --tau --delta --rho --tau_b0 [--top_k 200] or a file with lines "tau: 0.31" (also delta, rho, tau_b0,
top_k; default docs/baseline_thresholds.md if it exists), and an --out_root other than the default. Then only
B4 n_min 3, B2, B0 and FAD run: B2, B4 n_min 3 and FAD use the B2 point (FAD with tau = --tau), B0 its own
tau_b0; the embedder A thresholds are never used.

Outputs in --out_root: <class>/..., replay_all.csv (columns class, gallery, preset, fad_prototypes, level),
truth_all.csv, accepted_all.csv, cameras_all.csv, summary_all.csv (T1), replay_lco.csv, truth_lco.csv,
stats_pooled/, stats_sessions/<class>_<session>/, stats_camera/{seen,unseen}/, stats_lco/, run_info.json.
The audit (accepted faces traced to labelled tracks) is run for the full-gallery replays (audit/) and for the
leave-camera-out replays (audit_lco/); the lco statistics get the audit rows of both galleries.

analysis.stats needs --cluster_by identity (the protocol's resampling unit). If the installed stats has
no such option the statistics step stops with a clear message; --dev_session_clusters runs it with the old
session clusters anyway (dry runs on synthetic data only, never a result).
analysis/audit_confirmations.py is optional: without it the audit file is not written and the stats run
without --audit (strict numbers cannot be computed then; the message says so).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.track_cluster import CLASSES  # noqa: E402
from config.settings import PRESETS  # noqa: E402
from scripts.face_pose import GATE_MAIN  # noqa: E402

PY = sys.executable
CLEAN_DEFAULTS = ['--version', 'v1', '--dup_thr', '0.8', '--outlier_thr', '0.2', '--max_per_id', '1000',
                  '--mislabel_abs', '0.3', '--mislabel_pct', '2.0']
SEED = 20260101
FAD_GRID = [(h, s, p) for p in (0, 1) for h in (3, 2) for s in (5, 0)]
DEFAULT_OUT = 'downloads/confirmatory'
THRESHOLD_FILE = 'docs/baseline_thresholds.md'


def read_thresholds(path):
    """{name: float} for lines like "tau: 0.31", "- delta = 0.05" in a thresholds file."""
    found = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r'^\s*[-*]?\s*`?(tau_b0|tau|delta|rho|top_k)`?\s*[:=]\s*([0-9.]+)', line)
        if m:
            found[m.group(1)] = float(m.group(2))
    return found


def baseline_thresholds(a):
    """Thresholds of a baseline embedder run (--emb_root), or None for embedder A. Exits unless they
    are explicit (CLI or file) and --out_root is given and is not the default output of embedder A."""
    if not a.emb_root:
        return None
    cli = {k: getattr(a, k) for k in ('tau', 'delta', 'rho', 'tau_b0') if getattr(a, k) is not None}
    if cli and len(cli) < 4:
        raise SystemExit('--emb_root: give --tau, --delta, --rho and --tau_b0 together (B0 has its own tau)')
    if cli:
        thr = {**cli, 'top_k': a.top_k if a.top_k is not None else 200.0}
    else:
        path = Path(a.thresholds_file) if a.thresholds_file else ROOT / THRESHOLD_FILE
        if not path.exists():
            raise SystemExit(f'--emb_root needs explicit thresholds: --tau --delta --rho, or {path} '
                             '(ArcFace thresholds are never reused for another embedder)')
        thr = read_thresholds(path)
        missing = [k for k in ('tau', 'delta', 'rho', 'tau_b0') if k not in thr]
        if missing:
            raise SystemExit(f'{path}: no value for {missing} (lines like "tau: 0.31")')
        thr.setdefault('top_k', 200.0)
    if not a.out_root_given or Path(a.out_root).resolve() == (ROOT / DEFAULT_OUT).resolve():
        raise SystemExit('--emb_root needs its own --out_root (not the default); embedder A results '
                         'must not be overwritten or mixed')
    return thr


def run(cmd, ok_codes=(0,)):
    cmd = [str(c) for c in cmd]
    print('$ CUDA_VISIBLE_DEVICES= ' + ' '.join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}).returncode
    if rc not in ok_codes:
        raise SystemExit(f'command failed ({rc})')
    return rc


def stats_has_cluster_by():
    out = subprocess.run([PY, '-m', 'analysis.stats', '--help'], cwd=ROOT, capture_output=True, text=True).stdout
    return '--cluster_by' in out


PRIMARY = 'conf_b4_n3'  # the primary rule of the protocol (section 10): B4 with n_min 3, gap 0
RULES = [('B4n3', 'rule=B4,n_min=3'), ('B2', 'rule=B2'), ('B0', 'rule=B0'), ('B1', 'rule=B1'),
         ('B3', 'rule=B3'), ('B4', 'rule=B4,n_min=1')]
HEADLINE = ('B4n3', 'B2')  # next to FAD hits 3 / interval 5 s these are the rules of --set primary


def rule_specs(baseline=False, which='all'):
    """The --rule arguments of analysis.stats; the first (B4n3, the primary rule) is the reference of the
    paired differences. baseline: only the rules a baseline embedder runs (B4n3, B2, B0, FAD).
    which = 'primary': only the headline rules B4n3, B2 and FAD hits 3 / 5 s (no prototypes)."""
    names = HEADLINE if which == 'primary' else ('B4n3', 'B2', 'B0') if baseline else [n for n, _ in RULES]
    specs = [f'{n}:{dict(RULES)[n]},gallery=full' for n in names]
    for h, s, p in (FAD_GRID if which != 'primary' else [(3, 5, 0)]):
        name = f"FAD{'p' if p else ''}_h{h}_s{s}"
        specs.append(f'{name}:rule=FAD,hits={h},sample_interval={s},fad_prototypes={p},gallery=full')
    return specs


def restrict_replay(df, roster):
    """Replay rows with confirmations of identities outside roster removed (the leave-camera-out roster)."""
    df = df.copy()
    ids, ttcs, meds, ns = [], [], [], []
    for cid, ttc in zip(df.confirmed_ids.fillna(''), df.ttc_by_id.fillna('')):
        keep = [i for i in str(cid).split(';') if i and i in roster]
        pairs = [t for t in str(ttc).split(';') if t and t.rsplit('@', 1)[0] in roster]
        times = sorted(float(t.rsplit('@', 1)[1]) for t in pairs)
        ids.append(';'.join(keep))
        ttcs.append(';'.join(pairs))
        ns.append(len(keep))
        meds.append(float(pd.Series(times).median()) if times else float('nan'))
    df['confirmed_ids'], df['ttc_by_id'], df['confirmed'], df['ttc_median'] = ids, ttcs, ns, meds
    return df


def tag(df, **cols):
    for k, v in cols.items():
        df[k] = v
    df['level'] = ['session' if s.count('|') == 1 else 'camera' for s in df.session]
    return df


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out_root)
        self.logs = Path(a.emb_root or a.logs)
        self.thr = getattr(a, 'thr', None)  # baseline thresholds (--emb_root) or None
        # B2, B4 n_min 3 and FAD use the B2 point; B0 has its own tau (tau_b0), never the B2 tau
        self.override = [x for k, v in (self.thr or {}).items() if k != 'tau_b0' for x in (f'--{k}', f'{v:g}')]
        self.override_b0 = (['--tau', f"{self.thr['tau_b0']:g}", '--top_k', f"{self.thr['top_k']:g}"]
                            if self.thr else [])
        self.which = getattr(a, 'which', 'all')
        self.gate = getattr(a, 'pose_gate', False)

    def gallery(self, cls, enroll, name, exclude=None):
        """Builds <class>/<name> (source in <name>_src). Returns False if no face is left."""
        d = self.out / cls
        src, full = d / f'{name}_src', d / name
        cmd = [PY, 'scripts/build_track_gallery.py', '--class', cls, '--labels', Path(self.a.labels_root) / cls / 'labels.csv',
               '--logs', self.a.logs, '--enroll_session', enroll, '--index', self.a.index, '--out_dir', src]
        if self.a.emb_root:
            cmd += ['--emb_root', self.a.emb_root]
        if exclude:
            cmd += ['--exclude_serial', exclude]
        elif self.gate and getattr(self.a, 'landmarks_root', None):  # landmarks of an earlier run (same faces, other embedder)
            cmd += ['--landmarks_csv', Path(self.a.landmarks_root) / cls / 'gallery_full_src' / 'landmarks.csv']
        elif self.gate:
            cmd += ['--landmarks']  # SCRFD landmarks of every source face, from the video frames
        if run(cmd, ok_codes=(0, 3) if exclude else (0,)) == 3:
            print(f'{cls}: no faces left without {exclude}: leave-camera-out skipped for this serial')
            return False
        # leave-camera-out galleries reuse the landmark table of the full source (paths are the same)
        gate = ['--pose_csv', d / 'gallery_full_src' / 'landmarks.csv',
                *[x for k, v in GATE_MAIN.items() for x in (f'--pose_{k}', f'{v:g}')]] if self.gate else []
        run([PY, 'scripts/clean_gallery.py', '--gallery_dir', src, '--embeddings', src / 'embeddings.npy',
             '--list', src / 'list.txt', '--out_dir', full, *CLEAN_DEFAULTS, *gate])
        run([PY, 'scripts/build_track_gallery.py', '--class', cls, '--from_manifest', full / 'manifest_v1.csv',
             '--out_dir', full])
        return True

    def inputs(self, cls, enroll, tests, gal, out_dir, serial=None):
        cmd = [PY, 'scripts/make_confirmatory_inputs.py', '--class', cls, '--labels',
               Path(self.a.labels_root) / cls / 'labels.csv', '--index', self.a.index, '--logs', self.logs,
               '--enroll_session', enroll, '--test_sessions', *tests, '--gallery_labels', gal / 'labels.pkl',
               '--out_dir', out_dir]
        run(cmd + (['--only_serial', serial] if serial else []))

    def replay(self, mapping, gal, out_csv, dump, extra):
        run([PY, '-m', 'analysis.replay', '--mapping', mapping, '--index', gal / 'index.faiss',
             '--labels', gal / 'labels.pkl', *extra, '--dump_accepted', dump, '--out', out_csv])

    def run_class(self, cls, sessions):
        enroll, tests = sessions[0], sessions[1:]
        d, gal = self.out / cls, self.out / cls / 'gallery_full'
        self.gallery(cls, enroll, 'gallery_full')
        self.inputs(cls, enroll, tests, gal, d)
        parts, acc = [], []
        fad_tau = f"{self.thr['tau']:g}" if self.thr else '0.62'
        runs = [('b4n3', PRIMARY, ['--preset', PRIMARY, *self.override], 0)]
        presets = (2,) if self.which == 'primary' else (0, 2) if self.thr else range(5)
        runs += [(f'b{i}', f'paper_b{i}', ['--preset', f'paper_b{i}', *(self.override_b0 if i == 0 else self.override)], 0)
                 for i in presets]
        fad_grid = ('5', '3') if self.which == 'primary' else ('5,0', '3,2')
        runs += [(f"fad{'_proto' if p else ''}", 'fad', ['--rule', 'FAD', '--tau', fad_tau, '--sample_interval',
                                                         fad_grid[0], '--hits', fad_grid[1]]
                  + (['--fad_prototypes'] if p else []), p)
                 for p in ((0,) if self.which == 'primary' else (0, 1))]
        for short, preset, extra, proto in runs:
            out_csv, dump = d / f'replay_{short}_full.csv', d / f'accepted_{short}_full.csv'
            self.replay(d / 'mapping.csv', gal, out_csv, dump, extra)
            parts.append(tag(pd.read_csv(out_csv), **{'class': cls, 'gallery': 'full', 'preset': preset,
                                                      'fad_prototypes': proto}))
            acc.append(tag(pd.read_csv(dump), **{'class': cls, 'gallery': 'full', 'preset': preset,
                                                 'fad_prototypes': proto}))
        replay = pd.concat(parts, ignore_index=True)
        replay.to_csv(d / 'replay_full_all.csv', index=False)
        lco = [] if self.a.skip_lco else self.leave_camera_out(cls, enroll, tests, replay)
        return replay, pd.concat(acc, ignore_index=True), lco

    def leave_camera_out(self, cls, enroll, tests, replay):
        d = self.out / cls
        cams = pd.read_csv(d / 'cameras.csv')
        pairs = []
        for k in sorted(cams[cams.seen == 1].serial.unique()):
            g = d / f'gallery_lco_{k}'
            if not self.gallery(cls, enroll, f'gallery_lco_{k}', exclude=k):
                continue
            self.inputs(cls, enroll, tests, g, d / f'lco_{k}', serial=k)
            truth = pd.read_csv(d / f'lco_{k}' / 'truth.csv')
            roster, sess = set(truth.identity), set(truth.session)
            fulls, lcos, accs = [], [], []
            for preset, short in ((PRIMARY, 'b4n3'), ('paper_b2', 'b2')):  # primary rule and the paper rule
                out_csv, dump = d / f'lco_{k}' / f'replay_{short}.csv', d / f'lco_{k}' / f'accepted_{short}.csv'
                self.replay(d / f'lco_{k}' / 'mapping.csv', g, out_csv, dump, ['--preset', preset, *self.override])
                full = replay[(replay.preset == preset) & replay.session.isin(sess) & (replay.camera == 'ALL')]
                tags = {'class': cls, 'gallery': 'lco', 'lco_serial': k, 'preset': preset, 'fad_prototypes': 0}
                fulls.append(tag(restrict_replay(full, roster).assign(gallery='full', lco_serial=k)))
                lcos.append(tag(pd.read_csv(out_csv).assign(**tags)))
                accs.append(tag(pd.read_csv(dump).assign(**tags)))
            pairs.append((pd.concat(fulls, ignore_index=True), pd.concat(lcos, ignore_index=True), truth,
                          pd.concat(accs, ignore_index=True)))
        return pairs

    # ------------------------------------------------------------------ statistics
    def stats(self, name, replay, truth, audit, rules, out_dir):
        d = self.out / '_inputs' / name
        d.mkdir(parents=True, exist_ok=True)
        replay.to_csv(d / 'replay.csv', index=False)
        truth.to_csv(d / 'truth.csv', index=False)
        cmd = [PY, '-m', 'analysis.stats', '--replay', d / 'replay.csv', '--truth', d / 'truth.csv']
        if audit is not None:
            audit.to_csv(d / 'audit.csv', index=False)
            cmd += ['--audit', d / 'audit.csv']
        for r in rules:
            cmd += ['--rule', r]
        cmd += ['--n_boot', self.a.n_boot, '--seed', SEED, '--out_dir', out_dir]
        if self.cluster_by:
            cmd += ['--cluster_by', 'identity']
        run(cmd)

    def all_stats(self, replay, truth, audit, lco, cams):
        has = stats_has_cluster_by()
        self.cluster_by = has
        if not has and not self.a.dev_session_clusters:
            print('STATS NOT RUN: analysis.stats has no --cluster_by identity (lane L1). The protocol forbids '
                  'results with session clusters. Re-run when it exists (replay outputs are on disk), or use '
                  '--dev_session_clusters for a dry run on synthetic data.')
            return False
        if audit is None:
            print('NOTE: no audit file (analysis/audit_confirmations.py missing): identity-correct numbers '
                  'treat every confirmation of a present student as correct.')
        rules = rule_specs(bool(self.thr), self.which)
        sess_rules = [r + ',level=session' for r in rules]
        self.stats('pooled', replay, truth, audit, sess_rules, self.out / 'stats_pooled')
        for (cls, ses), g in replay[replay.level == 'session'].groupby(['class', 'session']):
            sl = lambda df, c=ses: df[df.session == c]
            self.stats(f'session_{cls}_{ses}'.replace('|', '_'), sl(replay), sl(truth),
                       None if audit is None else sl(audit), sess_rules,
                       self.out / 'stats_sessions' / ses.replace('|', '_'))
        seen = dict(zip(cams.apply(lambda r: f"{r['class']}|{r.session}|{r.serial}", axis=1), cams.seen))
        cam_rules = [r + ',level=camera' for r in rules]
        for flag, label in ((1, 'seen'), (0, 'unseen')):
            ss = {s for s, v in seen.items() if v == flag}
            rp = replay[replay.session.isin(ss) & (replay.level == 'camera')]
            if len(rp):
                self.stats(f'camera_{label}', rp, truth[truth.session.isin(ss)],
                           None if audit is None else audit[audit.session.isin(ss)], cam_rules,
                           self.out / 'stats_camera' / label)
        if len(lco):
            self.stats('lco', lco[0], lco[1], lco[2] if len(lco) > 2 else None, [f'{n}{s}:{dict(RULES)[n]},gallery={g}' for n in HEADLINE
                                                           for s, g in (('', 'full'), ('_lco', 'lco'))],
                       self.out / 'stats_lco')
        return True


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--classes', nargs='+', default=['X', 'Y', 'Z'])
    ap.add_argument('--classes_json', help='{"X": [enroll, test, ...]} instead of analysis.track_cluster.CLASSES')
    ap.add_argument('--labels_root', default='downloads/labels')
    ap.add_argument('--logs', default='downloads/logs')
    ap.add_argument('--index', default='downloads/logs/index.csv')
    ap.add_argument('--emb_root', help='other embedder (baselines): embeddings and replay logs from here')
    ap.add_argument('--out_root', help=f'default {DEFAULT_OUT}; required (and different) with --emb_root')
    for k in ('tau', 'delta', 'rho', 'top_k', 'tau_b0'):
        ap.add_argument(f'--{k}', type=float, help='baseline embedder threshold (with --emb_root)')
    ap.add_argument('--thresholds_file', help=f'baseline thresholds (default {THRESHOLD_FILE})')
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--set', dest='which', choices=['all', 'primary'], default='all',
                    help='primary: only the rules of the headline (B4 n_min 3, B2, FAD hits 3 / 5 s); '
                         'all: also B0, B1, B3, B4 n_min 1 and the FAD grid (secondary)')
    ap.add_argument('--no_pose_gate', dest='pose_gate', action='store_false',
                    help='gallery without the pose gate (sensitivity run; needs its own --out_root)')
    ap.add_argument('--landmarks_root', help='reuse <root>/<class>/gallery_full_src/landmarks.csv of an earlier '
                    'run (baseline embedders use the embedder-A landmarks: same faces, same gate)')
    ap.add_argument('--skip_lco', action='store_true', help='no leave-camera-out galleries and replays')
    ap.add_argument('--dev_session_clusters', action='store_true', help='dry runs only, see the docstring')
    a = ap.parse_args(argv)
    a.out_root_given = a.out_root is not None
    a.out_root = a.out_root or DEFAULT_OUT
    a.thr = baseline_thresholds(a)
    if not a.pose_gate and not a.out_root_given:
        raise SystemExit('--no_pose_gate needs its own --out_root (not the default): the gated results of '
                         'the protocol must not be overwritten or mixed')
    for k in ('labels_root', 'logs', 'index', 'emb_root', 'out_root', 'classes_json', 'landmarks_root'):
        if getattr(a, k):
            setattr(a, k, str(Path(getattr(a, k)).resolve()))
    classes = json.loads(Path(a.classes_json).read_text()) if a.classes_json else CLASSES
    r, out = Runner(a), Path(a.out_root)
    out.mkdir(parents=True, exist_ok=True)
    rep, acc, truth, cams, summ, lco_r, lco_t, lco_a = [], [], [], [], [], [], [], []
    for cls in a.classes:
        rp, ac, lco = r.run_class(cls, classes[cls])
        d = out / cls
        rep.append(rp)
        acc.append(ac)
        truth.append(pd.read_csv(d / 'truth.csv'))
        cams.append(pd.read_csv(d / 'cameras.csv'))
        summ.append(pd.read_csv(d / 'summary.csv'))
        for full, lc, t, ac in lco:
            lco_r += [full, lc]
            lco_t.append(t)
            lco_a.append(ac)
    replay, accepted = pd.concat(rep, ignore_index=True), pd.concat(acc, ignore_index=True)
    truth, cams = pd.concat(truth, ignore_index=True), pd.concat(cams, ignore_index=True)
    replay.to_csv(out / 'replay_all.csv', index=False)
    accepted.to_csv(out / 'accepted_all.csv', index=False)
    truth.to_csv(out / 'truth_all.csv', index=False)
    cams.to_csv(out / 'cameras_all.csv', index=False)
    pd.concat(summ, ignore_index=True).to_csv(out / 'summary_all.csv', index=False)
    lco = ()
    if lco_r:
        lco = (pd.concat(lco_r, ignore_index=True), pd.concat(lco_t, ignore_index=True))
        lco[0].to_csv(out / 'replay_lco.csv', index=False)
        lco[1].to_csv(out / 'truth_lco.csv', index=False)
    audit = None
    if (ROOT / 'analysis' / 'audit_confirmations.py').exists():
        labels = [Path(a.labels_root) / c / 'labels.csv' for c in a.classes]
        run([PY, '-m', 'analysis.audit_confirmations', '--accepted', out / 'accepted_all.csv', '--replay',
             out / 'replay_all.csv', '--labels', *labels, '--out', out / 'audit'])
        audit = pd.read_csv(out / 'audit' / 'audit.csv')
        audit.to_csv(out / 'audit_all.csv', index=False)
        if lco_a:  # lco galleries (B2 only: no replay needed) and the full-gallery rows of the same sessions
            pd.concat(lco_a, ignore_index=True).to_csv(out / 'accepted_lco.csv', index=False)
            run([PY, '-m', 'analysis.audit_confirmations', '--accepted', out / 'accepted_lco.csv',
                 '--replay', out / 'replay_lco.csv', '--labels', *labels, '--out', out / 'audit_lco'])
            lco_audit = pd.concat([audit[audit.session.isin(set(lco[0].session))],
                                   pd.read_csv(out / 'audit_lco' / 'audit.csv')], ignore_index=True)
            lco = (*lco, lco_audit)
            lco[2].to_csv(out / 'audit_lco_all.csv', index=False)
    if (ROOT / 'analysis' / 'probes.py').exists():  # section 12.2: non-enrolled probes, per-face rates
        run([PY, '-m', 'analysis.probes', '--accepted', out / 'accepted_all.csv', '--replay', out / 'replay_all.csv',
             '--labels', *[Path(a.labels_root) / c / 'labels.csv' for c in a.classes], '--truth', out / 'truth_all.csv',
             '--mapping', *[out / c / 'mapping.csv' for c in a.classes], '--n_boot', a.n_boot, '--out', out / 'probes'])
    done = r.all_stats(replay, truth, audit, lco, cams)
    (out / 'run_info.json').write_text(json.dumps(dict(
        commit=git('rev-parse', 'HEAD'), tags=git('tag', '--points-at', 'HEAD').split(),
        dirty=bool(git('status', '--porcelain')), time=time.strftime('%Y-%m-%d %H:%M:%S'),
        argv=sys.argv, python=PY, presets={k: PRESETS[k] for k in PRESETS}, statistics_run=done, pose_gate=GATE_MAIN if a.pose_gate else None, rule_set=a.which,
        stats_cluster_by_identity=stats_has_cluster_by(), audit_used=audit is not None), indent=1))
    print(f'done -> {out}')


if __name__ == '__main__':
    main()
