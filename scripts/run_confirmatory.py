"""Confirmatory test end to end (docs/confirmatory_protocol.md sections 9, 10, 11, 13, 14, 17).

Per class: gallery (scripts/build_track_gallery.py, scripts/clean_gallery.py with the frozen defaults,
build_track_gallery --from_manifest), inputs (scripts/make_confirmatory_inputs.py), replay of the primary
preset conf_b4_n3_vn (B4, n_min 3, gap 0, vote normalised by the candidate's gallery size) and of the
secondary ones: paper_b0..paper_b4 (paper_b2 is the paper rule, reported next to the primary rule), the
plain-vote B4 n_min 3 (conf_b4_n3), conf_b2_vn and the FAD rule (tau 0.62; sample_interval 5 and 0; hits 3
and 2; with and without --fad_prototypes), and the leave-camera-out replays (one gallery per seen camera,
conf_b4_n3_vn and paper_b2). Then the tables: pooled, per class x session, seen/unseen camera,
leave-camera-out, all through analysis.stats, plus analysis.probes (section 12.2) and low_vector_table.csv
(students with fewer than 25 gallery vectors, section 12.4).
--set primary runs only the headline rules (conf_b4_n3_vn, paper_b2, FAD hits 3 / 5 s, no prototypes) and
the two secondary vote variants.
Sensitivity run on the alternative labels (analysis/make_alt_labels.py, protocol deviation D3):
--labels_root downloads/labels_alt with its own --out_root; the same guards apply, and --write_locks also
records the alternative labels.csv that exist (make_paper_tables.py --alt_labels, table T11).
The gallery has NO pose gate by default (user decision 2026-12-16), so no video is read. --pose_gate
(sensitivity run, own --out_root) adds the gate: landmarks from the source video frames, so the videos named
in index.csv must be present. --landmarks_root reuses the landmark tables of an earlier run (with --pose_gate)
or, for baselines, the kept-face manifests of the embedder A run (same faces, same gate setting).
Only calls the commands of the protocol; every command is printed. CPU only (CUDA_VISIBLE_DEVICES= ).

  python scripts/run_confirmatory.py [--classes X Y Z W] [--out_root downloads/confirmatory]

Baseline embedders (--emb_root): refused unless the thresholds are explicit and the output is separate.
Give --tau --delta --rho --tau_b0 [--top_k 200] or a file with lines "tau: 0.31" (also delta, rho, tau_b0,
top_k; default docs/baseline_thresholds.md if it exists), and an --out_root other than the default. Then only
the primary rule (B4 n_min 3 with the normalised vote), B2 (plain vote), B0 and FAD run: all but B0 use the B2
point of that embedder (FAD with tau = --tau), B0 its own tau_b0; the embedder A thresholds are never used.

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
import hashlib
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
from scripts.build_track_gallery import CAMERA_OVERRIDES  # noqa: E402
from scripts.face_pose import GATE_MAIN  # noqa: E402

PY = sys.executable
CLEAN_DEFAULTS = ['--version', 'v1', '--dup_thr', '0.8', '--outlier_thr', '0.2', '--max_per_id', '1000',
                  '--mislabel_abs', '0.3', '--mislabel_pct', '2.0']
SEED = 20260101
FAD_GRID = [(h, s, p) for p in (0, 1) for h in (3, 2) for s in (5, 0)]
DEFAULT_OUT = 'downloads/confirmatory'
ALT_LABELS = 'labels_alt'  # downloads/labels_alt: the sensitivity labels, beside downloads/labels
THRESHOLD_FILE = 'docs/baseline_thresholds.md'
GUARD_TAGS = ('confirmatory-protocol-v1', 'confirmatory-labels-locked')
LOCK_FILE = 'docs/confirmatory_locks.sha1'
BASELINES_LOCK_FILE = 'docs/confirmatory_locks_baselines.sha1'  # embedder files, may be written after the first run
REAL_LOGS = ROOT / 'downloads' / 'logs'
LOCK_SUFFIXES = ('.csv', '.npy', '.json')
CALIB_DIR = 'downloads/results/baseline_calib_ungated'
KNOWN_EMBEDDERS = (('QCFace', 'Q'), ('E_', 'E'), ('D_', 'D'))  # folder name prefix -> letter
PROTECTED_SESSIONS = {s for ss in CLASSES.values() for s in ss}  # real X/Y/Z/W logs: guarded


def read_thresholds(path):
    """{name: float} for lines like "tau: 0.31", "- delta = 0.05" in a thresholds file."""
    found = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r'^\s*[-*]?\s*`?(tau_b0|tau|delta|rho|top_k)`?\s*[:=]\s*([0-9.]+)', line)
        if m:
            found[m.group(1)] = float(m.group(2))
    return found


def read_embedder(path):
    """The embedder a thresholds file is for: a line like "embedder: QCFace_ir100" (None if absent)."""
    for line in Path(path).read_text().splitlines():
        m = re.match(r'^\s*[-*]?\s*`?embedder`?\s*[:=]\s*(\S+)', line)
        if m:
            return m.group(1).strip('`')
    return None


def _slug(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


def known_letter(emb_root):
    name = Path(emb_root).name
    return next((l for pre, l in KNOWN_EMBEDDERS if name.startswith(pre)), None)


def reference_thresholds(letter, root=ROOT):
    """{source: thresholds} of a known baseline embedder: the per-model file and the values table of
    docs/baseline_thresholds.md (B0 row -> tau_b0, B2 row -> tau, delta, rho)."""
    out = {}
    f = Path(root) / CALIB_DIR / f'thresholds_{letter}.txt'
    if f.exists():
        out[str(f)] = {'top_k': 200.0, **read_thresholds(f)}
    doc = Path(root) / THRESHOLD_FILE
    if doc.exists():
        t = {'top_k': 200.0}
        for line in doc.read_text().splitlines():
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if line.startswith('|') and len(c) >= 5 and f'({letter})' in c[0]:
                try:
                    if c[1] == 'B0':
                        t['tau_b0'] = float(c[2])
                    elif c[1] == 'B2':
                        t.update(tau=float(c[2]), delta=float(c[3]), rho=float(c[4]))
                except ValueError:
                    pass
        if {'tau', 'delta', 'rho', 'tau_b0'} <= set(t):
            out[THRESHOLD_FILE] = t
    return out


def baseline_thresholds(a):
    """Thresholds of a baseline embedder run (--emb_root), or None for embedder A. Exits unless they
    are explicit (CLI or file) and --out_root is given and is not the default output of embedder A.
    A thresholds file must name the embedder (line "embedder: <name of the --emb_root folder>")."""
    if not a.emb_root:
        given = [f'--{k}' for k in ('tau', 'delta', 'rho', 'top_k', 'tau_b0', 'thresholds_file')
                 if getattr(a, k, None) is not None]
        if given:
            raise SystemExit(f'{" ".join(given)} only apply to a baseline embedder (--emb_root); embedder A '
                             'always runs the frozen presets')
        return None
    cli = {k: getattr(a, k) for k in ('tau', 'delta', 'rho', 'tau_b0') if getattr(a, k) is not None}
    if cli and len(cli) < 4:
        raise SystemExit('--emb_root: give --tau, --delta, --rho and --tau_b0 together (B0 has its own tau)')
    if cli:
        thr = {**cli, 'top_k': a.top_k if a.top_k is not None else 200.0}
        a.thr_source = 'command line'
        letter = known_letter(a.emb_root)
        if letter:  # a known embedder (Q, E, D): the command line must repeat the recorded values
            ref = reference_thresholds(letter)
            hit = [src for src, t in ref.items() if all(abs(t.get(k, -1) - v) < 1e-9 for k, v in thr.items())]
            if not hit:
                raise SystemExit(f'embedder {letter}: --tau/--delta/--rho/--tau_b0/--top_k {thr} differ from the '
                                 f'recorded values {ref or "(none found)"} in {THRESHOLD_FILE} / the per-model file')
            a.thr_source = 'command line, equal to ' + ' and '.join(hit)
    else:
        a.thr_source = str(a.thresholds_file or THRESHOLD_FILE)
        path = Path(a.thresholds_file) if a.thresholds_file else ROOT / THRESHOLD_FILE
        if not path.exists():
            raise SystemExit(f'--emb_root needs explicit thresholds: --tau --delta --rho, or {path} '
                             '(ArcFace thresholds are never reused for another embedder)')
        thr = read_thresholds(path)
        named = read_embedder(path)
        if named is None or _slug(named) != _slug(Path(a.emb_root).name):
            raise SystemExit(f'{path} is for embedder {named!r} but --emb_root is {Path(a.emb_root).name!r}: '
                             'add a line "embedder: <emb_root folder name>" that matches (thresholds of '
                             'another embedder must never be used)')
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


PRIMARY = 'conf_b4_n3_vn'  # the primary rule (protocol section 10): B4, n_min 3, gap 0, vote / min(K, candidate vectors)
# Every spec names its vote_norm: B4n3vn and B2vn are "candidate", all others "k" (analysis.stats reads a spec
# without vote_norm as "k"), so B4n3vn (primary) and B4n3 (plain vote) never select each other's rows.
RULES = [('B4n3vn', 'rule=B4,n_min=3,vote_norm=candidate'), ('B2', 'rule=B2'), ('B0', 'rule=B0'),
         ('B1', 'rule=B1'), ('B3', 'rule=B3'), ('B4', 'rule=B4,n_min=1'),
         ('B4n3', 'rule=B4,n_min=3,vote_norm=k'), ('B2vn', 'rule=B2,vote_norm=candidate')]
HEADLINE = ('B4n3vn', 'B2')  # next to FAD hits 3 / interval 5 s these are the rules of --set primary
# SECONDARY (protocol section 10), after everything else: the plain-vote B4 n_min 3 and B2 with the normalised
# vote. Own presets and own rows; never the reference and never mixed with the primary rule or B2.
SECONDARY_RULES = ('B4n3', 'B2vn')
SECONDARY_PRESETS = (('b4n3', 'conf_b4_n3'), ('b2vn', 'conf_b2_vn'))
LOW_VECTORS = 25  # protocol section 12.4: students with fewer gallery vectors get their own descriptive row


def rule_specs(baseline=False, which='all'):
    """The --rule arguments of analysis.stats; the first (B4n3vn, the primary rule) is the reference of the
    paired differences. baseline: only the rules a baseline embedder runs (B4n3vn, B2, B0, FAD).
    which = 'primary': only the headline rules B4n3vn, B2 and FAD hits 3 / 5 s (no prototypes)."""
    names = HEADLINE if which == 'primary' else ('B4n3vn', 'B2', 'B0') if baseline else \
        [n for n, _ in RULES if n not in SECONDARY_RULES]
    specs = [f'{n}:{dict(RULES)[n]},gallery=full' for n in names]
    for h, s, p in (FAD_GRID if which != 'primary' else [(3, 5, 0)]):
        name = f"FAD{'p' if p else ''}_h{h}_s{s}"
        specs.append(f'{name}:rule=FAD,hits={h},sample_interval={s},fad_prototypes={p},gallery=full')
    if not baseline:  # the secondary variant, after everything else (the first rule stays the reference)
        specs += [f'{n}:{dict(RULES)[n]},gallery=full' for n in SECONDARY_RULES]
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


def low_vector_table(replay, truth, audit, vectors, classes, limit=LOW_VECTORS):
    """Students with fewer than `limit` vectors in the gallery used (protocol section 12.4), per class and
    pooled (class ALL), for the primary rule and B2 (full gallery, session level). Same definitions as the
    primary endpoints (analysis.stats.rule_tables); nobody is dropped from the primary tables. One row per
    class and rule, zero rows kept. Columns: n_enrolled, n_low (students below the limit), present_pairs
    (student x session pairs of these students that are present), correct_id (present, confirmed, not the
    audit's wrong identity), missed (present, not confirmed), wrong_identity (present, confirmed by someone
    else's tracks), false_attendance (confirmed but not present, identity in the group), p2 (false_attendance +
    wrong_identity: the P2 count of the protocol restricted to the group), recall_id.
    vectors: DataFrame class, identity, vectors. audit may be None (then no confirmation is wrong)."""
    from analysis import stats as ST
    present, absent, _ = ST.read_truth(truth)
    aud = ST.read_audit(audit)
    rep = replay[replay.level == 'session']
    low = {(c, str(i)) for c, i, n in zip(vectors['class'], vectors.identity, vectors.vectors) if n < limit}
    rows = []
    for name in HEADLINE:
        _, spec = ST.parse_spec(f'{name}:{dict(RULES)[name]},gallery=full')
        _, ev = ST.rule_tables(ST.select_rows(rep, spec), name, present, absent, {}, aud)
        ev['class'] = ev.session.str.split('|').str[0]
        ev['low'] = [(c, str(i)) in low for c, i in zip(ev['class'], ev.identity)]
        for cls in [*classes, 'ALL']:
            sub = ev[ev.low & ((ev['class'] == cls) | (cls == 'ALL'))]
            v = vectors if cls == 'ALL' else vectors[vectors['class'] == cls]
            p = sub[sub.present]
            correct = int(p.correct.sum())
            rows.append(dict(**{'class': cls}, rule=name, vote_norm=spec.get('vote_norm', 'k'),
                             limit=limit, n_enrolled=len(v), n_low=int((v.vectors < limit).sum()),
                             present_pairs=len(p), correct_id=correct, missed=int((~p.confirmed).sum()),
                             wrong_identity=int((p.confirmed & ~p.correct).sum()),
                             false_attendance=int((sub.confirmed & ~sub.present).sum()),
                             p2=int((sub.confirmed & ~sub.present).sum() + (p.confirmed & ~p.correct).sum()),
                             recall_id=correct / len(p) if len(p) else float('nan')))
    return pd.DataFrame(rows)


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
        self.gate = bool(getattr(a, 'pose_gate', False))  # off unless --pose_gate (sensitivity run)
        self.floor = []  # enrolled students below rho * K gallery vectors (protocol section 9)
        p = PRESETS['paper_b2']
        self.floor_rho = float((self.thr or {}).get('rho', p['rho']))
        self.floor_k = float((self.thr or {}).get('top_k', p['top_k']))

    def gallery(self, cls, enroll, name, exclude=None):
        """Builds <class>/<name> (source in <name>_src). Returns False if no face is left."""
        d = self.out / cls
        src, full = d / f'{name}_src', d / name
        cmd = [PY, 'scripts/build_track_gallery.py', '--class', cls, '--labels', Path(self.a.labels_root) / cls / 'labels.csv',
               '--logs', self.a.logs, '--enroll_session', enroll, '--index', self.a.index, '--out_dir', src]
        if getattr(self.a, 'camera_overrides', None):
            cmd += ['--camera_overrides', self.a.camera_overrides]
        if self.a.emb_root:
            cmd += ['--emb_root', self.a.emb_root]
        if exclude:
            cmd += ['--exclude_serial', exclude]
        elif self.a.emb_root:
            pass  # same faces as embedder A (its manifest below); no landmarks needed
        elif self.gate and getattr(self.a, 'landmarks_root', None):  # landmarks of an earlier run (same faces, other embedder)
            cmd += ['--landmarks_csv', Path(self.a.landmarks_root) / cls / 'gallery_full_src' / 'landmarks.csv']
        elif self.gate:
            cmd += ['--landmarks']  # SCRFD landmarks of every source face, from the video frames
        if run(cmd, ok_codes=(0, 3) if exclude else (0,)) == 3:
            print(f'{cls}: no faces left without {exclude}: leave-camera-out skipped for this serial')
            return False
        if self.a.emb_root:  # baseline: embedder A's kept-face manifest, this embedder's vectors of the same faces
            ref = Path(self.a.landmarks_root) / cls / name / 'manifest_v1.csv'
            if not ref.exists():
                raise SystemExit(f'{ref} not found: --ref_root must be the output of the embedder A run '
                                 '(its kept-face manifest defines the baseline gallery)')
            run([PY, 'scripts/build_track_gallery.py', '--class', cls, '--from_manifest', ref, '--src_dir', src,
                 '--same_faces', '--out_dir', full])
            self.note_floor(cls, name, full)
            return True
        # leave-camera-out galleries reuse the landmark table of the full source (paths are the same)
        gate = ['--pose_csv', d / 'gallery_full_src' / 'landmarks.csv',
                *[x for k, v in GATE_MAIN.items() for x in (f'--pose_{k}', f'{v:g}')]] if self.gate else []
        run([PY, 'scripts/clean_gallery.py', '--gallery_dir', src, '--embeddings', src / 'embeddings.npy',
             '--list', src / 'list.txt', '--out_dir', full, *CLEAN_DEFAULTS, *gate])
        run([PY, 'scripts/build_track_gallery.py', '--class', cls, '--from_manifest', full / 'manifest_v1.csv',
             '--out_dir', full])
        self.note_floor(cls, name, full)
        return True

    def note_floor(self, cls, name, full):
        """Enrolled students with fewer than rho * K vectors: B2/B3/B4 cannot confirm them (protocol 9-10)."""
        v = pd.read_csv(full / 'gallery_vectors.csv')
        v = v[v.vectors < self.floor_rho * self.floor_k]
        self.floor += [dict(**{'class': cls}, gallery=name, identity=i, vectors=int(n),
                            floor=self.floor_rho * self.floor_k, rho=self.floor_rho, top_k=self.floor_k)
                       for i, n in zip(v.identity, v.vectors)]

    def inputs(self, cls, enroll, tests, gal, out_dir, serial=None):
        cmd = [PY, 'scripts/make_confirmatory_inputs.py', '--class', cls, '--labels',
               Path(self.a.labels_root) / cls / 'labels.csv', '--index', self.a.index, '--logs', self.logs,
               '--enroll_session', enroll, '--test_sessions', *tests, '--gallery_labels', gal / 'labels.pkl',
               '--out_dir', out_dir]
        if self.a.emb_root:  # every clip usable in the extraction logs must be usable in the embedder root
            cmd += ['--ref_logs', self.a.logs]
        if getattr(self.a, 'camera_overrides', None):
            cmd += ['--camera_overrides', self.a.camera_overrides]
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
        runs = [('b4n3vn', PRIMARY, ['--preset', PRIMARY, *self.override], 0)]
        presets = (2,) if self.which == 'primary' else (0, 2) if self.thr else range(5)
        runs += [(f'b{i}', f'paper_b{i}', ['--preset', f'paper_b{i}', *(self.override_b0 if i == 0 else self.override)], 0)
                 for i in presets]
        fad_grid = ('5', '3') if self.which == 'primary' else ('5,0', '3,2')
        runs += [(f"fad{'_proto' if p else ''}", 'fad', ['--rule', 'FAD', '--tau', fad_tau, '--sample_interval',
                                                         fad_grid[0], '--hits', fad_grid[1]]
                  + (['--fad_prototypes'] if p else []), p)
                 for p in ((0,) if self.which == 'primary' else (0, 1))]
        if not self.thr:  # SECONDARY (a baseline embedder runs only B4n3vn, B2, B0, FAD)
            runs += [(short, preset, ['--preset', preset], 0) for short, preset in SECONDARY_PRESETS]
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
            for preset, short in ((PRIMARY, 'b4n3vn'), ('paper_b2', 'b2')):  # primary rule and the paper rule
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

    def compare_embedders(self, replay, truth, audit):
        """Paired comparison of embedder A (the --ref_root run) and this baseline embedder on the headline
        rules (B4n3, B2): both replay tables concatenated with an embedder column, one statistics call,
        the first rule (B4n3 of A) is the reference of the paired differences (protocol section 14)."""
        ref = Path(self.a.landmarks_root)
        ref_run_info(ref, self.a.labels_root, self.a.classes)  # same labels, or stop
        files = [ref / f for f in ('replay_all.csv', 'audit_all.csv', 'truth_all.csv')]
        if audit is None or not all(f.exists() for f in files):
            print(f'NOTE: no paired embedder comparison: {ref} lacks replay_all.csv, audit_all.csv or truth_all.csv')
            return False
        ra, aa, ta = (pd.read_csv(f) for f in files)
        rows = lambda t: set(zip(t.session.astype(str), t.identity.astype(str), t.present.astype(int)))  # noqa: E731
        if rows(ta) != rows(truth):
            raise SystemExit('paired embedder comparison: the truth of the two runs differs (sessions, roster or '
                             'who is present): both runs must use the same labels and clips')
        name = re.sub(r'[^A-Za-z0-9_]', '_', Path(self.a.emb_root).name)
        both_r = pd.concat([ra.assign(embedder='A'), replay.assign(embedder=name)], ignore_index=True)
        both_a = pd.concat([aa.assign(embedder='A'), audit.assign(embedder=name)], ignore_index=True)
        rules = [f"{n}_{e}:{dict(RULES)[n]},embedder={e},gallery=full,level=session"
                 for n in HEADLINE for e in ('A', name)]
        self.stats('embedders', both_r, truth, both_a, rules, self.out / 'stats_embedders')
        return True


def git(*args, root=ROOT):
    return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True).stdout.strip()


def git_rc(*args, root=ROOT):
    return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True).returncode


def tag_ancestry(root=ROOT):
    """({guard tag: is an ancestor of HEAD}, [every confirmatory-* tag that is an ancestor of HEAD])."""
    def anc(t):
        return git_rc('merge-base', '--is-ancestor', f'refs/tags/{t}', 'HEAD', root=root) == 0
    have = [t for t in git('tag', '--list', 'confirmatory-*', root=root).split() if anc(t)]
    return {t: t in have for t in GUARD_TAGS}, have


def norm_session(s):
    """Session name without directory part or trailing slashes."""
    return Path(str(s).rstrip('/\\')).name


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def _real_csvs(real_logs):
    """{size: [paths]} of the clip csv logs of the real X/Y/Z/W sessions."""
    out = {}
    for s in sorted(PROTECTED_SESSIONS):
        for p in sorted((Path(real_logs) / s).glob('*.csv')):
            out.setdefault(p.stat().st_size, []).append(p)
    return out


def protected_classes(classes, cfg, logs=None, emb_root=None, real_logs=REAL_LOGS):
    """Classes that are, or may be, the real X/Y/Z/W: a session name (trailing slashes ignored) of
    analysis.track_cluster.CLASSES; or a log folder that resolves (symlinks too) to a real X/Y/Z/W session
    folder; or a clip .csv under --logs / --emb_root with the same sha1 as a real X/Y/Z/W log. Synthetic
    worlds and class_1 are not guarded. Stops honest mistakes (renamed sessions), not an attacker."""
    real_dirs = {(Path(real_logs) / s).resolve() for s in PROTECTED_SESSIONS}
    real = None
    out = []
    for c in classes:
        sess = [norm_session(x) for x in cfg[c]]
        hit = bool(set(sess) & PROTECTED_SESSIONS)
        for root in ([] if hit else [r for r in (logs, emb_root) if r]):
            for s in sess:
                d = (Path(root) / s).resolve()
                if d in real_dirs:
                    hit = True
                elif d.is_dir():
                    real = _real_csvs(real_logs) if real is None else real
                    for p in d.glob('*.csv'):
                        if any(file_sha1(p) == file_sha1(q) for q in real.get(p.stat().st_size, [])):
                            hit = True
                            break
                if hit:
                    break
            if hit:
                break
        if hit:
            out.append(c)
    return out


def lock_inputs(cfg, classes, logs, index, labels_root, overrides, emb_root=None):
    """Every file a run reads, resolved: the .csv/.npy/.json of each session folder of the classes under
    logs (or, with emb_root, under emb_root: the baselines' own lock), and without emb_root also index.csv,
    the camera overrides and the labels.csv of each class. Stops if a session folder is missing."""
    files = set()
    if not emb_root:
        files |= {Path(index).resolve(), Path(overrides).resolve()}
        files |= {(Path(labels_root) / c / 'labels.csv').resolve() for c in classes}
    for c in classes:
        for s in cfg[c]:
            d = Path(emb_root or logs) / norm_session(s)
            found = [p for p in d.iterdir() if p.is_file() and p.suffix in LOCK_SUFFIXES] if d.is_dir() else []
            if not found:
                raise SystemExit(f'no log files in {d}')
            files |= {p.resolve() for p in found}
    return sorted(files)


def alt_label_files(labels_root, classes):
    """The alternative labels (analysis/make_alt_labels.py, sensitivity table T11) that exist: the folder
    labels_alt beside labels_root, one labels.csv per class. Secondary: locked when present, never required."""
    alt = Path(labels_root).parent / ALT_LABELS
    return [p.resolve() for c in classes if (p := alt / c / 'labels.csv').is_file()]


def write_locks(path, files, root=ROOT):
    """Writes "<sha1>  <path>" lines (paths relative to the repo root when inside it); never overwrites."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f'{path} exists: lock files are never overwritten')
    lines = []
    for p in files:
        try:
            shown = p.relative_to(Path(root).resolve())
        except ValueError:
            shown = p
        lines.append(f'{file_sha1(p)}  {shown}')
    path.write_text('\n'.join(lines) + '\n')
    return len(lines)


def _verify_lock(lock, root, bad):
    """Resolved paths listed in a lock file; appends the problems (wrong sha1, missing file) to bad."""
    listed = set()
    entries = [re.match(r'^([0-9a-f]{40}) [ *](.+)$', l) for l in lock.read_text().splitlines() if l.strip()]
    if not entries or None in entries:
        bad.append(f'{lock.name} is empty or has lines that are not "<sha1>  <path>"')
        return listed
    wrong = []
    for m in entries:
        p = (root / m.group(2)).resolve()
        listed.add(p)
        if not p.is_file() or file_sha1(p) != m.group(1):
            wrong.append(m.group(2))
    if wrong:
        bad.append(f'{len(wrong)} files differ from {lock.name} or are missing, e.g. {wrong[:3]}')
    return listed


def check_locks(guarded, labels_root, root=ROOT, cfg=None, needed=(), baseline_needed=None):
    """Refuses (SystemExit) a replay of real X/Y/Z/W classes unless: both tags exist and are ancestors of
    HEAD; tracked files are clean; the sessions and their roles equal analysis.track_cluster.CLASSES (cfg);
    docs/confirmatory_locks.sha1 matches every file it lists and lists the labels.csv of each guarded class
    and every file in needed (the inputs actually read); for a baseline run (baseline_needed given) the
    second lock docs/confirmatory_locks_baselines.sha1 does the same for the embedder files.
    Returns the sha1 of the lock file."""
    root = Path(root)
    bad = []
    for t in GUARD_TAGS:
        if git_rc('rev-parse', '-q', '--verify', f'refs/tags/{t}', root=root) != 0:
            bad.append(f'tag {t} does not exist')
        elif git_rc('merge-base', '--is-ancestor', f'refs/tags/{t}', 'HEAD', root=root) != 0:
            bad.append(f'tag {t} is not an ancestor of HEAD')
    if git('status', '--porcelain', '--untracked-files=no', root=root):
        bad.append('tracked files have uncommitted changes (commit first)')
    for c in guarded if cfg is not None else ():
        if [norm_session(x) for x in cfg[c]] != CLASSES.get(c):
            bad.append(f'class {c}: sessions {cfg[c]} are not the protocol sessions {CLASSES.get(c)} '
                       '(first = enroll, others = test)')
    lock, listed = root / LOCK_FILE, set()
    if not lock.exists():
        bad.append(f'{LOCK_FILE} does not exist')
    else:
        listed = _verify_lock(lock, root, bad)
        for c in guarded:
            lab = (Path(labels_root) / c / 'labels.csv').resolve()
            if lab not in listed:
                bad.append(f'{LOCK_FILE} does not list the labels of class {c} ({lab})')
        absent = [p for p in needed if Path(p).resolve() not in listed]
        if absent:
            bad.append(f'{len(absent)} input files are not in {LOCK_FILE}, e.g. {[str(p) for p in absent[:3]]}')
    missing = [p for p in needed if not Path(p).is_file()]
    if missing:
        bad.append(f'input files do not exist: {[str(p) for p in missing[:3]]}')
    if baseline_needed is not None:
        blk = root / BASELINES_LOCK_FILE
        if not blk.exists():
            bad.append(f'{BASELINES_LOCK_FILE} does not exist (embedder files are locked there)')
        else:
            blisted = _verify_lock(blk, root, bad)
            absent = [p for p in baseline_needed if Path(p).resolve() not in blisted]
            if absent:
                bad.append(f'{len(absent)} embedder files are not in {BASELINES_LOCK_FILE}, e.g. '
                           f'{[str(p) for p in absent[:3]]}')
    if bad:
        raise SystemExit('REFUSED: replay of real X/Y/Z/W classes ' + '/'.join(guarded) + ' needs the frozen '
                         'protocol (docs/confirmatory_protocol.md section 15): ' + '; '.join(bad))
    return file_sha1(lock)


def changed_since(tag, root=ROOT):
    """Tracked files that differ between the tag and the working tree (None if the tag does not exist)."""
    if git_rc('rev-parse', '-q', '--verify', f'refs/tags/{tag}', root=root) != 0:
        return None
    return sorted(git('diff', '--name-only', f'refs/tags/{tag}', root=root).splitlines())


def labels_sha1(labels_root, classes):
    return {c: file_sha1(Path(labels_root) / c / 'labels.csv') for c in classes
            if (Path(labels_root) / c / 'labels.csv').is_file()}


def ref_run_info(ref_root, labels_root=None, classes=()):
    """run_info.json of the embedder A run (--ref_root): must exist; its label hashes must equal the ones of
    this run. Returns it."""
    p = Path(ref_root) / 'run_info.json'
    if not p.is_file():
        raise SystemExit(f'{p} not found: --ref_root must be a finished embedder A run (run_info.json)')
    info = json.loads(p.read_text())
    mine = labels_sha1(labels_root, classes) if labels_root else {}
    theirs = info.get('labels_sha1') or {}
    if any(theirs.get(c) != h for c, h in mine.items()):
        raise SystemExit(f'the labels of this run differ from the labels of the reference run {ref_root} '
                         '(labels_sha1 in its run_info.json)')
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--classes', nargs='+', default=list(CLASSES))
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
    ap.add_argument('--pose_gate', action='store_true',
                    help='gallery WITH the pose gate (sensitivity run, needs its own --out_root and the source '
                    'videos; default: no gate, no video is read). Baselines take the gate setting of --ref_root')
    ap.add_argument('--ref_root', '--landmarks_root', dest='landmarks_root',
                    help='output root of an embedder A run. With --emb_root (required): its '
                    '<class>/gallery_*/manifest_v1.csv define the baseline galleries (same faces and gate, other '
                    'embeddings). Without: reuse its landmark tables (gallery_full_src/landmarks.csv)')
    ap.add_argument('--camera_overrides', help='camera serials of clips that index.csv lacks '
                    '(default docs/camera_overrides.csv)')
    ap.add_argument('--skip_lco', action='store_true', help='no leave-camera-out galleries and replays')
    ap.add_argument('--write_locks', metavar='FILE', help='write the lock file (sha1 of every input of this '
                    'run: docs/confirmatory_locks.sha1, or with --emb_root docs/confirmatory_locks_baselines.sha1) '
                    'and exit; never overwrites')
    ap.add_argument('--dev_session_clusters', action='store_true', help='dry runs only, see the docstring')
    a = ap.parse_args(argv)
    a.out_root_given = a.out_root is not None
    a.out_root = a.out_root or DEFAULT_OUT
    a.thr = None if a.write_locks else baseline_thresholds(a)
    if a.emb_root and not a.landmarks_root and not a.write_locks:
        raise SystemExit('--emb_root needs --ref_root (the output root of the embedder A run): its kept-face '
                         'manifests define the baseline galleries')
    default_out = (ROOT / DEFAULT_OUT).resolve()
    if a.pose_gate and Path(a.out_root).resolve() == default_out:
        raise SystemExit('--pose_gate needs its own --out_root (not the default): the primary results of '
                         'the protocol (no gate) must not be overwritten or mixed')
    if Path(a.labels_root).resolve().name == ALT_LABELS and Path(a.out_root).resolve() == default_out:
        raise SystemExit('the alternative labels (labels_alt) need their own --out_root (not the default): the '
                         'primary results must not be overwritten or mixed')
    if a.pose_gate and a.emb_root:
        raise SystemExit('--pose_gate does not apply to a baseline embedder (--emb_root): its galleries are the '
                         'kept-face manifests of the --ref_root run and so have that run\'s gate setting')
    for k in ('labels_root', 'logs', 'index', 'emb_root', 'out_root', 'classes_json', 'landmarks_root',
              'camera_overrides'):
        if getattr(a, k):
            setattr(a, k, str(Path(getattr(a, k)).resolve()))
    classes = json.loads(Path(a.classes_json).read_text()) if a.classes_json else CLASSES
    if a.emb_root and Path(a.emb_root).resolve() == Path(a.logs).resolve():
        raise SystemExit('--emb_root is the same folder as --logs: a baseline needs its own embedder files')
    guarded = protected_classes(a.classes, classes, a.logs, a.emb_root)
    overrides = a.camera_overrides or str(CAMERA_OVERRIDES)
    if a.write_locks:
        files = lock_inputs(classes, a.classes, a.logs, a.index, a.labels_root, overrides, a.emb_root)
        if not a.emb_root:
            files = sorted({*files, *alt_label_files(a.labels_root, a.classes)})
        print(f'{write_locks(a.write_locks, files)} lines -> {a.write_locks}')
        return
    lock_sha1 = None
    if guarded:
        if not a.camera_overrides:
            a.camera_overrides = overrides  # a guarded run always reads (and locks) the override file
        lock_sha1 = check_locks(
            guarded, a.labels_root, cfg=classes,
            needed=lock_inputs(classes, a.classes, a.logs, a.index, a.labels_root, overrides),
            baseline_needed=lock_inputs(classes, a.classes, a.logs, a.index, a.labels_root, overrides, a.emb_root)
            if a.emb_root else None)
    ref_info = ref_run_info(a.landmarks_root, a.labels_root, a.classes) if a.emb_root else None
    r, out = Runner(a), Path(a.out_root)
    r.ref_info = ref_info
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'--out_root {out} is not empty: results are never overwritten or mixed '
                         '(use a new folder)')
    out.mkdir(parents=True, exist_ok=True)
    # the replay calls of one gallery share one search per log (analysis.replay.cached_face_stats)
    os.environ['REPLAY_STATS_CACHE'] = str(out / 'stats_cache')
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
    pd.DataFrame(r.floor, columns=['class', 'gallery', 'identity', 'vectors', 'floor', 'rho', 'top_k']) \
        .to_csv(out / 'floor_table.csv', index=False)  # enrolled students with < rho * K vectors, per gallery
    pd.concat(summ, ignore_index=True).to_csv(out / 'summary_all.csv', index=False)
    vec = pd.concat([pd.read_csv(out / c / 'gallery_full' / 'gallery_vectors.csv').assign(**{'class': c})
                     for c in a.classes], ignore_index=True)
    lco = ()
    if lco_r:
        lco = (pd.concat(lco_r, ignore_index=True), pd.concat(lco_t, ignore_index=True))
        lco[0].to_csv(out / 'replay_lco.csv', index=False)
        lco[1].to_csv(out / 'truth_lco.csv', index=False)
    audit = None
    if (ROOT / 'analysis' / 'audit_confirmations.py').exists():
        labels = [Path(a.labels_root) / c / 'labels.csv' for c in a.classes]
        run([PY, '-m', 'analysis.audit_confirmations', '--accepted', out / 'accepted_all.csv', '--replay',
             out / 'replay_all.csv', '--labels', *labels, '--truth', out / 'truth_all.csv', '--out', out / 'audit'])
        audit = pd.read_csv(out / 'audit' / 'audit.csv')
        audit.to_csv(out / 'audit_all.csv', index=False)
        if lco_a:  # lco galleries (B2 only: no replay needed) and the full-gallery rows of the same sessions
            pd.concat(lco_a, ignore_index=True).to_csv(out / 'accepted_lco.csv', index=False)
            run([PY, '-m', 'analysis.audit_confirmations', '--accepted', out / 'accepted_lco.csv',
                 '--replay', out / 'replay_lco.csv', '--labels', *labels, '--truth', out / 'truth_lco.csv',
                 '--out', out / 'audit_lco'])
            lco_audit = pd.concat([audit[audit.session.isin(set(lco[0].session))],
                                   pd.read_csv(out / 'audit_lco' / 'audit.csv')], ignore_index=True)
            lco = (*lco, lco_audit)
            lco[2].to_csv(out / 'audit_lco_all.csv', index=False)
    if (ROOT / 'analysis' / 'probes.py').exists():  # section 12.2: non-enrolled probes, per-face rates
        run([PY, '-m', 'analysis.probes', '--accepted', out / 'accepted_all.csv', '--replay', out / 'replay_all.csv',
             '--labels', *[Path(a.labels_root) / c / 'labels.csv' for c in a.classes], '--truth', out / 'truth_all.csv',
             '--mapping', *[out / c / 'mapping.csv' for c in a.classes], '--n_boot', a.n_boot, '--out', out / 'probes'])
    low_vector_table(replay, truth, audit, vec, a.classes).to_csv(out / 'low_vector_table.csv', index=False)
    done = r.all_stats(replay, truth, audit, lco, cams)
    paired = r.compare_embedders(replay, truth, audit) if done and a.emb_root else False
    guard_tags, anc_tags = tag_ancestry()
    pose = (ref_info or {}).get('pose_gate') if a.emb_root else (GATE_MAIN if a.pose_gate else None)  # the gate used
    (out / 'run_info.json').write_text(json.dumps(dict(
        commit=git('rev-parse', 'HEAD'), tags_ancestors_of_head=anc_tags, guard_tags_are_ancestors=guard_tags,
        guarded_classes=guarded, lock_file_sha1=lock_sha1, emb_root=a.emb_root, ref_root=a.landmarks_root,
        dirty=bool(git('status', '--porcelain', '--untracked-files=no')), time=time.strftime('%Y-%m-%d %H:%M:%S'),
        argv=sys.argv, python=PY, presets={k: PRESETS[k] for k in PRESETS}, statistics_run=done, paired_embedder_comparison=paired, pose_gate=pose, pose_gate_on=bool(pose), rule_set=a.which,
        labels_sha1=labels_sha1(a.labels_root, a.classes), thresholds=a.thr,
        thresholds_source=getattr(a, 'thr_source', None), ref_commit=(ref_info or {}).get('commit'),
        files_changed_since_protocol_tag=changed_since(GUARD_TAGS[0]),
        stats_cluster_by_identity=stats_has_cluster_by(), audit_used=audit is not None), indent=1))
    print(f'done -> {out}')


if __name__ == '__main__':
    main()
