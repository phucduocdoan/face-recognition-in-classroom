"""Gallery from labelled tracks, replay inputs and the end-to-end run on synthetic logs and labels."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import stats as ST  # noqa: E402
from analysis.logio import random_identities, write_fake_log  # noqa: E402
from scripts import build_track_gallery as BTG  # noqa: E402
from scripts import face_pose as FP  # noqa: E402
from scripts import make_confirmatory_inputs as MCI  # noqa: E402
from scripts import run_confirmatory as RC  # noqa: E402

IDS = random_identities(6, seed=11)  # 0..3 enrolled (X01..X04), 4 and 5 not enrolled (X90, X91)
NAME = {0: 'X01', 1: 'X02', 2: 'X03', 3: 'X04', 4: 'X90', 5: 'X91'}
# session -> [(clip, serial, start time, identity indices; track t shows who[t % len(who)])]
TR = 12  # tracks per identity and clip: B2 (K 200, rho 0.8) needs >= 160 same-identity neighbours
CLIPS = {
    'e1': [('CAM_01__a', 'SER1', '08:00:00.000', [0, 1, 2]), ('CAM_02__b', 'SER2', '08:10:00.000', [2, 3]),
           ('UNIDENTIFIED__c', 'UNIDENTIFIED', '08:20:00.000', [0, 1])],
    't1': [('CAM_01__d', 'SER1', '09:00:00.000', [0, 4]), ('CAM_03__e', 'SER3', '09:05:00.000', [1, 4]),
           ('CAM_04__f', 'UNIDENTIFIED', '09:10:00.000', [2, 5]), ('CAM_01__g', 'SER1', '09:15:00.000', [0])],
    't2': [('CAM_02__h', 'SER2', '10:00:00.000', [3, 1])],
}


def make_world(root):
    logs = root / 'logs'
    idx, labels = [], []
    for ses, clips in CLIPS.items():
        for n, (clip, serial, tod, who) in enumerate(clips):
            write_fake_log(logs / ses, clip, IDS[who], n_tracks=TR * len(who), faces_per_track=40,
                           noise=0.9, seed=n)
            for t in range(TR * len(who)):
                labels.append(dict(log_dir=ses, camera=clip, track_id=t + 1, cluster='c000',
                                   identity=NAME[who[t % len(who)]], status='empty'))
            idx.append(dict(log_dir=f'downloads/logs/{ses}', camera=clip, session=ses, date='2025-07-10',
                            time_of_day=tod, camera_serial=serial, camera_name='C', class_label='X',
                            roll_call=False, width=2560, height=1440, fps=25, duration_s=300.0, video_path=''))
    idx.append(dict(idx[-1], camera='ROLL', roll_call=True, log_dir='downloads/logs/t2'))
    idx.append(dict(idx[0], camera='GONE', log_dir='downloads/logs/t1', time_of_day='09:20:00.000'))
    labels[3]['status'] = 'not_student'  # e1, CAM_01__a, track 4
    labels[5]['status'] = 'unsure'
    pd.DataFrame(idx).to_csv(root / 'index.csv', index=False)
    (root / 'labels' / 'X').mkdir(parents=True)
    pd.DataFrame(labels).to_csv(root / 'labels' / 'X' / 'labels.csv', index=False)
    return logs


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp('world')
    make_world(root)
    return root


def source(world, out, *extra):
    BTG.main(['--class', 'X', '--labels', str(world / 'labels/X/labels.csv'), '--logs', str(world / 'logs'),
              '--enroll_session', 'e1', '--index', str(world / 'index.csv'), '--out_dir', str(out), *extra])
    return pd.read_csv(out / 'faces.csv')


def test_source_faces_follow_the_filter_and_exclusion(world, tmp_path):
    f = source(world, tmp_path / 'src')
    assert list(f.path) == sorted(f.path) and f.path.is_unique
    assert set(f.identity) == {'X01', 'X02', 'X03', 'X04'} and set(f.serial) == {'SER1', 'SER2', 'UNIDENTIFIED'}
    faces = pd.read_csv(world / 'logs/e1/CAM_01__a.csv')
    sel = f[f.camera == 'CAM_01__a']
    assert (faces.aligned[sel.row] == 1).all() and ((faces.x2 - faces.x1)[sel.row] >= 40).all()
    assert (faces.norm[sel.row] > 20).all()
    assert len(np.load(tmp_path / 'src/embeddings.npy')) == len(f)
    assert 4 not in set(sel.track_id) and 6 not in set(sel.track_id)  # not_student, unsure: no identity
    g = source(world, tmp_path / 'lco', '--exclude_serial', 'SER2')
    assert 'SER2' not in set(g.serial) and set(g.identity) == {'X01', 'X02', 'X03'}
    assert (tmp_path / 'lco/removed_identities.txt').read_text().split() == ['X04']


def test_manifest_to_index_roundtrip(world, tmp_path):
    from analysis.replay import Gallery
    from scripts.clean_gallery import main as clean
    src, full = tmp_path / 'src', tmp_path / 'full'
    f = source(world, src)
    clean(['--gallery_dir', str(src), '--embeddings', str(src / 'embeddings.npy'), '--list', str(src / 'list.txt'),
           '--out_dir', str(full), '--dup_thr', '0.6'])  # drops some rows
    BTG.main(['--class', 'X', '--from_manifest', str(full / 'manifest_v1.csv'), '--out_dir', str(full)])
    man = pd.read_csv(full / 'manifest_v1.csv')
    gal = Gallery.from_files(full / 'index.faiss', full / 'labels.pkl')
    assert gal.index.ntotal == int(man.kept.sum()) and 0 < gal.index.ntotal < len(f)
    kept = man[man.kept]
    emb = np.load(src / 'embeddings.npy')
    row = {p: i for i, p in enumerate(f.path)}[kept.path.iloc[7]]
    assert np.allclose(gal.index.reconstruct(7), emb[row] / np.linalg.norm(emb[row]), atol=1e-5)
    assert gal.labels[7] == kept.label.iloc[7]
    np.save(src / 'embeddings.npy', emb[::-1].copy())  # not the file that was cleaned: refused
    with pytest.raises(SystemExit):
        BTG.main(['--class', 'X', '--from_manifest', str(full / 'manifest_v1.csv'), '--out_dir', str(tmp_path / 'o')])


def test_inputs_present_absent_and_cameras(world):
    labels, clips = BTG.read_labels(world / 'labels/X/labels.csv'), BTG.clip_table(world / 'index.csv')
    res = MCI.build_inputs('X', labels, clips, world / 'logs', 'e1', ['t1', 't2'], ['X01', 'X02', 'X03', 'X04'])
    m, t = res['mapping'], res['truth']
    assert set(m.session) == {'X|t1', 'X|t1|SER1', 'X|t1|SER3', 'X|t2', 'X|t2|SER2'}  # none for UNIDENTIFIED
    s1 = m[m.session == 'X|t1']
    assert set(s1.camera) == {'CAM_01__d', 'CAM_03__e', 'CAM_04__f', 'CAM_01__g'}  # GONE skipped, roll call unused
    assert dict(zip(s1.camera, s1.offset_sec))['CAM_01__g'] == 15 * 60 and s1.offset_sec.min() == 0
    assert list(res['skipped'].camera) == ['GONE'] and res['skipped'].missing.iloc[0] == 'csv,npy,json'
    pres = lambda s: set(t[(t.session == s) & (t.present == 1)].identity)
    assert pres('X|t1') == {'X01', 'X02', 'X03'} and pres('X|t1|SER1') == {'X01'}  # X90, X91: not in the roster
    assert pres('X|t1|SER3') == {'X02'} and pres('X|t2') == {'X02', 'X04'}
    assert (t.groupby('session').identity.nunique() == 4).all()
    cams = res['cameras'].set_index(['session', 'serial']).seen
    assert cams['t1', 'SER1'] == 1 and cams['t1', 'SER3'] == 0 and cams['t2', 'SER2'] == 1
    s = res['summary'].set_index('session')
    assert s.loc['t1', 'students_present'] == 3 and s.loc['t1', 'students_non_enrolled'] == 2
    assert s.loc['t1', 'clips'] == 4 and s.loc['e1', 'role'] == 'enroll' and s.loc['t1', 'minutes'] == 20.0
    one = MCI.build_inputs('X', labels, clips, world / 'logs', 'e1', ['t1'], ['X01'], only_serial='SER1')
    assert set(one['mapping'].session) == {'X|t1|SER1'} and set(one['truth'].identity) == {'X01'}


def test_restrict_replay():
    df = pd.DataFrame(dict(confirmed_ids=['A;B', ''], ttc_by_id=['A@3.00;B@1.00', ''], confirmed=[2, 0],
                           ttc_median=[2.0, np.nan]))
    r = RC.restrict_replay(df, {'B'})
    assert list(r.confirmed_ids) == ['B', ''] and list(r.confirmed) == [1, 0] and r.ttc_median[0] == 1.0


def test_rule_specs_first_is_the_primary_rule():
    s = RC.rule_specs()
    assert s[0].startswith('B4n3vn:rule=B4,n_min=3,vote_norm=candidate') and len(s) == 6 + 8 + 2  # + secondary B4n3, B2vn
    assert len({x.split(':')[0] for x in s}) == len(s)
    assert [x.split(':')[0] for x in s[-2:]] == ['B4n3', 'B2vn'] and RC.PRIMARY == 'conf_b4_n3_vn'
    assert [x.split(':')[0] for x in RC.rule_specs(baseline=True)[:3]] == ['B4n3vn', 'B2', 'B0']
    assert 'vote_norm=candidate' in RC.rule_specs(baseline=True)[0]  # baselines run the same primary rule
    assert len(RC.rule_specs(baseline=True)) == 3 + 8
    p = RC.rule_specs(which='primary')
    assert p[:2] == ['B4n3vn:rule=B4,n_min=3,vote_norm=candidate,gallery=full', 'B2:rule=B2,gallery=full']
    assert len(p) == 3 + 2
    assert p[2].startswith('FAD_h3_s5:rule=FAD,hits=3,sample_interval=5')
    assert [x.split(':')[0] for x in p[3:]] == ['B4n3', 'B2vn']


def test_stats_refused_without_cluster_by(monkeypatch, tmp_path):
    monkeypatch.setattr(RC, 'stats_has_cluster_by', lambda: False)
    assert RC.Runner(RC.argparse.Namespace(out_root=str(tmp_path), logs='l', emb_root=None,
                                           dev_session_clusters=False)).all_stats(None, None, None, (), None) is False


def test_end_to_end(world, tmp_path):
    cfg = tmp_path / 'classes.json'
    cfg.write_text(json.dumps({'X': ['e1', 't1', 't2']}))
    out = tmp_path / 'out'
    RC.main(['--classes', 'X', '--classes_json', str(cfg), '--labels_root', str(world / 'labels'),
             '--logs', str(world / 'logs'), '--index', str(world / 'index.csv'), '--out_root', str(out),
             '--n_boot', '40', '--dev_session_clusters'])  # no gate flag: the gate is off by default
    rep = pd.read_csv(out / 'replay_all.csv')
    assert set(rep.preset) == {f'paper_b{i}' for i in range(5)} | {'fad', 'conf_b4_n3', 'conf_b4_n3_vn', 'conf_b2_vn'}
    vn = rep[rep.preset.isin(['conf_b4_n3_vn', 'conf_b2_vn'])]  # secondary rows, own variant column
    assert set(vn.vote_norm) == {'candidate'} and set(rep[~rep.index.isin(vn.index)].vote_norm) == {'k'}
    b4 = rep[(rep.camera == 'ALL') & (rep.rule == 'B4')]
    assert set(b4[b4.preset == 'conf_b4_n3'].n_min) == {3.0} and set(b4[b4.preset == 'paper_b4'].n_min) == {1.0}
    assert set(rep.gallery) == {'full'} and set(rep['class']) == {'X'}
    allrows = rep[rep.camera == 'ALL']
    assert set(allrows.session[allrows.level == 'session']) == {'X|t1', 'X|t2'}
    assert {'X|t1|SER1', 'X|t1|SER3', 'X|t2|SER2'} <= set(allrows.session[allrows.level == 'camera'])
    fad = allrows[allrows.rule == 'FAD']
    assert set(zip(fad.hits, fad.sample_interval, fad.fad_prototypes)) == {(float(h), float(s), p) for h, s, p in RC.FAD_GRID}
    ids = set(allrows[(allrows.rule == 'B2') & (allrows.session == 'X|t1')].confirmed_ids.iloc[0].split(';'))
    assert ids
    assert {'X01', 'X02', 'X03'} <= ids and not ids & {'X90', 'X91'}  # present students found, strangers not
    lco = pd.read_csv(out / 'replay_lco.csv')  # SER1 and SER2 are seen cameras, SER3 is not
    assert set(lco.gallery) == {'full', 'lco'} and set(lco.lco_serial) == {'SER1', 'SER2'}
    assert set(lco.preset) == {'conf_b4_n3_vn', 'paper_b2'}  # the primary rule and the paper rule
    assert (out / 'X/gallery_lco_SER2/index.faiss').exists()
    t = pd.read_csv(out / 'truth_lco.csv')
    assert 'X04' not in set(t[t.session.str.endswith('|SER2')].identity)  # X04 was only on SER2
    assert 'X04' in set(t[t.session.str.endswith('|SER1')].identity)
    for d in ('stats_pooled', 'stats_lco', 'stats_camera/seen', 'stats_camera/unseen'):
        assert any((out / d).glob('*.csv')), d
    for f in ('audit_lco_all.csv', 'accepted_lco.csv', 'audit/audit.csv'):
        assert (out / f).exists(), f
    la = pd.read_csv(out / 'audit_lco_all.csv')
    assert set(la.session) <= set(lco.session) and {'full', 'lco'} >= set(la.gallery)
    assert (out / 'stats_sessions/X_t1').exists() and (out / 'summary_all.csv').exists()
    info = json.loads((out / 'run_info.json').read_text())
    assert info['commit'] and info['statistics_run'] is True and info['pose_gate'] is None
    assert info['pose_gate_on'] is False and not (out / 'X/gallery_full_src/landmarks.csv').exists()  # no gate, no video
    params = json.loads((out / 'X/gallery_full/params_v1.json').read_text())
    assert 'pose_min_score' not in params or params['pose_min_score'] is None
    assert (out / 'low_vector_table.csv').exists()
    lv = pd.read_csv(out / 'low_vector_table.csv')
    assert set(lv['class']) == {'X', 'ALL'} and set(lv.rule) == {'B4n3vn', 'B2'} and len(lv) == 4
    for spec in RC.rule_specs():  # every rule picks exactly one row per session: no vote_norm k/candidate mixing
        sel = ST.select_rows(rep[rep.level == 'session'], ST.parse_spec(spec)[1])
        assert set(sel.vote_norm) == {'candidate' if 'vote_norm=candidate' in spec else 'k'}
    assert (out / 'probes/face_rates.csv').exists() and (out / 'probes/nonenrolled_probes.csv').exists()
    assert (out / 'stats_pooled/metrics.csv').exists()
    assert {'B4n3', 'B2vn', 'B4n3vn'} <= set(pd.read_csv(out / 'stats_pooled/metrics.csv').rule)
    d = pd.read_csv(out / 'stats_pooled/diffs.csv')
    assert set(d.reference) == {'B4n3vn'}  # the primary rule is the reference of the paired differences
    for f in ('accepted_all.csv', 'audit_all.csv'):  # accepted / audit rows carry the variant
        t = pd.read_csv(out / f)
        assert 'vote_norm' in t.columns or f == 'audit_all.csv'
    assert set(pd.read_csv(out / 'accepted_all.csv').vote_norm) == {'k', 'candidate'}
    assert set(pd.read_csv(out / 'probes/face_rates.csv').vote_norm) == {'k', 'candidate'}


def test_end_to_end_with_pose_gate(world, tmp_path):
    """Gate on: landmark tables of an earlier run (--landmarks_root) feed clean_gallery --pose_csv."""
    root0 = tmp_path / 'earlier'
    src = source(world, root0 / 'X/gallery_full_src')
    frontal = [38.3, 51.7, 73.5, 51.4, 56.0, 71.7, 41.5, 92.4, 70.7, 92.2]
    det = (src.row % 4 != 0) | (src.identity != 'X01')  # a quarter of X01's faces have no landmarks
    tab = pd.DataFrame([dict(path=p, detected=int(d), score=0.9 if d else np.nan,
                             **{c: (v if d else np.nan) for c, v in zip(FP.KPS_COLS, frontal)})
                        for p, d in zip(src.path, det)], columns=FP.TABLE_COLS)
    tab.to_csv(root0 / 'X/gallery_full_src/landmarks.csv', index=False)
    cfg = tmp_path / 'classes.json'
    cfg.write_text(json.dumps({'X': ['e1', 't1', 't2']}))
    out = tmp_path / 'out'
    RC.main(['--classes', 'X', '--classes_json', str(cfg), '--labels_root', str(world / 'labels'),
             '--logs', str(world / 'logs'), '--index', str(world / 'index.csv'), '--out_root', str(out),
             '--landmarks_root', str(root0), '--set', 'primary', '--n_boot', '40', '--dev_session_clusters',
             '--pose_gate'])
    counts = pd.read_csv(out / 'X/gallery_full/step_counts_v1.csv')
    assert counts.set_index('step').dropped['pose'] > 0  # the gate removed the faces without landmarks
    params = json.loads((out / 'X/gallery_full/params_v1.json').read_text())
    assert params['pose_min_score'] == 0.3 and params['pose_max_yaw'] == 1.0 and params['pose_max_height'] == 2.5
    assert (out / 'X/gallery_lco_SER2/params_v1.json').exists()  # leave-camera-out galleries are gated too
    rep = pd.read_csv(out / 'replay_all.csv')
    assert set(rep.preset) == {'conf_b4_n3', 'paper_b2', 'fad', 'conf_b4_n3_vn', 'conf_b2_vn'}
    fad = rep[(rep.camera == 'ALL') & (rep.rule == 'FAD')]
    assert set(zip(fad.hits, fad.sample_interval)) == {(3.0, 5.0)}
    info = json.loads((out / 'run_info.json').read_text())
    assert info['pose_gate']['max_yaw'] == 1.0 and info['pose_gate_on'] is True
    with pytest.raises(SystemExit, match='own --out_root'):  # a sensitivity run may not overwrite the default
        RC.main(['--pose_gate'])


def _args(**kw):
    base = dict(emb_root='/x/E', out_root='/tmp/x_baseline', out_root_given=True, tau=None, delta=None,
                rho=None, top_k=None, tau_b0=None, thresholds_file=None)
    return RC.argparse.Namespace(**{**base, **kw})


def test_emb_root_needs_explicit_thresholds_and_own_out_root(tmp_path):
    assert RC.baseline_thresholds(_args(emb_root=None)) is None
    with pytest.raises(SystemExit, match='explicit thresholds'):
        RC.baseline_thresholds(_args(thresholds_file=str(tmp_path / 'none.md')))
    with pytest.raises(SystemExit, match='together'):
        RC.baseline_thresholds(_args(tau=0.3, delta=0.05, rho=0.6))  # tau_b0 missing
    with pytest.raises(SystemExit, match='own --out_root'):
        RC.baseline_thresholds(_args(tau=0.3, delta=0.05, rho=0.6, tau_b0=0.5, out_root_given=False))
    with pytest.raises(SystemExit, match='own --out_root'):
        RC.baseline_thresholds(_args(tau=0.3, delta=0.05, rho=0.6, tau_b0=0.5, out_root=str(RC.ROOT / RC.DEFAULT_OUT)))
    assert RC.baseline_thresholds(_args(tau=0.3, delta=0.05, rho=0.6, tau_b0=0.5)) == dict(
        tau=0.3, delta=0.05, rho=0.6, tau_b0=0.5, top_k=200.0)
    f = tmp_path / 'thr.md'
    f.write_text('# Q\nembedder: E\n- tau: 0.31\n- delta = 0.04\nrho: 0.5\ntau_b0: 0.45\n')
    assert RC.baseline_thresholds(_args(thresholds_file=str(f)))['delta'] == 0.04
    assert RC.baseline_thresholds(_args(thresholds_file=str(f)))['tau_b0'] == 0.45
    f.write_text('embedder: e\ntau: 0.31\n')
    with pytest.raises(SystemExit, match='no value'):
        RC.baseline_thresholds(_args(thresholds_file=str(f)))
    f.write_text('embedder: e\ntau: 0.31\ndelta: 0.04\nrho: 0.5\n')  # B0 tau missing
    with pytest.raises(SystemExit, match='tau_b0'):
        RC.baseline_thresholds(_args(thresholds_file=str(f)))
    # the CLI refuses before anything runs
    with pytest.raises(SystemExit):
        RC.main(['--emb_root', str(tmp_path), '--out_root', str(tmp_path / 'o')])


def test_lco_stats_get_the_audit(monkeypatch, tmp_path):
    monkeypatch.setattr(RC, 'stats_has_cluster_by', lambda: True)
    calls = {}
    r = RC.Runner(RC.argparse.Namespace(out_root=str(tmp_path), logs='l', emb_root=None, dev_session_clusters=False))
    monkeypatch.setattr(r, 'stats', lambda name, rp, tr, au, rules, out: calls.setdefault(name, au))
    df = pd.DataFrame(dict(session=['X|t|S1'], **{'class': 'X'}, level='camera'))
    aud = pd.DataFrame(dict(session=['X|t|S1'], identity=['X01'], rule='B2', gallery='lco'))
    cams = pd.DataFrame(dict(session=['t'], serial=['S1'], seen=[1], **{'class': 'X'}))
    r.all_stats(df, df, None, (df, df, aud), cams)
    assert calls['lco'] is aud


def test_baseline_b0_and_b2_get_different_taus():
    thr = dict(tau=0.80, delta=0.38, rho=0.6, tau_b0=0.90, top_k=200.0)
    r = RC.Runner(RC.argparse.Namespace(out_root='/tmp/x', logs='l', emb_root='/e', thr=thr))
    val = lambda args, k: args[args.index(k) + 1]
    assert val(r.override, '--tau') == '0.8' and val(r.override_b0, '--tau') == '0.9'
    assert '--tau_b0' not in r.override and '--delta' not in r.override_b0 and '--rho' not in r.override_b0
    assert val(r.override, '--delta') == '0.38'


def test_thresholds_file_must_name_its_embedder(tmp_path):
    f = tmp_path / 'thr.md'
    f.write_text('tau: 0.31\ndelta: 0.04\nrho: 0.5\ntau_b0: 0.45\n')
    with pytest.raises(SystemExit, match='embedder'):  # no embedder line
        RC.baseline_thresholds(_args(thresholds_file=str(f)))
    f.write_text('embedder: QCFace_ir100\ntau: 0.31\ndelta: 0.04\nrho: 0.5\ntau_b0: 0.45\n')
    with pytest.raises(SystemExit, match='QCFace_ir100'):  # the file is for another model than --emb_root
        RC.baseline_thresholds(_args(thresholds_file=str(f), emb_root='/x/E_adaface_ir101'))
    assert RC.baseline_thresholds(_args(thresholds_file=str(f), emb_root='/x/QCFace_ir100'))['tau'] == 0.31


def test_threshold_options_need_emb_root():
    for kw in (dict(tau=0.5), dict(delta=0.1), dict(rho=0.5), dict(tau_b0=0.5), dict(top_k=100.0),
               dict(thresholds_file='t.md')):
        with pytest.raises(SystemExit, match='only apply to a baseline'):
            RC.baseline_thresholds(_args(emb_root=None, **kw))


def test_out_root_rules(tmp_path):
    full = RC.ROOT / RC.DEFAULT_OUT
    with pytest.raises(SystemExit, match='own --out_root'):  # explicit, but the default folder
        RC.main(['--pose_gate', '--out_root', str(full)])
    with pytest.raises(SystemExit, match='own --out_root'):  # a different spelling of the same folder
        RC.main(['--pose_gate', '--out_root', str(full / '..' / RC.DEFAULT_OUT.split('/')[-1])])
    (tmp_path / 'o').mkdir()
    (tmp_path / 'o' / 'old.csv').write_text('x')
    cfg = tmp_path / 'c.json'
    cfg.write_text(json.dumps({'X': ['e1', 't1']}))
    with pytest.raises(SystemExit, match='not empty'):
        RC.main(['--classes', 'X', '--classes_json', str(cfg), '--out_root', str(tmp_path / 'o')])
    assert [p.name for p in (tmp_path / 'o').iterdir()] == ['old.csv']


def _repo(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'docs').mkdir(parents=True)
    (repo / 'downloads/labels/X').mkdir(parents=True)

    def g(*a):
        return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=repo, check=True,
                              capture_output=True, text=True).stdout
    g('init', '-q')
    (repo / 'README').write_text('a')
    g('add', 'README')
    g('commit', '-qm', 'one')
    return repo, g


def _lock(repo, g, text='x\n'):
    import hashlib
    lab = repo / 'downloads/labels/X/labels.csv'
    lab.write_text(text)
    (repo / 'docs/confirmatory_locks.sha1').write_text(
        f"{hashlib.sha1(lab.read_bytes()).hexdigest()}  downloads/labels/X/labels.csv\n")
    g('add', 'docs/confirmatory_locks.sha1')
    g('commit', '-qm', 'lock')


def test_lock_guard(tmp_path):
    repo, g = _repo(tmp_path)
    labels = repo / 'downloads/labels'
    with pytest.raises(SystemExit, match='tag confirmatory-protocol-v1 does not exist'):
        RC.check_locks(['X'], labels, root=repo)
    g('tag', 'confirmatory-protocol-v1')
    with pytest.raises(SystemExit, match='confirmatory-labels-locked does not exist'):
        RC.check_locks(['X'], labels, root=repo)
    g('tag', 'confirmatory-labels-locked')
    with pytest.raises(SystemExit, match='confirmatory_locks.sha1 does not exist'):
        RC.check_locks(['X'], labels, root=repo)
    _lock(repo, g)
    assert len(RC.check_locks(['X'], labels, root=repo)) == 40
    assert RC.tag_ancestry(root=repo)[0] == {t: True for t in RC.GUARD_TAGS}
    with pytest.raises(SystemExit, match='does not list the labels of class Y'):
        RC.check_locks(['X', 'Y'], labels, root=repo)
    (repo / 'downloads/labels/X/labels.csv').write_text('changed\n')  # a label edited after the lock
    with pytest.raises(SystemExit, match='differ from'):
        RC.check_locks(['X'], labels, root=repo)
    (repo / 'downloads/labels/X/labels.csv').write_text('x\n')
    RC.check_locks(['X'], labels, root=repo)
    (repo / 'README').write_text('dirty')  # tracked file modified
    with pytest.raises(SystemExit, match='uncommitted'):
        RC.check_locks(['X'], labels, root=repo)
    (repo / 'untracked').write_text('ok')  # untracked files do not count
    g('add', 'README')
    g('commit', '-qm', 'two')
    RC.check_locks(['X'], labels, root=repo)


def test_guard_tag_must_be_an_ancestor(tmp_path):
    repo, g = _repo(tmp_path)
    g('tag', 'confirmatory-protocol-v1')
    g('checkout', '-qb', 'side')
    (repo / 'side').write_text('s')
    g('add', 'side')
    g('commit', '-qm', 'side')
    g('tag', 'confirmatory-labels-locked')  # on a commit that HEAD does not contain
    g('checkout', '-q', '-')
    _lock(repo, g)
    with pytest.raises(SystemExit, match='confirmatory-labels-locked is not an ancestor'):
        RC.check_locks(['X'], repo / 'downloads/labels', root=repo)
    assert RC.tag_ancestry(root=repo)[0] == {'confirmatory-protocol-v1': True, 'confirmatory-labels-locked': False}


def test_real_xyz_sessions_are_guarded_but_test_worlds_are_not(monkeypatch, tmp_path):
    assert RC.protected_classes(['X', 'Y', 'Z', 'W'], RC.CLASSES) == ['X', 'Y', 'Z', 'W']
    assert RC.protected_classes(['X', 'class_1'], {'X': ['e1', 't1'], 'class_1': ['2025-07-15_evening']}) == []
    monkeypatch.setattr(RC, 'git_rc', lambda *a, **k: 1)  # whatever the repo state, the tags are not found
    with pytest.raises(SystemExit, match='REFUSED'):
        RC.main(['--classes', 'X', '--out_root', str(tmp_path / 'o')])
    assert not (tmp_path / 'o').exists()  # refused before anything is created


def test_camera_overrides_replace_the_index_serial(world, tmp_path):
    ov = tmp_path / 'ov.csv'
    ov.write_text('log_dir,camera,camera_serial,basis\ndownloads/logs/e1,UNIDENTIFIED__c,SER2,looked at frames\n')
    assert BTG.clip_table(world / 'index.csv', None)['e1', 'UNIDENTIFIED__c']['serial'] == 'UNIDENTIFIED'
    assert BTG.clip_table(world / 'index.csv', ov)['e1', 'UNIDENTIFIED__c']['serial'] == 'SER2'
    assert BTG.clip_table(world / 'index.csv', ov)['e1', 'CAM_01__a']['serial'] == 'SER1'  # others untouched
    assert (world / 'index.csv').read_text().count('UNIDENTIFIED') >= 1  # index.csv is not rewritten
    f = source(world, tmp_path / 'src', '--camera_overrides', str(ov))
    assert set(f.serial) == {'SER1', 'SER2'}  # the clip is now on SER2
    g = source(world, tmp_path / 'lco', '--camera_overrides', str(ov), '--exclude_serial', 'SER2')
    assert 'UNIDENTIFIED__c' not in set(g.camera) and set(g.serial) == {'SER1'}
    labels, clips = BTG.read_labels(world / 'labels/X/labels.csv'), BTG.clip_table(world / 'index.csv', ov)
    res = MCI.build_inputs('X', labels, clips, world / 'logs', 'e1', ['t1'], ['X01', 'X02'])
    assert res['cameras'].set_index('serial').seen['SER1'] == 1
    t1 = BTG.clip_table(world / 'index.csv', ov)
    assert BTG.read_overrides(None) == {} and BTG.read_overrides(tmp_path / 'none.csv') == {} and len(t1) == len(clips)


def test_shipped_overrides_cover_the_x_enroll_clips():
    ov = BTG.read_overrides()
    unid = {c for (s, c), r in BTG.clip_table(ROOT / 'downloads/logs/index.csv', None).items()
            if s == '2025-07-10_morning' and r['serial'] == 'UNIDENTIFIED'} if (ROOT / 'downloads/logs/index.csv').exists() else set(ov.__iter__().__next__()[1:])
    assert {c for (s, c) in ov if s == '2025-07-10_morning'} == (unid or {c for _, c in ov})
    assert len(ov) == 7 and set(ov.values()) == {'F90136076', 'FY3407255', 'FK4135332', 'F90136073', 'F90136126', 'F90136119'}


def _emb_root(logs, dst):
    """Copy of the logs with every embedding rotated: other vectors, same cosines."""
    shutil.copytree(logs, dst)
    q = None
    for p in sorted(dst.rglob('*.npy')):
        e = np.load(p)
        if q is None:
            q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(e.shape[1], e.shape[1])))
        np.save(p, (e @ q).astype(e.dtype))
    return dst


def test_missing_embedder_clip_stops_the_run(world, tmp_path):
    emb = _emb_root(world / 'logs', tmp_path / 'emb')
    labels, clips = BTG.read_labels(world / 'labels/X/labels.csv'), BTG.clip_table(world / 'index.csv')
    MCI.build_inputs('X', labels, clips, emb, 'e1', ['t1', 't2'], ['X01'], ref_logs=world / 'logs')  # complete
    (emb / 't1' / 'CAM_01__g.npy').unlink()
    # without ref_logs the clip is silently skipped (the old behaviour) ...
    assert 'CAM_01__g' not in set(MCI.build_inputs('X', labels, clips, emb, 'e1', ['t1'], ['X01'])['mapping'].camera)
    # ... with it the run stops
    with pytest.raises(SystemExit, match='CAM_01__g'):
        MCI.build_inputs('X', labels, clips, emb, 'e1', ['t1'], ['X01'], ref_logs=world / 'logs')
    (emb / 'e1' / 'CAM_02__b.json').unlink()  # also in the enroll session
    with pytest.raises(SystemExit, match='CAM_02__b'):
        MCI.build_inputs('X', labels, clips, emb, 'e1', ['t2'], ['X01'], ref_logs=world / 'logs')
    (emb / 'e1' / 'CAM_02__b.npy').unlink()
    with pytest.raises(SystemExit, match='re-embed'):  # a gallery source with a missing embedding file
        source(world, tmp_path / 'src', '--emb_root', str(emb))


def test_same_faces_manifest_reuse(world, tmp_path):
    from scripts.clean_gallery import main as clean
    emb = _emb_root(world / 'logs', tmp_path / 'emb')
    src, full = tmp_path / 'srcA', tmp_path / 'fullA'
    f = source(world, src)
    clean(['--gallery_dir', str(src), '--embeddings', str(src / 'embeddings.npy'), '--list', str(src / 'list.txt'),
           '--out_dir', str(full), '--dup_thr', '0.6'])
    srcB = tmp_path / 'srcB'
    fb = source(world, srcB, '--emb_root', str(emb))
    assert list(fb.path) == list(f.path)  # same faces, other embeddings
    outB = tmp_path / 'fullB'
    BTG.main(['--class', 'X', '--from_manifest', str(full / 'manifest_v1.csv'), '--src_dir', str(srcB),
              '--same_faces', '--out_dir', str(outB)])
    from analysis.replay import Gallery
    man = pd.read_csv(full / 'manifest_v1.csv')
    kept = man[man.kept]
    gal = Gallery.from_files(outB / 'index.faiss', outB / 'labels.pkl')
    row = {p: i for i, p in enumerate(fb.path)}[kept.path.iloc[5]]
    e = np.load(srcB / 'embeddings.npy')[row]
    assert gal.index.ntotal == len(kept) and np.allclose(gal.index.reconstruct(5), e / np.linalg.norm(e), atol=1e-5)
    assert not np.allclose(e, np.load(src / 'embeddings.npy')[row])  # really the other embedder's vector
    # without --same_faces the sha1 check refuses the other embedder's source; other faces are refused too
    with pytest.raises(SystemExit):
        BTG.main(['--class', 'X', '--from_manifest', str(full / 'manifest_v1.csv'), '--src_dir', str(srcB),
                  '--out_dir', str(tmp_path / 'o1')])
    (srcB / 'list.txt').write_text('\n'.join(list(fb.path[1:]) + ['X01/other__1__000001']) + '\n')
    with pytest.raises(SystemExit, match='same faces'):
        BTG.main(['--class', 'X', '--from_manifest', str(full / 'manifest_v1.csv'), '--src_dir', str(srcB),
                  '--same_faces', '--out_dir', str(tmp_path / 'o2')])


def test_floor_table_lists_students_below_rho_k(tmp_path):
    r = RC.Runner(RC.argparse.Namespace(out_root=str(tmp_path), logs='l', emb_root=None, pose_gate=False))
    d = tmp_path / 'g'
    d.mkdir()
    pd.DataFrame(dict(identity=['X01', 'X02', 'X03'], vectors=[500, 159, 160])).to_csv(d / 'gallery_vectors.csv', index=False)
    r.note_floor('X', 'gallery_full', d)
    assert [(x['identity'], x['vectors'], x['floor']) for x in r.floor] == [('X02', 159, 160.0)]
    r.thr = dict(tau=0.5, delta=0.1, rho=0.6, top_k=200.0, tau_b0=0.7)  # baseline point: rho 0.6
    r2 = RC.Runner(RC.argparse.Namespace(out_root=str(tmp_path), logs='l', emb_root='/e', thr=r.thr))
    r2.note_floor('X', 'gallery_lco_S', d)
    assert r2.floor == [] and r2.floor_rho == 0.6


def test_end_to_end_baseline_reuses_the_manifest(world, tmp_path):
    cfg = tmp_path / 'classes.json'
    cfg.write_text(json.dumps({'X': ['e1', 't1', 't2']}))
    outA, outB = tmp_path / 'A', tmp_path / 'B'
    emb = _emb_root(world / 'logs', tmp_path / 'emb')
    common = ['--classes', 'X', '--classes_json', str(cfg), '--labels_root', str(world / 'labels'),
              '--index', str(world / 'index.csv'), '--n_boot', '30', '--dev_session_clusters',
              '--set', 'primary']
    RC.main([*common, '--logs', str(world / 'logs'), '--out_root', str(outA)])
    ri = json.loads((outA / 'run_info.json').read_text())
    ri['pose_gate'] = {'max_yaw': 1.0, 'marker': 'from the reference run'}  # B must copy this, not its own flag
    (outA / 'run_info.json').write_text(json.dumps(ri))
    RC.main([*common, '--logs', str(world / 'logs'), '--out_root', str(outB), '--emb_root', str(emb),
             '--ref_root', str(outA), '--tau', '0.62', '--delta', '0.2', '--rho', '0.8', '--tau_b0', '0.74'])
    for name in ('gallery_full', 'gallery_lco_SER1'):
        assert not (outB / 'X' / name / 'step_counts_v1.csv').exists()  # not re-cleaned: A's manifest reused
        assert (pd.read_csv(outA / 'X' / name / 'gallery_vectors.csv')
                .equals(pd.read_csv(outB / 'X' / name / 'gallery_vectors.csv')))
    ra, rb = (pd.read_csv(o / 'replay_all.csv') for o in (outA, outB))
    pick = lambda d: d[(d.camera == 'ALL') & (d.preset == 'paper_b2')].sort_values('session').confirmed_ids.fillna('').tolist()
    assert pick(ra) == pick(rb) and any(pick(ra))  # rotated embeddings, same cosines: same B2 confirmations
    info = json.loads((outB / 'run_info.json').read_text())
    assert info['emb_root'] == str(emb) and info['ref_root'] == str(outA) and info['guarded_classes'] == []
    assert set(info['guard_tags_are_ancestors']) == set(RC.GUARD_TAGS)
    assert (outB / 'floor_table.csv').exists() and info['paired_embedder_comparison'] is True
    m = pd.read_csv(outB / 'stats_embedders/metrics.csv')  # A and the rotated embedder side by side
    assert {'B4n3vn_A', 'B2_A', 'B4n3vn_emb', 'B2_emb'} <= set(m.rule)  # the primary rule on both embedders
    assert set(rb[rb.camera == 'ALL'].preset) >= {'conf_b4_n3_vn', 'paper_b2'}  # baselines run primary rule and B2
    assert set(rb[rb.preset == 'conf_b4_n3_vn'].vote_norm) == {'candidate'}
    d = pd.read_csv(outB / 'stats_embedders/diffs.csv')
    assert len(d) and set(d.columns) >= {'metric'}
    runinfo = json.loads((outA / 'run_info.json').read_text())
    assert info['pose_gate'] == {'max_yaw': 1.0, 'marker': 'from the reference run'} and info['pose_gate_on'] is True
    with pytest.raises(SystemExit, match='does not apply to a baseline'):  # the gate setting is the reference run's
        RC.main([*common, '--logs', str(world / 'logs'), '--out_root', str(tmp_path / 'G'), '--emb_root', str(emb),
                 '--ref_root', str(outA), '--tau', '0.62', '--delta', '0.2', '--rho', '0.8', '--tau_b0', '0.74',
                 '--pose_gate'])
    assert 'files_changed_since_protocol_tag' in info
    assert info['thresholds_source'] == 'command line' and info['ref_commit'] == runinfo['commit']
    assert set(runinfo['labels_sha1']) == {'X'}
    with pytest.raises(SystemExit, match='ref_root'):  # a baseline needs embedder A's manifests
        RC.main([*common, '--logs', str(world / 'logs'), '--out_root', str(tmp_path / 'C'), '--emb_root', str(emb),
                 '--tau', '0.62', '--delta', '0.2', '--rho', '0.8', '--tau_b0', '0.74'])
    bad = dict(runinfo, labels_sha1={'X': '0' * 40})  # the reference run used other labels: stop at once
    (tmp_path / 'badref').mkdir()
    (tmp_path / 'badref' / 'run_info.json').write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match='labels of this run differ'):
        RC.main([*common, '--logs', str(world / 'logs'), '--out_root', str(tmp_path / 'E'), '--emb_root', str(emb),
                 '--ref_root', str(tmp_path / 'badref'), '--tau', '0.62', '--delta', '0.2', '--rho', '0.8',
                 '--tau_b0', '0.74'])
    assert not (tmp_path / 'E').exists()
    (emb / 't2' / 'CAM_02__h.npy').unlink()  # an embedder root with a missing clip: stop
    with pytest.raises(SystemExit, match='command failed'):  # make_confirmatory_inputs says which clip
        RC.main([*common, '--logs', str(world / 'logs'), '--out_root', str(tmp_path / 'D'), '--emb_root', str(emb),
                 '--ref_root', str(outA), '--tau', '0.62', '--delta', '0.2', '--rho', '0.8', '--tau_b0', '0.74'])


def test_renamed_sessions_are_still_guarded(tmp_path):
    real = tmp_path / 'real'
    ses = RC.CLASSES['X'][0]
    (real / ses).mkdir(parents=True)
    (real / ses / 'c.csv').write_text('a,b\n1,2\n')
    logs = tmp_path / 'logs'
    (logs / 'renamed').mkdir(parents=True)
    (logs / 'renamed' / 'cam.csv').write_text('a,b\n1,2\n')  # same content under another name
    (logs / 'other').mkdir()
    (logs / 'other' / 'cam.csv').write_text('a,b\n1,3\n')
    (logs / 'link').symlink_to(real / ses, target_is_directory=True)
    prot = lambda sessions, **kw: RC.protected_classes(['Q'], {'Q': sessions}, logs=logs, real_logs=real, **kw)  # noqa: E731
    assert prot(['renamed', 'x']) == ['Q']  # same csv sha1
    assert prot(['link']) == ['Q']  # same folder through a symlink
    assert prot([ses + '/']) == ['Q'] and prot(['logs/' + ses]) == ['Q']  # name, trailing slash or a path
    assert prot(['other']) == []  # a different log is not X/Y/Z
    emb = tmp_path / 'emb'
    (emb / 'renamed').mkdir(parents=True)
    (emb / 'renamed' / 'cam.csv').write_text('a,b\n1,2\n')
    assert RC.protected_classes(['Q'], {'Q': ['renamed']}, logs=tmp_path / 'nowhere', emb_root=emb, real_logs=real) == ['Q']


def _locked_repo(tmp_path, baselines=False):
    """A repo with logs for the sessions of class X, index.csv, camera overrides, labels and lock files."""
    repo, g = _repo(tmp_path)
    logs = repo / 'downloads/logs'
    for s in RC.CLASSES['X']:
        (logs / s).mkdir(parents=True)
        for ext in ('csv', 'npy', 'json'):
            (logs / s / f'c.{ext}').write_text(s + ext)
    (logs / 'index.csv').write_text('i\n')
    (repo / 'docs/camera_overrides.csv').write_text('log_dir,camera,camera_serial,basis\n')
    (repo / 'downloads/labels/X/labels.csv').write_text('l\n')
    cfg = {'X': list(RC.CLASSES['X'])}
    args = (cfg, ['X'], logs, logs / 'index.csv', repo / 'downloads/labels', repo / 'docs/camera_overrides.csv')
    files = RC.lock_inputs(*args)
    RC.write_locks(repo / RC.LOCK_FILE, files, root=repo)
    emb = repo / 'downloads/logs_emb/QCFace_ir100'
    for s in RC.CLASSES['X']:
        (emb / s).mkdir(parents=True)
        (emb / s / 'c.npy').write_text('emb' + s)
    bfiles = RC.lock_inputs(*args, emb_root=emb)
    if baselines:
        RC.write_locks(repo / RC.BASELINES_LOCK_FILE, bfiles, root=repo)
    g('add', 'docs')
    g('commit', '-qm', 'locks')
    g('tag', 'confirmatory-protocol-v1')
    g('tag', 'confirmatory-labels-locked')
    return repo, g, cfg, files, bfiles


def test_lock_writer_covers_every_input_and_guard_checks_them(tmp_path):
    repo, g, cfg, files, bfiles = _locked_repo(tmp_path)
    names = {p.name for p in files}
    assert {'index.csv', 'camera_overrides.csv', 'labels.csv', 'c.npy', 'c.csv', 'c.json'} <= names
    assert len(files) == 3 + 3 * 3 and len(bfiles) == 3  # inputs + 3 files per session; embedder files only
    lab = repo / 'downloads/labels'
    assert len(RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=files)) == 40
    with pytest.raises(SystemExit, match='exists: lock files are never overwritten'):
        RC.write_locks(repo / RC.LOCK_FILE, files, root=repo)
    # a file the run reads but the lock does not list
    extra = repo / 'downloads/logs' / RC.CLASSES['X'][0] / 'new.csv'
    extra.write_text('x')
    with pytest.raises(SystemExit, match='not in docs/confirmatory_locks.sha1'):
        RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=[*files, extra])
    # sessions or roles that differ from the protocol
    with pytest.raises(SystemExit, match='not the protocol sessions'):
        RC.check_locks(['X'], lab, root=repo, cfg={'X': cfg['X'][::-1]}, needed=files)
    with pytest.raises(SystemExit, match='not the protocol sessions'):
        RC.check_locks(['X'], lab, root=repo, cfg={'X': cfg['X'][:2]}, needed=files)
    # a locked log changed after the lock
    npy = repo / 'downloads/logs' / RC.CLASSES['X'][1] / 'c.npy'
    npy.write_text('changed')
    with pytest.raises(SystemExit, match='differ from'):
        RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=files)
    # a missing camera override file is refused
    with pytest.raises(SystemExit, match='do not exist'):
        RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=[repo / 'docs/nope.csv'])


def test_baseline_lock_is_a_second_file_and_may_come_later(tmp_path):
    repo, g, cfg, files, bfiles = _locked_repo(tmp_path)
    lab = repo / 'downloads/labels'
    with pytest.raises(SystemExit, match='confirmatory_locks_baselines.sha1 does not exist'):
        RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=files, baseline_needed=bfiles)
    RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=files)  # embedder A runs need only the first
    RC.write_locks(repo / RC.BASELINES_LOCK_FILE, bfiles, root=repo)  # written after the first run
    g('add', 'docs')
    g('commit', '-qm', 'baseline locks')
    RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=files, baseline_needed=bfiles)
    other = repo / 'downloads/logs_emb/QCFace_ir100' / RC.CLASSES['X'][0] / 'more.npy'
    other.write_text('x')
    with pytest.raises(SystemExit, match='embedder files are not in'):
        RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=files, baseline_needed=[*bfiles, other])
    (repo / 'downloads/logs_emb/QCFace_ir100' / RC.CLASSES['X'][0] / 'c.npy').write_text('tampered')
    with pytest.raises(SystemExit, match='differ from confirmatory_locks_baselines'):
        RC.check_locks(['X'], lab, root=repo, cfg=cfg, needed=files, baseline_needed=bfiles)


def test_write_locks_option_and_missing_session_logs(tmp_path):
    cfg = {'X': ['s1']}
    with pytest.raises(SystemExit, match='no log files'):
        RC.lock_inputs(cfg, ['X'], tmp_path, tmp_path / 'i.csv', tmp_path, tmp_path / 'o.csv')
    (tmp_path / 's1').mkdir()
    (tmp_path / 's1' / 'a.csv').write_text('a')
    (tmp_path / 's1' / 'notes.txt').write_text('not a log')
    f = RC.lock_inputs(cfg, ['X'], tmp_path, tmp_path / 'i.csv', tmp_path, tmp_path / 'o.csv', emb_root=tmp_path)
    assert [p.name for p in f] == ['a.csv']
    assert RC.write_locks(tmp_path / 'l.sha1', f, root=tmp_path) == 1
    assert (tmp_path / 'l.sha1').read_text().split()[1] == 's1/a.csv' and len((tmp_path / 'l.sha1').read_text().split()[0]) == 40
    (tmp_path / 'e' / 's1').mkdir(parents=True)
    (tmp_path / 'e' / 's1' / 'a.npy').write_text('a')
    c = tmp_path / 'c.json'
    c.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match='never overwritten'):  # the runner option
        RC.main(['--classes', 'X', '--classes_json', str(c), '--logs', str(tmp_path), '--emb_root', str(tmp_path / 'e'),
                 '--write_locks', str(tmp_path / 'l.sha1')])


def test_alt_labels_are_locked_and_need_their_own_out_root(tmp_path):
    repo, g, cfg, files, _ = _locked_repo(tmp_path)
    lab, alt = repo / 'downloads/labels', repo / 'downloads/labels_alt'
    assert RC.alt_label_files(lab, ['X']) == []  # secondary: nothing required
    with pytest.raises(SystemExit, match='does not list the labels'):
        (alt / 'X').mkdir(parents=True)
        (alt / 'X' / 'labels.csv').write_text('alt\n')
        RC.check_locks(['X'], alt, root=repo, cfg=cfg)  # an alt run on labels that were never locked
    c = tmp_path / 'c.json'
    c.write_text(json.dumps(cfg))
    logs = repo / 'downloads/logs'
    args = ['--classes', 'X', '--classes_json', str(c), '--labels_root', str(lab), '--logs', str(logs),
            '--index', str(logs / 'index.csv'), '--camera_overrides', str(repo / 'docs/camera_overrides.csv')]
    RC.main([*args, '--write_locks', str(tmp_path / 'l.sha1')])
    listed = [line.split()[1] for line in (tmp_path / 'l.sha1').read_text().splitlines()]
    assert sum(p.endswith(('labels/X/labels.csv', 'labels_alt/X/labels.csv')) for p in listed) == 2
    with pytest.raises(SystemExit, match='need their own --out_root'):
        RC.main(['--classes', 'X', '--labels_root', str(alt)])


def test_known_embedder_thresholds_must_match_the_recorded_ones():
    q = dict(emb_root='/x/QCFace_ir100', tau=0.76, delta=0.38, rho=0.8, tau_b0=0.90)
    a = _args(**q)
    assert RC.baseline_thresholds(a)['tau'] == 0.76
    assert a.thr_source.startswith('command line, equal to') and 'baseline_thresholds.md' in a.thr_source
    with pytest.raises(SystemExit, match='differ from the recorded'):
        RC.baseline_thresholds(_args(**{**q, 'tau': 0.77}))
    with pytest.raises(SystemExit, match='differ from the recorded'):
        RC.baseline_thresholds(_args(**{**q, 'emb_root': '/x/E_adaface_ir101_webface12m'}))  # Q's values for E
    assert RC.reference_thresholds('E')[RC.THRESHOLD_FILE]['tau_b0'] == 0.82
    RC.baseline_thresholds(_args(emb_root='/x/other_model', tau=0.5, delta=0.1, rho=0.5, tau_b0=0.5))  # unknown: free


def test_emb_root_equal_to_logs_is_refused(tmp_path):
    c = tmp_path / 'c.json'
    c.write_text(json.dumps({'X': ['s1']}))
    with pytest.raises(SystemExit, match='same folder as --logs'):
        RC.main(['--classes', 'X', '--classes_json', str(c), '--logs', str(tmp_path), '--emb_root', str(tmp_path),
                 '--ref_root', str(tmp_path), '--tau', '0.5', '--delta', '0.1', '--rho', '0.5', '--tau_b0', '0.6',
                 '--out_root', str(tmp_path / 'o')])


def test_reference_run_info_is_needed_and_labels_must_match(tmp_path):
    lab = tmp_path / 'labels' / 'X'
    lab.mkdir(parents=True)
    (lab / 'labels.csv').write_text('l\n')
    ref = tmp_path / 'ref'
    ref.mkdir()
    with pytest.raises(SystemExit, match='run_info.json'):
        RC.ref_run_info(ref, tmp_path / 'labels', ['X'])
    (ref / 'run_info.json').write_text(json.dumps(dict(labels_sha1={'X': 'f' * 40}, pose_gate={'max_yaw': 1.0})))
    with pytest.raises(SystemExit, match='labels of this run differ'):
        RC.ref_run_info(ref, tmp_path / 'labels', ['X'])
    (ref / 'run_info.json').write_text(json.dumps(dict(labels_sha1=RC.labels_sha1(tmp_path / 'labels', ['X']),
                                                       pose_gate={'max_yaw': 1.0})))
    assert RC.ref_run_info(ref, tmp_path / 'labels', ['X'])['pose_gate'] == {'max_yaw': 1.0}


def test_compare_embedders_exits_when_truth_or_labels_differ(tmp_path):
    lab = tmp_path / 'labels' / 'X'
    lab.mkdir(parents=True)
    (lab / 'labels.csv').write_text('l\n')
    ref = tmp_path / 'ref'
    ref.mkdir()
    (ref / 'run_info.json').write_text(json.dumps(dict(labels_sha1=RC.labels_sha1(tmp_path / 'labels', ['X']))))
    truth = pd.DataFrame(dict(session=['X|t1', 'X|t1'], identity=['X01', 'X02'], present=[1, 0]))
    rp = pd.DataFrame(dict(session=['X|t1'], camera='ALL'))
    for name, df in (('replay_all.csv', rp), ('audit_all.csv', rp), ('truth_all.csv', truth.assign(present=[1, 1]))):
        df.to_csv(ref / name, index=False)  # same sessions and roster, a different present
    a = RC.argparse.Namespace(out_root=str(tmp_path / 'o'), logs='l', emb_root='/e/m', landmarks_root=str(ref),
                              labels_root=str(tmp_path / 'labels'), classes=['X'], dev_session_clusters=False)
    r = RC.Runner(a)
    with pytest.raises(SystemExit, match='truth of the two runs differs'):
        r.compare_embedders(rp, truth, rp)
    (lab / 'labels.csv').write_text('edited\n')  # the labels of this run are not those of the reference run
    with pytest.raises(SystemExit, match='labels of this run differ'):
        r.compare_embedders(rp, truth, rp)


def test_files_changed_since_the_protocol_tag(tmp_path):
    repo, g = _repo(tmp_path)
    assert RC.changed_since('confirmatory-protocol-v1', root=repo) is None
    g('tag', 'confirmatory-protocol-v1')
    (repo / 'README').write_text('changed')
    (repo / 'new.py').write_text('x')
    g('add', 'new.py')
    g('commit', '-qm', 'later')
    assert RC.changed_since('confirmatory-protocol-v1', root=repo) == ['README', 'new.py']


def _rows(rule, vote_norm, conf, **extra):
    """Session-level replay rows (one per session) of one variant: conf = {session: [confirmed ids]}."""
    return [dict(session=s, camera='ALL', level='session', gallery='full', rule=rule, vote_norm=vote_norm,
                 negative=False, confirmed_ids=';'.join(ids), ttc_by_id=';'.join(f'{i}@1.0' for i in ids), **extra)
            for s, ids in conf.items()]


def test_primary_rule_and_plain_vote_are_not_mixed_in_stats():
    """B4 n_min 3 with the normalised vote (primary) and with the plain vote have the same rule, n_min and
    thresholds and differ only in vote_norm: every selection, the audit and the reference must keep them apart."""
    rep = pd.DataFrame(_rows('B4', 'candidate', {'X|t1': ['X01', 'X02']}, n_min=3.0)
                       + _rows('B4', 'k', {'X|t1': ['X01']}, n_min=3.0)
                       + _rows('B4', 'k', {'X|t1': ['X03']}, n_min=1.0))
    specs = dict(x.split(':', 1) for x in RC.rule_specs())
    pick = lambda name: ST.select_rows(rep, ST.parse_spec(f'{name}:{specs[name]}')[1])  # noqa: E731
    assert list(pick('B4n3vn').confirmed_ids) == ['X01;X02']  # primary: candidate rows only
    assert list(pick('B4n3').confirmed_ids) == ['X01']  # plain vote: k rows only, n_min 1 not mixed in
    assert list(pick('B4').confirmed_ids) == ['X03']
    aud = ST.read_audit(pd.DataFrame([dict(session='X|t1', identity='X02', rule='B4', n_min=3.0, vote_norm='candidate')]))
    assert ST.audit_bad(aud, 'B4n3vn', pick('B4n3vn').iloc[0]) == {'X02'}
    assert ST.audit_bad(aud, 'B4n3', pick('B4n3').iloc[0]) == set()  # the audit of one vote never hits the other
    truth = pd.DataFrame([dict(session='X|t1', identity=i, present=1) for i in ('X01', 'X02', 'X03')])
    res = ST.analyze(rep, truth, [(n, ST.parse_spec(f'{n}:{specs[n]}')[1]) for n in ('B4n3vn', 'B4n3')],
                     n_boot=20, seed=0, cluster_by='identity')
    m = res['metrics'].set_index(['rule', 'metric']).estimate
    assert m['B4n3vn', 'recall_roster'] == pytest.approx(2 / 3) and m['B4n3', 'recall_roster'] == pytest.approx(1 / 3)
    assert list(res['diffs'].reference.unique()) == ['B4n3vn']  # the primary rule is the first rule


def test_pose_gate_is_off_by_default():
    assert RC.Runner(RC.argparse.Namespace(out_root='/tmp/x', logs='l', emb_root=None)).gate is False
    assert RC.Runner(RC.argparse.Namespace(out_root='/tmp/x', logs='l', emb_root=None, pose_gate=True)).gate is True
    ap_help = subprocess.run([sys.executable, str(ROOT / 'scripts/run_confirmatory.py'), '--help'], capture_output=True,
                             text=True).stdout
    assert '--pose_gate' in ap_help and '--no_pose_gate' not in ap_help


def test_low_vector_table():
    vectors = pd.DataFrame([dict(**{'class': c}, identity=i, vectors=n) for c, i, n in
                            [('X', 'X01', 10), ('X', 'X02', 30), ('X', 'X03', 5), ('Y', 'Y01', 100), ('Y', 'Y02', 25)]])
    truth = pd.DataFrame([dict(session=s, identity=i, present=p) for s, i, p in
                          [('X|t1', 'X01', 1), ('X|t1', 'X02', 1), ('X|t1', 'X03', 0),
                           ('X|t2', 'X01', 0), ('X|t2', 'X02', 1), ('X|t2', 'X03', 1),
                           ('Y|t1', 'Y01', 1), ('Y|t1', 'Y02', 1)]])
    conf = {'X|t1': ['X01', 'X02', 'X03'], 'X|t2': ['X02'], 'Y|t1': ['Y01', 'Y02']}
    rep = pd.DataFrame(_rows('B4', 'candidate', conf, n_min=3.0) + _rows('B2', 'k', conf))
    audit = pd.DataFrame([dict(session='X|t1', identity='X01', rule='B2', vote_norm='k')])  # wrong for B2 only
    t = RC.low_vector_table(rep, truth, audit, vectors, ['X', 'Y']).set_index(['rule', 'class'])
    x = t.loc['B4n3vn', 'X']  # low in X: X01 (10) and X03 (5); present pairs X01@t1 and X03@t2
    assert (x.n_enrolled, x.n_low, x.present_pairs, x.correct_id, x.missed, x.wrong_identity, x.false_attendance) == \
        (3, 2, 2, 1, 1, 0, 1)
    assert x.p2 == 1 and x.recall_id == 0.5 and x.vote_norm == 'candidate' and t.loc['B2', 'X'].vote_norm == 'k'
    b2 = t.loc['B2', 'X']  # the audit marks X01@t1 as caused by someone else, for B2 only
    assert (b2.correct_id, b2.wrong_identity, b2.missed, b2.false_attendance, b2.p2) == (0, 1, 1, 1, 2)
    y = t.loc['B4n3vn', 'Y']  # no student below 25 (Y02 has exactly 25): a zero row is kept
    assert (y.n_low, y.present_pairs, y.correct_id, y.missed, y.false_attendance) == (0, 0, 0, 0, 0)
    assert np.isnan(y.recall_id)
    pooled = t.loc['B4n3vn', 'ALL']
    assert (pooled.n_enrolled, pooled.n_low, pooled.present_pairs, pooled.correct_id) == (5, 2, 2, 1)
    assert len(t) == 6  # 2 rules x (X, Y, ALL)
