"""Gallery from labelled tracks, replay inputs and the end-to-end run on synthetic logs and labels."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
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
    assert s[0].startswith('B4n3:rule=B4,n_min=3') and len(s) == 6 + 8
    assert len({x.split(':')[0] for x in s}) == len(s)
    assert [x.split(':')[0] for x in RC.rule_specs(baseline=True)[:3]] == ['B4n3', 'B2', 'B0']
    assert len(RC.rule_specs(baseline=True)) == 3 + 8
    p = RC.rule_specs(which='primary')
    assert p[:2] == ['B4n3:rule=B4,n_min=3,gallery=full', 'B2:rule=B2,gallery=full'] and len(p) == 3
    assert p[2].startswith('FAD_h3_s5:rule=FAD,hits=3,sample_interval=5')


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
             '--n_boot', '40', '--dev_session_clusters', '--no_pose_gate'])
    rep = pd.read_csv(out / 'replay_all.csv')
    assert set(rep.preset) == {f'paper_b{i}' for i in range(5)} | {'fad', 'conf_b4_n3'}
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
    assert set(lco.preset) == {'conf_b4_n3', 'paper_b2'}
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
    assert (out / 'probes/face_rates.csv').exists() and (out / 'probes/nonenrolled_probes.csv').exists()
    assert (out / 'stats_pooled/metrics.csv').exists()
    assert 'B4n3' in set(pd.read_csv(out / 'stats_pooled/metrics.csv').rule)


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
             '--landmarks_root', str(root0), '--set', 'primary', '--n_boot', '40', '--dev_session_clusters'])
    counts = pd.read_csv(out / 'X/gallery_full/step_counts_v1.csv')
    assert counts.set_index('step').dropped['pose'] > 0  # the gate removed the faces without landmarks
    params = json.loads((out / 'X/gallery_full/params_v1.json').read_text())
    assert params['pose_min_score'] == 0.3 and params['pose_max_yaw'] == 1.0 and params['pose_max_height'] == 2.5
    assert (out / 'X/gallery_lco_SER2/params_v1.json').exists()  # leave-camera-out galleries are gated too
    rep = pd.read_csv(out / 'replay_all.csv')
    assert set(rep.preset) == {'conf_b4_n3', 'paper_b2', 'fad'}
    fad = rep[(rep.camera == 'ALL') & (rep.rule == 'FAD')]
    assert set(zip(fad.hits, fad.sample_interval)) == {(3.0, 5.0)}
    assert json.loads((out / 'run_info.json').read_text())['pose_gate']['max_yaw'] == 1.0
    with pytest.raises(SystemExit, match='own --out_root'):  # a sensitivity run may not overwrite the default
        RC.main(['--no_pose_gate'])


def _args(**kw):
    base = dict(emb_root='/e', out_root='/tmp/x_baseline', out_root_given=True, tau=None, delta=None,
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
    f.write_text('# Q\n- tau: 0.31\n- delta = 0.04\nrho: 0.5\ntau_b0: 0.45\n')
    assert RC.baseline_thresholds(_args(thresholds_file=str(f)))['delta'] == 0.04
    assert RC.baseline_thresholds(_args(thresholds_file=str(f)))['tau_b0'] == 0.45
    f.write_text('tau: 0.31\n')
    with pytest.raises(SystemExit, match='no value'):
        RC.baseline_thresholds(_args(thresholds_file=str(f)))
    f.write_text('tau: 0.31\ndelta: 0.04\nrho: 0.5\n')  # B0 tau missing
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
