"""Synthetic four-class world: run_confirmatory, one baseline run and make_paper_tables with one command."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.logio import random_identities, write_fake_log  # noqa: E402
from scripts import make_paper_tables as MPT  # noqa: E402

# class -> sessions (first = enroll); made-up names, so the guard of the real sessions does not apply
CLASSES = {'X': ['xe', 'xt1', 'xt2'], 'Y': ['ye', 'yt1'], 'Z': ['ze', 'zt1'], 'W': ['we', 'wt1', 'wt2']}
IDS = random_identities(16, seed=23)  # per class: 01, 02, 03 enrolled, 90 a stranger
TR = 9  # tracks per identity and clip (x 30 faces): above the 160-vector floor of B2
THR = ['--tau', '0.62', '--delta', '0.2', '--rho', '0.8', '--tau_b0', '0.74']


def make_world(root):
    logs, idx = root / 'logs', []
    for c, (cls, sessions) in enumerate(CLASSES.items()):
        ids = IDS[4 * c:4 * c + 4]
        names = [f'{cls}01', f'{cls}02', f'{cls}03', f'{cls}90']
        labels = []
        for n, ses in enumerate(sessions):
            clips = ([('CAM_01__a', 'SER1', [0, 1, 2]), ('CAM_02__b', 'SER2', [2, 1])] if n == 0 else
                     [('CAM_01__c', 'SER1', [0, 3]), ('CAM_02__d', 'SER2', [1, 3])])  # 03 is absent in tests
            for m, (clip, serial, who) in enumerate(clips):
                write_fake_log(logs / ses, clip, ids[who], n_tracks=TR * len(who), faces_per_track=30, noise=0.9,
                               seed=100 * c + 10 * n + m)
                labels += [dict(log_dir=ses, camera=clip, track_id=t + 1, cluster='c000',
                                identity=names[who[t % len(who)]], status='empty') for t in range(TR * len(who))]
                idx.append(dict(log_dir=f'downloads/logs/{ses}', camera=clip, session=ses, date='2025-01-01',
                                time_of_day=f'0{8 + n}:{m}0:00.000', camera_serial=serial, camera_name='C',
                                class_label=cls, roll_call=False, width=2560, height=1440, fps=25, duration_s=300.0,
                                video_path=''))
        (root / 'labels' / cls).mkdir(parents=True)
        pd.DataFrame(labels).to_csv(root / 'labels' / cls / 'labels.csv', index=False)
    pd.DataFrame(idx).to_csv(root / 'index.csv', index=False)
    (root / 'classes.json').write_text(json.dumps(CLASSES))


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


def test_one_command_makes_every_table(tmp_path):
    make_world(tmp_path)
    run = tmp_path / 'conf'
    embs = [x for e in ('emb1',) for x in ('--emb', f'{e}={_emb_root(tmp_path / "logs", tmp_path / e)}')]
    argv = ['--run', '--run_root', str(run), *embs, '--n_boot', '30', *THR,
            '--classes', *CLASSES, '--classes_json', str(tmp_path / 'classes.json'), '--labels_root',
            str(tmp_path / 'labels'), '--logs', str(tmp_path / 'logs'), '--index', str(tmp_path / 'index.csv')]
    with pytest.raises(SystemExit, match='only apply to a baseline'):  # thresholds never reach embedder A
        MPT.main(argv)
    at = argv.index('--tau')
    del argv[at:at + len(THR)]
    # baselines take their thresholds from the command line: run A first, then the whole command
    MPT.RC.main([*argv[argv.index('--classes'):], '--out_root', str(run), '--n_boot', '30'])
    # alternative labels: in X the stranger of the test sessions is taken to be the absent student X03
    shutil.copytree(tmp_path / 'labels', tmp_path / 'labels_alt')
    f = tmp_path / 'labels_alt' / 'X' / 'labels.csv'
    f.write_text(f.read_text().replace(',X90,', ',X03,'))
    with pytest.raises(SystemExit, match='add --run'):
        MPT.main(['--run_root', str(run), '--alt_labels', str(tmp_path / 'labels_alt')])
    MPT.main([*argv, *THR, '--alt_labels', str(tmp_path / 'labels_alt')])
    out = run / 'paper_tables'
    t11, t2a = pd.read_csv(out / 'T11_alt_labels.csv'), pd.read_csv(out / 'T2_primary.csv')
    assert list(t11.columns) == list(t2a.columns) and set(t11.rule) == {'B4n3vn', 'B2'} and len(t11) == (6 + 1) * 2
    x = lambda t: t[(t['class'] == 'X') & (t.rule == 'B2')].present_pairs.sum()  # noqa: E731
    assert x(t11) == x(t2a) + 2  # X03 now present in both X test sessions
    assert 'T11_alt_labels' in (out / 'README.md').read_text()
    assert json.loads((tmp_path / 'conf_alt' / 'run_info.json').read_text())['rule_set'] == 'primary'
    with pytest.raises(SystemExit, match='was not run on the labels'):
        MPT.main(['--run_root', str(run), '--alt_labels', str(tmp_path / 'labels'), '--n_boot', '30',
                  '--out', str(tmp_path / 't3')])
    names = ['T1_design', 'T2_primary', 'T3_rules', 'T3_diffs', 'T4_camera', 'T5_leave_camera_out', 'T5_lco_diffs',
             'T5_lco_removed', 'T6_baselines', 'T6_diffs', 'T7_roster', 'T7_time_to_confirm', 'T7_face_rates',
             'T7_probes', 'T8_audit', 'T9_gallery_steps', 'T9_gallery_students', 'T9_floor', 'T10_low_vectors']
    readme = (out / 'README.md').read_text()
    for n in names:
        for ext in ('csv', 'md', 'tex'):
            assert (out / f'{n}.{ext}').stat().st_size > 0, (n, ext)
        assert n in readme
    assert (out / 'fig_coverage.png').exists() and (out / 'fig_coverage.pdf').exists()

    t1 = pd.read_csv(out / 'T1_design.csv')
    assert set(t1['class']) == set(CLASSES) and len(t1) == sum(map(len, CLASSES.values()))
    t2 = pd.read_csv(out / 'T2_primary.csv')
    assert len(t2) == (6 + 1) * 3 and set(t2.rule) == {'B4n3vn', 'B2', 'FAD_h3_s5'}  # 6 test sessions + pooled
    assert (t2.P2 == t2.known_absent + t2.wrong_identity).all()
    np.testing.assert_allclose(t2.recall_id, t2.correct / t2.present_pairs)
    prim = t2[t2.rule == 'B4n3vn']
    pooled = prim[prim['class'] == 'ALL'].iloc[0]
    assert pooled.present_pairs == prim[prim['class'] != 'ALL'].present_pairs.sum() == 12
    assert pooled.correct > 0
    assert len(pd.read_csv(out / 'T3_rules.csv')) == len(MPT.SPECS)
    t4 = pd.read_csv(out / 'T4_camera.csv')
    assert set(t4.camera_serial) == {'SER1', 'SER2'} and len(t4) == 6
    t5 = pd.read_csv(out / 'T5_leave_camera_out.csv')
    assert set(t5.rule) == {'B4n3vn', 'B4n3vn_lco', 'B2', 'B2_lco'}
    d5 = pd.read_csv(out / 'T5_lco_diffs.csv')
    assert all(r.reference == f'{r.rule}_lco' for r in d5.itertuples())  # full minus leave-out
    v = t5.set_index('rule').recall_id
    r = d5[(d5.rule == 'B2') & (d5.metric == 'recall_id')].iloc[0]
    assert r['diff'] == pytest.approx(v['B2'] - v['B2_lco'])
    t6 = pd.read_csv(out / 'T6_baselines.csv')
    assert len(t6) == 2 * 4
    same = t6.set_index('rule')  # rotated embeddings keep every cosine: the same B2 result
    assert same.correct['B2_A'] == same.correct['B2_emb1']
    pooled_b2 = t2[(t2['class'] == 'ALL') & (t2.rule == 'B2')].iloc[0]
    assert same.correct['B2_A'] == pooled_b2.correct and same.P2['B2_A'] == pooled_b2.P2
    assert set(pd.read_csv(out / 'T6_diffs.csv').reference) == {'B4n3vn_A'}
    for n in ('T7_face_rates', 'T7_probes'):  # every rule is named, the B4 variants (no n_min in these files) too
        assert set(pd.read_csv(out / f'{n}.csv').rule) == set(MPT.SPECS), n
    t8 = pd.read_csv(out / 'T8_audit.csv')
    assert set(t8.block) == {'session', 'class', 'all'} and {'B4n3vn', 'B4n3', 'B4', 'B2'} <= set(t8.rule)
    assert '| - | - | - |' in (out / 'T1_design.md').read_text()  # enroll rows: blank, counts not "1.000"
    assert '1.000' not in (out / 'T1_design.md').read_text()
    assert '\\begin{tabular}' in (out / 'T2_primary.tex').read_text()
    assert 'no QCFace run' in readme  # the made-up embedders do not count as the protocol's ones

    info = json.loads((tmp_path / 'conf_emb1' / 'run_info.json').read_text())
    (tmp_path / 'conf_emb1' / 'run_info.json').write_text(json.dumps(dict(info, labels_sha1={})))
    with pytest.raises(SystemExit, match='labels or truth differ'):
        MPT.main(['--run_root', str(run), '--baseline', f'emb1={tmp_path / "conf_emb1"}', '--n_boot', '30',
                  '--out', str(tmp_path / 't2')])
