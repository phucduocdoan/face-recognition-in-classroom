"""Tests for scripts/reconstruct_gallery.py on synthetic logs and crops (no real data)."""
import pickle
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import reconstruct_gallery as rg  # noqa: E402

from analysis.logio import random_identities, write_fake_log  # noqa: E402

LABELS = ['1', '2', '37']


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    """Logs G1 (gallery clip) and T1 (test clip) plus a crop folder made from their faces."""
    tmp = tmp_path_factory.mktemp('rg')
    ids = random_identities(3, seed=1)
    logs_dir = tmp / 'logs'
    truth = {c: write_fake_log(logs_dir, c, ids, n_tracks=9, faces_per_track=30, noise=1.0, seed=s)
             for c, s in (('G1', 2), ('T1', 3))}
    logs = rg.load_clip_logs(logs_dir)
    rng = np.random.default_rng(7)
    items = []  # (label, clip, row, frame, embedding)
    for c, (df, X) in logs.items():
        for r in range(len(df)):
            if c == 'T1' and r % 4 == 3:
                continue  # some test faces have no crop
            lab = LABELS[truth[c][r]]
            v = X[r] + 0.1 * rng.standard_normal(512) / np.sqrt(512)
            items.append((lab, c, r, int(df.frame[r]), v / np.linalg.norm(v)))
    crop_dir = tmp / 'crops'
    emb = {}
    for n, (lab, c, r, fr, v) in enumerate(items):
        p = crop_dir / lab / f'{lab}_face_{n:06d}_frame_{fr:06d}.jpg'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'')
        emb[f'{lab}/{p.name}'] = v
    paths, labels, frames = rg.list_crops(crop_dir)
    E = np.array([emb[p] for p in paths], np.float32)
    idx = faiss.IndexFlatIP(512)
    idx.add(E)
    faiss.write_index(idx, str(tmp / 'index.faiss'))
    (tmp / 'labels.pkl').write_bytes(pickle.dumps(labels))
    return dict(tmp=tmp, logs=logs, logs_dir=logs_dir, crop_dir=crop_dir, paths=paths,
                labels=labels, frames=frames, E=E, truth=truth, items=items)


def test_list_crops_order_and_frames(world):
    p, l = world['paths'], world['labels']
    assert p == sorted(p) and l == [x.split('/')[0] for x in p]
    assert world['frames'][0] == int(p[0].rsplit('_frame_', 1)[1].split('.')[0])
    assert list(dict.fromkeys(l)) == sorted(set(l))


def test_match_crops_finds_source_clip(world):
    src = rg.crop_source_table(world['paths'], world['labels'], world['frames'], world['E'],
                               world['logs'])
    assert (src['cos'] > 0.9).all() and (src['cos'] >= src['cos2']).all()
    assert set(src['clip']) == {'G1', 'T1'}
    # a crop with no face at its frame in any log has no source
    clip, best, _ = rg.match_crops(world['E'][:2], np.array([999999, 999999]), world['logs'])
    assert clip == ['', ''] and (best == -1).all()


def test_select_and_build_faiss():
    src = pd.DataFrame(dict(clip=['a', 'a', 'b', 'a'], cos=[0.9, 0.5, 0.95, 0.71]))
    assert rg.select_gallery(src, ['a'], 0.7).tolist() == [True, False, False, True]
    man = pd.DataFrame(dict(path=['x', 'y', 'z'], label=['1', '37', '2'], kept=[True, True, False]))
    E = np.eye(3, dtype=np.float32)
    X, lab = rg.build_faiss(man, E, ['x', 'y', 'z'], ['37'])
    assert lab == ['1'] and X.shape == (1, 3)


def test_gallery_stage_cli(world):
    out = world['tmp'] / 'out'
    rg.main(['gallery', '--crop_dir', str(world['crop_dir']), '--crop_index',
             str(world['tmp'] / 'index.faiss'), '--crop_labels', str(world['tmp'] / 'labels.pkl'),
             '--logs', str(world['logs_dir']), '--out', str(out), '--gallery_clips', 'G1'])
    lab = pickle.loads((out / 'gallery_src07_labels.pkl').read_bytes())
    idx = faiss.read_index(str(out / 'gallery_src07.faiss'))
    assert idx.ntotal == len(lab) > 0 and set(lab) <= {'1', '2'}  # 37 excluded
    lst = (out / 'list_src07.txt').read_text().split()
    src = pd.read_csv(out / 'crop_source.csv', dtype={'label': str}).set_index('path')
    assert (src.loc[lst, 'clip'] == 'G1').all() and (src.loc[lst, 'cos'] > 0.7).all()
    # deterministic: a second run gives the same index
    out2 = world['tmp'] / 'out2'
    rg.main(['gallery', '--crop_dir', str(world['crop_dir']), '--crop_index',
             str(world['tmp'] / 'index.faiss'), '--crop_labels', str(world['tmp'] / 'labels.pkl'),
             '--logs', str(world['logs_dir']), '--out', str(out2), '--gallery_clips', 'G1'])
    assert np.array_equal(idx.reconstruct_n(0, idx.ntotal),
                          faiss.read_index(str(out2 / 'gallery_src07.faiss')).reconstruct_n(0, idx.ntotal))


def test_wrong_label_order_is_rejected(world):
    with pytest.raises(SystemExit):
        rg.read_crop_embeddings(world['tmp'] / 'index.faiss', world['tmp'] / 'labels.pkl',
                                world['labels'][::-1])


def test_label_rows_one_crop_per_row(world):
    src = rg.crop_source_table(world['paths'], world['labels'], world['frames'], world['E'],
                               world['logs'])
    rows = rg.label_rows(src, world['E'], world['logs'], ['T1'], 0.7)
    assert not rows.duplicated(['camera', 'row']).any()
    truth = world['truth']['T1']
    # every labelled row has the label of its true identity, and unlabelled rows lack a crop
    assert (rows.label.to_numpy() == np.array(LABELS)[truth[rows.row.to_numpy()]]).all()
    assert len(rows) <= len(world['logs']['T1'][0])
    assert len(rows) > 0.6 * len(world['logs']['T1'][0])


def test_track_identity_rule():
    n = 10
    df = pd.DataFrame(dict(track_id=[1] * n + [2] * n + [3] * 2 + [4] * n + [5] * n,
                           time_sec=np.arange(4 * n + 2) * 0.2))
    logs = {'c': (df, None)}
    rows = []  # camera,row,label
    rows += [('c', i, '7') for i in range(n)]                               # track 1: all 7
    rows += [('c', n + i, '7' if i < 8 else '8') for i in range(n)]         # track 2: 80 % -> 7
    rows += [('c', 2 * n + 0, '7')]                                         # track 3: one face
    rows += [('c', 2 * n + 2 + i, '7' if i < 7 else '8') for i in range(n)]  # track 4: 70 %
    # track 5: none
    tr = rg.label_tracks(logs, pd.DataFrame(rows, columns=['camera', 'row', 'label']), ['c'])
    got = dict(zip(tr.track_id, tr.identity))
    assert got == {1: '7', 2: '7', 3: '', 4: '', 5: ''}
    t4 = tr[tr.track_id == 4].iloc[0]
    assert (t4.n_labelled, t4.top_label, t4.n_top) == (10, '7', 7)
    assert tr[tr.track_id == 5].iloc[0].n_labelled == 0


def test_trace_confirmations():
    cams = list(rg.SPLIT_OF)
    c = cams[2]  # a T07 clip
    s = rg.SPLIT_OF[c]
    res = pd.DataFrame([dict(session=s, camera='ALL', confirmed_ids='7;8;9')])
    tracks = pd.DataFrame([dict(camera=c, track_id=1, identity='7'), dict(camera=c, track_id=2, identity='9'),
                           dict(camera=c, track_id=3, identity=''), dict(camera=c, track_id=4, identity='8')])
    acc = pd.DataFrame([
        dict(session=s, camera=c, row=0, track_id=1, time=1.0, label='7'),
        dict(session=s, camera=c, row=1, track_id=1, time=2.0, label='7'),
        dict(session=s, camera=c, row=2, track_id=2, time=1.0, label='8'),   # 8 confirmed on a track of 9
        dict(session=s, camera=c, row=3, track_id=4, time=3.0, label='8'),
        dict(session=s, camera=c, row=4, track_id=3, time=1.0, label='9'),   # unlabelled track
    ])
    det, summ = rg.trace_confirmations(res, acc, tracks, {'7', '8', '9'})
    d = det.set_index('label')
    assert d.loc['7', 'first_correct'] and not d.loc['8', 'first_correct']
    assert d.loc['8', 'first_track_identity'] == '9' and d.loc['8', 'n_same_id'] == 1
    assert d.loc['9', 'first_track_identity'] == '' and d.loc['9', 'n_no_identity'] == 1
    r = summ.iloc[0]
    assert (r.confirmed, r.confirmed_present, r.present, r.first_correct, r.first_wrong_id,
            r.first_no_identity) == (3, 3, 3, 1, 1, 1)
    assert r.present_missed == 0 and r.any_same_id == 2


def test_parse_merge():
    assert rg.parse_merge('') == {} and rg.parse_merge('37:30, 5:6') == {'37': '30', '5': '6'}
    with pytest.raises(SystemExit):
        rg.parse_merge('37')


def test_gallery_stage_merge(world):
    base = ['--crop_dir', str(world['crop_dir']), '--crop_index', str(world['tmp'] / 'index.faiss'),
            '--crop_labels', str(world['tmp'] / 'labels.pkl'), '--logs', str(world['logs_dir']),
            '--gallery_clips', 'G1']
    out = world['tmp'] / 'outm'
    rg.main(['gallery', *base, '--out', str(out), '--version', 'src07m', '--merge', '37:2'])
    lab = pickle.loads((out / 'gallery_src07m_labels.pkl').read_bytes())
    assert set(lab) == {'1', '2'}  # 37 merged into 2, not excluded
    man = pd.read_csv(out / 'manifest_src07m.csv', dtype={'label': str})
    assert '37' not in set(man.label)
    # reuse_source gives the same gallery
    out2 = world['tmp'] / 'outm2'
    out2.mkdir()
    (out2 / 'crop_source.csv').write_bytes((out / 'crop_source.csv').read_bytes())
    rg.main(['gallery', *base, '--out', str(out2), '--version', 'src07m', '--merge', '37:2', '--reuse_source'])
    assert pickle.loads((out2 / 'gallery_src07m_labels.pkl').read_bytes()) == lab


def test_apply_user_answers():
    tr = pd.DataFrame([dict(camera='CAM_07__200028.932', track_id=4, n_rows=5, n_labelled=3, top_label='6',
                            n_top=3, frac=1.0, identity='6', t_first=0.0, t_last=1.0),
                       dict(camera='CAM_07__200028.932', track_id=5, n_rows=5, n_labelled=3, top_label='7',
                            n_top=3, frac=1.0, identity='7', t_first=0.0, t_last=1.0)])
    ans = {'inspect_CAM_07__200028.932_4': {'answer': '37'}, 'inspect_CAM_07__200028.932_5': {'answer': ''},
           'inspect_CAM_07__200028.932_9': {'answer': '18'}, 'xs_5_x': {'answer': 'yes'}}
    out = rg.apply_user_answers(tr, ans, {'37': '30'}).set_index('track_id')
    assert out.loc[4, 'identity'] == '30' and out.loc[4, 'source'] == 'user'
    assert out.loc[5, 'identity'] == '' and out.loc[5, 'source'] == 'user'
    assert out.loc[9, 'identity'] == '18' and len(out) == 3
    assert (tr.identity == ['6', '7']).all()  # input untouched


def test_confirming_face_fad_and_rule_trace():
    g = pd.DataFrame([dict(camera='c', row=i, track_id=t, time=tm) for i, (t, tm) in
                      enumerate([(1, 1.0), (2, 2.0), (2, 3.0), (2, 4.0), (1, 5.0), (1, 6.0)])])
    assert rg.confirming_face(g, 'B2').row == 0
    assert rg.confirming_face(g, 'FAD', 3).row == 3  # track 2 completes 3 hits at t=4 before track 1 (t=6)
    assert rg.confirming_face(g.iloc[:2], 'FAD', 3) is None
    s = rg.SPLIT_OF[list(rg.SPLIT_OF)[2]]
    c = list(rg.SPLIT_OF)[2]
    res = pd.DataFrame([dict(session=s, camera='ALL', rule='B2', confirmed_ids='7'),
                        dict(session=s, camera='ALL', rule='FAD', confirmed_ids='')])
    tracks = pd.DataFrame([dict(camera=c, track_id=1, identity='7')])
    acc = pd.DataFrame([dict(session=s, camera=c, row=0, track_id=1, time=1.0, label='7', rule='B2')])
    det, summ = rg.trace_confirmations(res, acc, tracks, {'7'}, rule='B2')
    assert len(det) == 1 and summ.iloc[0].first_correct == 1
    det, summ = rg.trace_confirmations(res, acc, tracks, {'7'}, rule='FAD')
    assert len(det) == 0 and summ.iloc[0].confirmed == 0
