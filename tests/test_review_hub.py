import fcntl
import importlib.util
import json
import threading
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hub', ROOT / 'tools/review_hub/server.py')
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)


@pytest.fixture(autouse=True)
def _all_clusters_asked(monkeypatch):
    monkeypatch.setattr(hub, 'MIN_TRACKS', 1)  # the yes/no tests below set 3 again


def test_answers_roundtrip(tmp_path):
    assert hub.load_answers(tmp_path) == {}
    hub.save_answer(tmp_path, 'q1', 'yes', 'ghi chú')
    hub.save_answer(tmp_path, 'q2', 'no', '')
    a = hub.load_answers(tmp_path)
    assert a['q1']['answer'] == 'yes' and a['q1']['note'] == 'ghi chú' and a['q2']['answer'] == 'no'
    assert not list(tmp_path.glob('*.tmp'))
    hub.save_answer(tmp_path, 'q2', '', '')  # clearing removes it
    assert 'q2' not in hub.load_answers(tmp_path)
    with pytest.raises(ValueError):
        hub.save_answer(tmp_path, '', 'x', '')


def test_broken_answers_file_is_kept(tmp_path):
    (tmp_path / 'answers.json').write_text('{oops')
    assert hub.load_answers(tmp_path) == {}
    assert (tmp_path / 'answers.json.bad').exists()


def test_questions_merge(tmp_path):
    (tmp_path / 'questions.json').write_text(json.dumps([{'id': 'a'}]))
    (tmp_path / 'questions_extra.json').write_text(json.dumps([{'id': 'b'}]))
    assert [q['id'] for q in hub.load_questions(tmp_path)] == ['a', 'b']


@pytest.fixture
def dl(tmp_path):
    for d in ('review', 'results', 'labels', 'logs', 'gallery'):
        (tmp_path / d).mkdir()
        (tmp_path / d / 'a.jpg').write_bytes(b'\xff\xd8x')
    (tmp_path / 'review' / 'note.txt').write_text('x')
    (tmp_path / 'secret.jpg').write_bytes(b'x')
    return tmp_path


def test_path_allow_list(dl):
    ok = hub.safe_image(dl, 'results/a.jpg')
    assert ok and ok.name == 'a.jpg'
    assert hub.safe_image(dl, 'review/a.jpg')
    for bad in ('logs/a.jpg', 'gallery/a.jpg', 'secret.jpg', '../secret.jpg', 'results/../secret.jpg',
                'results/../logs/a.jpg', '/etc/passwd', 'review/note.txt', 'results', 'results/nope.jpg', '', 'results/a.jpg\0'):
        assert hub.safe_image(dl, bad) is None, bad


def test_symlink_escape(dl, tmp_path_factory):
    out = tmp_path_factory.mktemp('outside') / 'x.jpg'
    out.write_bytes(b'x')
    (dl / 'results' / 'link.jpg').symlink_to(out)
    assert hub.safe_image(dl, 'results/link.jpg') is None


def test_http_traversal_and_answer(dl):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(dl))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        assert urllib.request.urlopen(base + '/img/results/a.jpg').read().startswith(b'\xff\xd8')
        for u in ('/img/logs/a.jpg', '/img/results/%2e%2e/secret.jpg', '/img/..%2fsecret.jpg', '/img/%2e%2e/%2e%2e/etc/passwd'):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + u)
            assert e.value.code == 404
        req = urllib.request.Request(base + '/api/answer', json.dumps({'id': 'q', 'answer': 'yes', 'note': ''}).encode(),
                                     {'Content-Type': 'application/json'}, method='PUT')
        assert json.load(urllib.request.urlopen(req))['ok']
        assert json.load(urllib.request.urlopen(base + '/api/answers'))['q']['answer'] == 'yes'
    finally:
        srv.shutdown()
        srv.server_close()


# ---- merge review, group version ----
VG = {  # 4-D vectors; cosines to X01 (A): B .80, C .70, D .60, E (clash) .90, F .54 (below the cut; with the merged X01 mean .59)
    'A': [1, 0, 0, 0], 'B': [.8, .6, 0, 0], 'C': [.7, 0, .7141, 0], 'D': [.6, -.8, 0, 0], 'E': [.9, 0, .4359, 0], 'F': [.54, .18, .2268, .79]}
GROUP = [('s1', 'CAM_1', 1, 'X01', VG['A']), ('s2', 'CAM_1', 2, 'X01', VG['A']), ('s3', 'CAM_1', 3, 'X01', VG['A']),
         ('s1', 'CAM_1', 4, 'X02', VG['B']), ('s1', 'CAM_1', 5, 'X03', VG['C']), ('s3', 'CAM_1', 6, 'X04', VG['D']),
         ('s1', 'CAM_1', 8, 'X05', VG['E']), ('s2', 'CAM_1', 9, 'X06', VG['F'])]


def group_class(tmp_path, clash_2_3=False):
    """Returns (data dir with class X, logs dir). X01 and X05 share frames 1-10 of s1/CAM_1 (clash); X02 and X03 share frames 21-30
    only when clash_2_3."""
    d = tmp_path / 'labels'
    d.mkdir(parents=True)
    make_merge_class(d, GROUP)
    logs = tmp_path / 'logs'
    (logs / 's1').mkdir(parents=True)
    fr = {1: range(1, 11), 8: range(1, 11), 4: range(21, 31), 5: range(21, 31) if clash_2_3 else range(31, 41)}
    (logs / 's1' / 'CAM_1.csv').write_text('camera,frame,time_sec,track_id,x1\n' + ''.join(f'CAM_1,{f},0.2,{t},0\n' for t, r in fr.items() for f in r))
    return d, logs


def test_group_building_order_rel_and_header(tmp_path):
    d, logs = group_class(tmp_path)
    m = hub.merge_group(d, 'X', logs=logs)
    g = m['group']
    assert g['anchor']['id'] == 'X01' and g['anchor']['tracks'] == 3 and len(g['anchor']['sessions']) == 3  # most candidates, ties: more tracks
    assert [(c['id'], c['clash']) for c in g['cands']] == [('X02', False), ('X03', False), ('X04', False), ('X05', True)]  # cosine desc, clash last
    assert [c['cosine'] for c in g['cands']] == pytest.approx([.8, .7, .6, .9], abs=.01)
    assert g['cands'][0]['sessions'][0]['crops'] == ['labels/X/crops/s1__CAM_1__4__0.jpg'] and g['cands'][3]['tracks'] == 1
    rel = {(r['a'], r['b']): r for r in g['rel']}  # candidates against each other: X02-X03 .56 similar, X02-X05 / X03-X05 similar
    assert set(rel) == {('X02', 'X03'), ('X02', 'X05'), ('X03', 'X05')} and not any(r['clash'] for r in rel.values())
    assert rel[('X02', 'X03')]['cosine'] == pytest.approx(.56, abs=.01)
    # header: 7 unanswered non-clash pairs (X01-X05 is a clash and not counted), 6 IDs, answers not written by a view
    assert (m['pairs_left'], m['ids_now'], m['answered'], m['skipped']) == (7, 6, 0, 0) and m['anchors_left'] >= 2
    assert not (d / 'X' / 'merge_answers.csv').exists()
    # "Để sau" = skip the anchor, nothing saved; all skipped: restart, not on the last one
    assert hub.merge_group(d, 'X', ['X01'], logs)['group']['anchor']['id'] != 'X01'
    every = ['X01', 'X02', 'X03', 'X05', 'X06', 'X04']
    assert hub.merge_group(d, 'X', every, logs)['group']['anchor']['id'] == 'X01'
    assert hub.merge_group(d, 'X', every[1:] + ['X01'], logs)['group']['anchor']['id'] == 'X02'
    # two candidates that clash with each other are listed as such
    d2, logs2 = group_class(tmp_path / 'c', clash_2_3=True)
    rel = {(r['a'], r['b']): r for r in hub.merge_group(d2, 'X', logs=logs2)['group']['rel']}
    assert rel[('X02', 'X03')]['clash'] is True
    # no logs: nothing is a clash
    assert not any(c['clash'] for c in hub.merge_group(d, 'X')['group']['cands'])


def test_group_clash_blocking_saves_nothing(tmp_path):
    d, logs = group_class(tmp_path, clash_2_3=True)
    before = (d / 'X' / 'labels.csv').read_text()
    for same in (['X05'], ['X02', 'X03'], ['X99'], ['X06']):  # clash with anchor, clash with each other, unknown, not a candidate
        with pytest.raises(ValueError):
            hub.merge_group_answer(d, 'X', 'X01', same, logs=logs)
    with pytest.raises(ValueError):
        hub.merge_group_answer(d, 'X', 'X01', ['X02'], 'unsure', logs=logs)  # unsure takes no ticked IDs
    with pytest.raises(ValueError):
        hub.merge_group_answer(d, 'X', 'X99', [], logs=logs)
    with pytest.raises(ValueError):
        hub.merge_group_answer(d, 'X', 'X01', ['X02'], shown=['X03'], logs=logs)  # ticked but not on the page
    assert (d / 'X' / 'labels.csv').read_text() == before and not (d / 'X' / 'merge_answers.csv').exists()
    assert not (d / 'X' / 'hub_undo.json').exists()
    hub.merge_group_answer(d, 'X', 'X01', ['X02'], logs=logs)  # one of the two clashing ones is fine


def test_group_multi_merge_answers_recompute_and_undo(tmp_path):
    d, logs = group_class(tmp_path)
    before = (d / 'X' / 'labels.csv').read_text()
    assert not any(p['id_a'] == 'X01' and p['id_b'] == 'X06' for p in hub.merge_candidates(d, 'X', logs=logs))
    r = hub.merge_group_answer(d, 'X', 'X01', ['X03', 'X02'], logs=logs)
    assert r['keep'] == 'X01' and sorted(r['dropped']) == ['X02', 'X03'] and (r['yes'], r['no'], r['unsure']) == (2, 2, 0)
    f = {k: v[1] for k, v in _flags(tmp_path / 'labels').items()}
    assert f[4] == f[5] == 'X01' and f[6] == 'X04' and f[8] == 'X05'
    rows = [l.split(',')[:3] for l in (d / 'X' / 'merge_answers.csv').read_text().splitlines()]
    assert rows[0] == ['id_a', 'id_b', 'answer'] and sorted(rows[1:]) == [
        ['X01', 'X02', 'yes'], ['X01', 'X03', 'yes'], ['X01', 'X04', 'no'], ['X01', 'X05', 'no']]  # the clash one is "no" by itself
    # recompute: X01 is now the mean of 5 tracks, X06 (below the cut before) became a candidate; answered pairs are not asked again
    c = {(p['id_a'], p['id_b']): p for p in hub.merge_candidates(d, 'X', logs=logs)}
    assert ('X01', 'X06') in c and c[('X01', 'X06')]['cosine'] == pytest.approx(.59, abs=.02) and c[('X01', 'X06')]['tracks_a'] == 5
    assert not any(k[0] == 'X01' and k[1] in ('X02', 'X03', 'X04', 'X05') for k in c)
    m = hub.merge_group(d, 'X', logs=logs)
    assert m['ids_now'] == 4 and m['answered'] == 4
    # Z: one step undoes all merges and all four answers
    assert hub._back(d, 'X') == ('X01', 'group')
    assert (d / 'X' / 'labels.csv').read_text() == before
    assert [l for l in (d / 'X' / 'merge_answers.csv').read_text().splitlines()[1:]] == []
    m = hub.merge_group(d, 'X', logs=logs)
    assert m['ids_now'] == 6 and m['group']['anchor']['id'] == 'X01' and len(m['group']['cands']) == 4


def test_group_keeps_biggest_id_and_none_unsure_and_answer_mapping(tmp_path):
    d, logs = group_class(tmp_path)
    # the anchor is not the biggest ID: X02 gets a second track, so X02 + X01 ... X01 (3 tracks) still wins; make X03 the biggest
    hub.merge_group_answer(d, 'X', 'X01', [], logs=logs)  # none are the same: "no" for the 3 + the clash one
    rows = (d / 'X' / 'merge_answers.csv').read_text().splitlines()[1:]
    assert sorted(r.split(',')[:3] for r in rows) == [['X01', 'X02', 'no'], ['X01', 'X03', 'no'], ['X01', 'X04', 'no'], ['X01', 'X05', 'no']]
    assert hub._back(d, 'X')[1] == 'group' and (d / 'X' / 'merge_answers.csv').read_text().count('\n') == 1
    # unsure for all: non-clash shown candidates "unsure", the clash one "no"; the group is not asked again
    hub.merge_group_answer(d, 'X', 'X01', [], 'unsure', logs=logs)
    ans = {tuple(r.split(',')[:2]): r.split(',')[2] for r in (d / 'X' / 'merge_answers.csv').read_text().splitlines()[1:]}
    assert ans == {('X01', 'X02'): 'unsure', ('X01', 'X03'): 'unsure', ('X01', 'X04'): 'unsure', ('X01', 'X05'): 'no'}
    assert hub.merge_group(d, 'X', logs=logs)['group']['anchor']['id'] != 'X01'
    hub._back(d, 'X')
    # keep = most tracks among anchor + ticked: anchor X04 (1 track) with X01 (3 tracks) -> X01 is kept, the answer is still (X04, X01)
    hub.merge_answer(d, 'X', 'X02', 'X03', 'no')  # X02 != X03, said before
    r = hub.merge_group_answer(d, 'X', 'X04', ['X01'], shown=['X01'], logs=logs)
    assert (r['keep'], r['dropped']) == ('X01', ['X04'])
    # mapping rule: X04 now lives in X01; the answer "X02 vs X03: no" is about two IDs, both still there, still counts
    assert ('X02', 'X03') not in {(p['id_a'], p['id_b']) for p in hub.merge_candidates(d, 'X', logs=logs)}
    # an old answer about a merged-away ID is valid for the ID that contains it: X03 goes into X01, so X01 vs X02 is "no" too
    hub.merge_group_answer(d, 'X', 'X01', ['X03'], shown=['X03'], logs=logs)
    assert not any(p['id_a'] == 'X01' and p['id_b'] == 'X02' for p in hub.merge_candidates(d, 'X', logs=logs))


def test_group_thr_cut_clamp_and_recorded_answers_stay(tmp_path):
    d, logs = group_class(tmp_path)
    ids = lambda m: [c['id'] for c in m['group']['cands']]
    assert ids(hub.merge_group(d, 'X', logs=logs)) == ['X02', 'X03', 'X04', 'X05']  # default .55: F (.54) is out
    m5 = hub.merge_group(d, 'X', logs=logs, thr=0.5)
    assert m5['group']['anchor']['id'] == 'X01' and 'X06' in ids(m5) and m5['pairs_left'] > hub.merge_group(d, 'X', logs=logs)['pairs_left']
    assert ids(hub.merge_group(d, 'X', logs=logs, thr='0.75'))[:1] == ['X02'] and 'X03' not in ids(hub.merge_group(d, 'X', logs=logs, thr='0.75'))
    assert (hub.merge_thr(None), hub.merge_thr('abc'), hub.merge_thr('nan'), hub.merge_thr(0.1), hub.merge_thr(7), hub.merge_thr('0.4')) == (0.55, 0.55, 0.55, 0.3, 0.9, 0.4)
    assert ids(hub.merge_group(d, 'X', logs=logs, thr=0.01)) == ids(hub.merge_group(d, 'X', logs=logs, thr=0.3))  # clamped to .3
    with pytest.raises(ValueError):  # F is only a candidate at the lower cut
        hub.merge_group_answer(d, 'X', 'X01', ['X06'], shown=['X06'], logs=logs)
    hub.merge_group_answer(d, 'X', 'X01', [], logs=logs)  # answers the .55 candidates "no"
    left = hub.merge_group(d, 'X', logs=logs, thr=0.5)  # recorded answers stay valid at the lower cut: only F is new
    new = {(p['id_a'], p['id_b']) for p in hub.merge_candidates(d, 'X', logs=logs, thr=0.5) if 'X01' in (p['id_a'], p['id_b'])}
    assert new == {('X01', 'X06')} and left['group'] is not None
    r = hub.merge_group_answer(d, 'X', 'X01', ['X06'], shown=['X06'], logs=logs, thr=0.5)
    assert r['yes'] == 1 and r['dropped'] == ['X06']


def test_group_thr_over_http(tmp_path):
    d, logs = group_class(tmp_path)
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    get = lambda q: json.load(urllib.request.urlopen(base + '/api/label/merge_group?cls=X' + q))
    try:
        assert len(get('')['group']['cands']) == 4 and len(get('&thr=0.5')['group']['cands']) == 5
        assert len(get('&thr=zzz')['group']['cands']) == 4 and len(get('&thr=0')['group']['cands']) == len(get('&thr=0.3')['group']['cands'])
        req = urllib.request.Request(base + '/api/label/merge_group?thr=0.5', json.dumps({'cls': 'X', 'anchor': 'X01', 'same': ['X06']}).encode(),
                                     {'Content-Type': 'application/json'}, method='POST')  # thr in the URL, as for GET
        assert json.load(urllib.request.urlopen(req))['yes'] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_group_over_http_and_without_vectors(tmp_path):
    d, logs = group_class(tmp_path)
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'

    def post(path, obj):
        req = urllib.request.Request(base + path, json.dumps(obj).encode(), {'Content-Type': 'application/json'}, method='POST')
        return json.load(urllib.request.urlopen(req))
    try:
        m = json.load(urllib.request.urlopen(base + '/api/label/merge_group?cls=X'))
        assert m['group']['anchor']['id'] == 'X01' and m['group']['cands'][-1]['clash'] is True
        m = json.load(urllib.request.urlopen(base + '/api/label/merge_group?cls=X&skip=X01'))
        assert m['group']['anchor']['id'] != 'X01' and m['skipped'] == 1
        with pytest.raises(urllib.error.HTTPError) as e:
            post('/api/label/merge_group', {'cls': 'X', 'anchor': 'X01', 'same': ['X05']})  # clash: blocked
        assert e.value.code == 400
        r = post('/api/label/merge_group', {'cls': 'X', 'anchor': 'X01', 'same': ['X02'], 'shown': ['X02', 'X03', 'X04', 'X05']})
        assert (r['keep'], r['yes'], r['no']) == ('X01', 1, 3)
        assert post('/api/label/back', {'cls': 'X'}) == {'ok': True, 'cluster': 'X01', 'action': 'group'}
        assert json.load(urllib.request.urlopen(base + '/api/label/merge_group?cls=X'))['answered'] == 0
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + '/api/label/merge_group?cls=NOPE')
        assert e.value.code == 400
        assert json.load(urllib.request.urlopen(base + '/api/label/merge?cls=X'))['pair'] is not None  # the pair API still works
    finally:
        srv.shutdown()
        srv.server_close()
    make_suggest_class(tmp_path / 'c', with_npz=False)
    assert hub.merge_group(tmp_path / 'c', 'X') == {'answered': 0, 'anchors_left': 0, 'pairs_left': 0, 'ids_now': 4, 'skipped': 0, 'group': None}  # IDs are counted from labels.csv


# ---- labelling ----
def make_class(root, cls='X'):
    d = root / cls
    (d / 'crops').mkdir(parents=True)
    rows = ['log_dir,camera,track_id,n_faces,width,cluster']
    spec = [('s1', 'CAM_1', 1, 'c001'), ('s1', 'CAM_1', 2, 'c001'), ('s2', 'CAM_1', 3, 'c001'),
            ('s1', 'CAM_1', 4, 'c002'), ('s1', 'CAM_1', 5, 'c003')]
    for ld, cam, tid, c in spec:
        rows.append(f'{ld},{cam},{tid},20,50.0,{c}')
        (d / 'crops' / f'{ld}__{cam}__{tid}__0.jpg').write_bytes(b'x')
    (d / 'clusters.csv').write_text('\n'.join(rows) + '\n')
    return d


def test_label_flow_and_compat(tmp_path):
    d = make_class(tmp_path)
    v = hub.view(tmp_path, 'X')
    assert v['total'] == 3 and v['done'] == 0
    assert v['cluster']['id'] == 's001'  # multi-session and largest first
    assert hub.act(tmp_path, 'X', 'new', 's001')['identity'] == 'X01'
    assert hub.act(tmp_path, 'X', 'new', 's002')['identity'] == 'X02'
    hub.act(tmp_path, 'X', 'same', 's003', 'X01')
    v = hub.view(tmp_path, 'X')
    assert v['done'] == 3 and v['cluster'] is None and [p['id'] for p in v['ids']] == ['X01', 'X02']
    # same file format as the old tool: the old loader reads it back, columns unchanged
    old = hub.OLD.load_state(tmp_path, 'X')
    assert sorted((t['track_id'], t['identity'], t['cluster']) for t in old)[0] == (1, 'X01', 's001')
    assert (d / 'labels.csv').read_text().splitlines()[0] == 'log_dir,camera,track_id,cluster,identity,status'
    # and build_track_gallery.read_labels accepts it
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.build_track_gallery import read_labels
    lab = read_labels(d / 'labels.csv')
    assert sorted(lab.identity) == ['X01', 'X01', 'X01', 'X01', 'X02'] and list(lab.status) == [''] * 5


def test_split_back_status(tmp_path):
    make_class(tmp_path)
    with pytest.raises(ValueError):
        hub.act(tmp_path, 'X', 'split', 's001', tracks=[])
    r = hub.act(tmp_path, 'X', 'split', 's001', tracks=[['s2', 'CAM_1', 3]])
    assert r['new_cluster'] not in ('s001', 's002', 's003')
    st = hub.OLD.load_state(tmp_path, 'X')
    assert {t['track_id']: t['cluster'] for t in st}[3] == r['new_cluster']
    hub.act(tmp_path, 'X', 'notstudent', 's002')
    hub.act(tmp_path, 'X', 'skip', 's003')
    assert hub.view(tmp_path, 'X')['done'] == 2
    assert hub.back(tmp_path, 'X') == 's003'
    assert hub.back(tmp_path, 'X') == 's002'
    assert hub.back(tmp_path, 'X') == 's001'  # undoes the split
    assert {t['track_id']: t['cluster'] for t in hub.OLD.load_state(tmp_path, 'X')}[3] == 's001'
    assert hub.back(tmp_path, 'X') is None
    with pytest.raises(ValueError):
        hub.act(tmp_path, 'X', 'same', 's001', 'X99')


def test_queue_biggest_first_and_progress(tmp_path):
    d = make_class(tmp_path)
    rows = (d / 'clusters.csv').read_text().splitlines()
    # make c002 (single session) the biggest cluster: 4 tracks in s1; c001 stays multi-session with 3
    extra = [f's1,CAM_1,{10 + i},20,50.0,c002' for i in range(3)]
    (d / 'clusters.csv').write_text('\n'.join(rows + extra) + '\n')
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == 's002'
    assert (v['tracks_done'], v['tracks_total']) == (0, 8)
    hub.act(tmp_path, 'X', 'new', 's002')
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == 's001' and v['tracks_done'] == 4
    # the labelling view exposes nothing but tracks, crops and labels: no recognizer/gallery fields
    keys = set(v['cluster']['tracks'][0])
    assert keys == {'log_dir', 'camera', 'track_id', 'n_faces', 'identity', 'status', 'crops'}
    assert set(v) == {'done', 'total', 'left', 'small', 'cluster', 'ids', 'tracks_done', 'tracks_total', 'suggest',
                      'order', 'queue', 'pos'}
    assert v['suggest'] == []  # no track_emb.npz: no suggestions, no error


def test_split_whole_session_and_undo(tmp_path):
    make_class(tmp_path)
    # s1 tracks 1,2 and s2 track 3 are in c001/s001: split the whole s2 session out
    hub.act(tmp_path, 'X', 'new', 's002')
    r = hub.act(tmp_path, 'X', 'split', 's001', tracks=[['s2', 'CAM_1', '3']])
    st = {t['track_id']: t['cluster'] for t in hub.OLD.load_state(tmp_path, 'X')}
    assert st[3] == r['new_cluster'] and st[1] == st[2] == 's001'
    v = hub.view(tmp_path, 'X', r['new_cluster'])
    assert [t['log_dir'] for t in v['cluster']['tracks']] == ['s2']
    # a single-session cluster cannot be split by session (all tracks selected)
    with pytest.raises(ValueError):
        hub.act(tmp_path, 'X', 'split', r['new_cluster'], tracks=[['s2', 'CAM_1', '3']])
    assert hub.back(tmp_path, 'X') == 's001'  # the refused split pushed nothing; this undoes the real split
    assert {t['track_id']: t['cluster'] for t in hub.OLD.load_state(tmp_path, 'X')}[3] == 's001'
    assert hub.back(tmp_path, 'X') == 's002'


def test_later_saves_nothing(tmp_path):
    d = make_class(tmp_path)
    hub.act(tmp_path, 'X', 'new', 's003')
    files = {p.name: p.read_bytes() for p in d.glob('*.*')}
    first = hub.view(tmp_path, 'X')['cluster']['id']
    assert first == 's001'
    second = hub.view(tmp_path, 'X', skip=[first])['cluster']['id']
    assert second == 's002'
    # everything put off: starts over, but not on the cluster just put off
    assert hub.view(tmp_path, 'X', skip=['s001', 's002'])['cluster']['id'] == 's001'
    assert hub.view(tmp_path, 'X', skip=['s002', 's001'])['cluster']['id'] == 's002'
    assert {p.name: p.read_bytes() for p in d.glob('*.*')} == files
    assert hub.view(tmp_path, 'X', skip=[first])['left'] == 2  # still unlabelled


def test_later_over_http(tmp_path):
    (tmp_path / 'labels').mkdir()
    d = make_class(tmp_path / 'labels')
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        v = json.load(urllib.request.urlopen(base + '/api/label/next?cls=X&skip=s001'))
        assert v['cluster']['id'] == 's002'
        assert not (d / 'labels.csv').exists() and not (d / 'hub_undo.json').exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_static_files_are_versioned_and_not_cached(tmp_path):
    (tmp_path / 'labels').mkdir()
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        r = urllib.request.urlopen(base + '/')
        page = r.read().decode()
        v = json.load(urllib.request.urlopen(base + '/api/version'))['v']
        assert '__V__' not in page and f'/app.js?v={v}' in page and f'/style.css?v={v}' in page and f'/det.js?v={v}' in page
        assert v == hub.static_version()
        for path in ('/', f'/app.js?v={v}', f'/style.css?v={v}', '/api/version'):
            assert urllib.request.urlopen(base + path).headers['Cache-Control'] == 'no-store'
    finally:
        srv.shutdown()
        srv.server_close()


def test_flow_page_markers():
    """Browser-only page code: only the contract is checked. The early "is this <ID>?" question and the final "who is
    this?" step are gone; auto-new, the merge tab and the stale-page banner are there."""
    js = (ROOT / 'tools/review_hub/app.js').read_text()
    for s in ('autoNew', 'undoAuto', 'Ai trong số này là CÙNG MỘT NGƯỜI với', 'merge_group', 'mToggle', '/api/label/merge', '/api/version'):
        assert s in js, s
    for s in ('Đây là ai?', 'Đây có phải', 'Chính là người này', 'sampleStrip', 'idqNo'):
        assert s not in js, s
    html = (ROOT / 'tools/review_hub/index.html').read_text()
    assert 'id="stale"' in html and html.count('?v=__V__') == 3 and 'id="subMerge"' in html and 'id="lmerge"' in html
    assert html.count('<li>') == 4  # the help text: 4 short lines


def make_suggest_class(root, with_npz=True):
    """4 labelled people A..D (A has 4 tracks over 3 sessions) and one unlabelled cluster of 2 tracks near B."""
    import numpy as np
    d = root / 'X'
    (d / 'crops').mkdir(parents=True)
    tracks = [('s1', 1, 'c001'), ('s2', 2, 'c001'), ('s3', 3, 'c001'), ('s1', 4, 'c001'), ('s1', 5, 'c002'), ('s1', 6, 'c002'),
              ('s1', 7, 'c003'), ('s1', 8, 'c004'), ('s1', 9, 'c005'), ('s2', 10, 'c005')]
    rows = ['log_dir,camera,track_id,n_faces,width,cluster']
    lab = ['log_dir,camera,track_id,cluster,identity,status']
    ident = {'c001': 'X01', 'c002': 'X02', 'c003': 'X03', 'c004': 'X04'}
    for ld, tid, c in tracks:
        rows.append(f'{ld},CAM_1,{tid},20,50.0,{c}')
        (d / 'crops' / f'{ld}__CAM_1__{tid}__0.jpg').write_bytes(b'x')
        if c in ident:
            lab.append(f's{ld},CAM_1,{tid},s{c[1:]},{ident[c]},'.replace('ss', 's'))
    (d / 'clusters.csv').write_text('\n'.join(rows) + '\n')
    (d / 'labels.csv').write_text('\n'.join(lab) + '\n')
    if with_npz:
        base = {'c001': [1, 0, 0, 0], 'c002': [0, 1, 0, 0], 'c003': [0, 0, 1, 0], 'c004': [0, 0, 0, 1], 'c005': [0.1, 0.9, 0.3, 0]}
        e = np.array([base[c] for _, _, c in tracks], dtype=np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        np.savez(d / 'track_emb.npz', log_dir=np.array([t[0] for t in tracks]), camera=np.array(['CAM_1'] * len(tracks)),
                 track_id=np.array([t[1] for t in tracks], dtype=np.int64), emb=e)
    return d


def test_suggest_ranking_crops_and_refresh(tmp_path):
    make_suggest_class(tmp_path)
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == 's005'
    sg = v['suggest']
    assert [s['id'] for s in sg] == ['X02', 'X03', 'X01']  # B first, then by cosine; only 3 of the 4 IDs
    assert sg[0]['score'] > sg[1]['score'] >= sg[2]['score'] and 0.9 < sg[0]['score'] <= 1
    assert sg[0]['tracks'] == 2
    # X01 crops: 4 tracks from sessions s1,s2,s3,s1 -> one per session first, then the second s1 track
    x01 = next(s for s in sg if s['id'] == 'X01')
    sessions = [c.split('/')[-1].split('__')[0] for c in x01['crops']]
    assert sessions[:3] == ['s1', 's2', 's3'] and len(sessions) == 4
    assert all(c.startswith('labels/X/crops/') for s in sg for c in s['crops'])
    # a labelled cluster never suggests itself: X04 has only this cluster's tracks, so it is left out
    assert 'X04' not in [s['id'] for s in hub.view(tmp_path, 'X', 's004')['suggest']]
    # after a save the identity means are rebuilt: the person just created is offered
    assert 'X05' not in [s['id'] for s in hub.view(tmp_path, 'X', 's001')['suggest']]
    assert hub.act(tmp_path, 'X', 'new', 's005')['identity'] == 'X05'
    sg = hub.view(tmp_path, 'X', 's001')['suggest']
    assert [s['id'] for s in sg][:2] == ['X05', 'X02'] and 'X01' not in [s['id'] for s in sg]
    assert hub.back(tmp_path, 'X') == 's005'
    assert 'X05' not in [s['id'] for s in hub.view(tmp_path, 'X', 's001')['suggest']]


def test_suggest_missing_or_broken_npz_and_no_labels(tmp_path):
    d = make_suggest_class(tmp_path, with_npz=False)
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == 's005' and v['suggest'] == []
    (d / 'track_emb.npz').write_bytes(b'not an npz')
    assert hub.view(tmp_path, 'X')['suggest'] == []
    # nobody labelled yet: nothing to suggest
    (tmp_path / 'b').mkdir()
    d2 = make_suggest_class(tmp_path / 'b')
    (d2 / 'labels.csv').write_text('log_dir,camera,track_id,cluster,identity,status\n')
    assert hub.view(tmp_path / 'b', 'X')['suggest'] == []


def test_small_clusters_skipped_but_split_rows_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, 'MIN_TRACKS', 3)
    make_class(tmp_path)  # s001 has 3 tracks (s1,s1,s2); s002 and s003 have 1
    v = hub.view(tmp_path, 'X')
    assert (v['left'], v['small'], v['done'], v['total']) == (1, 2, 0, 3)
    assert v['cluster']['id'] == 's001'
    # row "no": the s2 row leaves as a new cluster; both parts are asked although smaller than 3
    r = hub.act(tmp_path, 'X', 'split', 's001', tracks=[['s2', 'CAM_1', '3']])
    v = hub.view(tmp_path, 'X')
    assert (v['left'], v['small']) == (2, 2) and v['cluster']['id'] == 's001'
    assert hub.view(tmp_path, 'X', skip=['s001'])['cluster']['id'] == r['new_cluster']
    # row "unsure": split, then mark the new cluster unsure; it is done and no longer asked
    hub.act(tmp_path, 'X', 'skip', r['new_cluster'])
    v = hub.view(tmp_path, 'X')
    assert (v['left'], v['small'], v['done']) == (1, 2, 1)
    # undo twice restores the original cluster, which is again a plain 3-track cluster
    assert hub.back(tmp_path, 'X') == r['new_cluster']
    assert hub.back(tmp_path, 'X') == 's001'
    v = hub.view(tmp_path, 'X')
    assert (v['left'], v['small'], v['done']) == (1, 2, 0)
    assert [t['track_id'] for t in v['cluster']['tracks']] == [1, 2, 3]


def test_yes_no_flow_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, 'MIN_TRACKS', 3)
    make_suggest_class(tmp_path)  # X01 (3 sessions), X02, X03, X04 labelled; s005 = 2 tracks, s001..s004 labelled
    d = tmp_path / 'X'
    (d / 'labels.csv').write_text('log_dir,camera,track_id,cluster,identity,status\n')  # nobody labelled
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == 's001' and v['left'] == 1 and v['small'] == 4  # only the 4-track cluster is asked
    # the s3 row answers "no": split; the s2 row answers "unsure": split + skip; the rest is the same person
    r3 = hub.act(tmp_path, 'X', 'split', 's001', tracks=[['s3', 'CAM_1', '3']])
    r2 = hub.act(tmp_path, 'X', 'split', 's001', tracks=[['s2', 'CAM_1', '2']])
    hub.act(tmp_path, 'X', 'skip', r2['new_cluster'])
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == 's001' and sorted(t['track_id'] for t in v['cluster']['tracks']) == [1, 4]
    assert v['suggest'] == []  # nobody labelled yet: the page shows no suggestion block
    assert hub.act(tmp_path, 'X', 'new', 's001')['identity'] == 'X01'
    # the "no" row is asked next, and its suggestions now offer X01 (cosine of unit vectors, same direction)
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == r3['new_cluster'] and [s['id'] for s in v['suggest']] == ['X01']
    assert hub.act(tmp_path, 'X', 'same', r3['new_cluster'], 'X01')['ok']
    st = {t['track_id']: (t['identity'], t['status']) for t in hub.OLD.load_state(tmp_path, 'X')}
    assert st[1] == st[3] == st[4] == ('X01', '') and st[2] == ('', 'unsure')
    assert (d / 'labels.csv').read_text().splitlines()[0] == 'log_dir,camera,track_id,cluster,identity,status'


def _flags(tmp_path):
    return {(t['track_id']): (t['cluster'], t['identity'], t['status']) for t in hub.OLD.load_state(tmp_path, 'X')}


def test_view_order_pos_and_done_flag(tmp_path):
    make_suggest_class(tmp_path)
    v = hub.view(tmp_path, 'X')
    assert v['order'] == ['s001', 's002', 's005', 's003', 's004']  # biggest first, then id: all clusters
    assert v['queue'] == ['s005'] and (v['pos'], v['cluster']['id'], v['cluster']['done']) == (3, 's005', False)
    w = hub.view(tmp_path, 'X', 's001')  # a labelled cluster opened directly: shown, flagged done
    assert (w['pos'], w['cluster']['done']) == (1, True)
    hub.act(tmp_path, 'X', 'new', 's005')
    assert hub.view(tmp_path, 'X')['cluster'] is None and hub.view(tmp_path, 'X')['pos'] == 0


def test_picker_sorted_by_cosine_and_session_rows(tmp_path):
    make_suggest_class(tmp_path)
    v = hub.view(tmp_path, 'X')  # cluster s005 is near X02, then X03, X01, X04
    assert [p['id'] for p in v['ids']] == ['X02', 'X03', 'X01', 'X04']
    sc = [p['score'] for p in v['ids']]
    assert sc == sorted(sc, reverse=True) and all(isinstance(s, float) for s in sc)
    assert v['ids'][0]['score'] >= 0.75 > v['ids'][1]['score']  # only X02 is "rất giống": the early question
    top = v['suggest'][0]
    assert top['id'] == 'X02' and top['score'] == v['ids'][0]['score']
    assert [s['log_dir'] for s in top['sessions']] == ['s1']
    x01 = next(s for s in v['suggest'] if s['id'] == 'X01')  # one list of crops per session, up to 4 each
    assert [s['log_dir'] for s in x01['sessions']] == ['s1', 's2', 's3'] and [len(s['crops']) for s in x01['sessions']] == [2, 1, 1]


def test_picker_without_vectors_keeps_id_order(tmp_path):
    make_suggest_class(tmp_path, with_npz=False)
    ids = hub.view(tmp_path, 'X')['ids']
    assert [p['id'] for p in ids] == ['X01', 'X02', 'X03', 'X04'] and all(p['score'] is None for p in ids)


def test_cluster_unlabel_and_undo(tmp_path):
    make_suggest_class(tmp_path)
    assert hub.act(tmp_path, 'X', 'unlabel', 's001')['ok']
    assert {k: v[1:] for k, v in _flags(tmp_path).items() if k in (1, 2, 3, 4)} == {k: ('', '') for k in (1, 2, 3, 4)}
    v = hub.view(tmp_path, 'X')
    assert 's001' in v['queue'] and v['cluster']['id'] == 's001' and not v['cluster']['done']  # asked again
    assert hub.back(tmp_path, 'X') == 's001'
    assert _flags(tmp_path)[1] == ('s001', 'X01', '')


def test_person_unlabel_track_and_session(tmp_path):
    make_suggest_class(tmp_path)
    r = hub.act_person(tmp_path, 'X', 'unlabel', 'X01', tracks=[['s2', 'CAM_1', 2]])  # one track of a 4-track cluster
    new = r['new_clusters'][0]
    f = _flags(tmp_path)
    assert f[2] == (new, '', '') and f[1] == ('s001', 'X01', '') and f[3][1] == 'X01'  # the others keep their ID
    v = hub.view(tmp_path, 'X', new)
    assert v['cluster']['id'] == new and not v['cluster']['done'] and new in v['queue']  # asked again, alone
    # a whole session row (s1 has tracks 1 and 4) -> one new cluster, ID X01 keeps the s3 track only
    r = hub.act_person(tmp_path, 'X', 'unlabel', 'X01', tracks=[['s1', 'CAM_1', 1], ['s1', 'CAM_1', 4]])
    f = _flags(tmp_path)
    assert f[1][0] == f[4][0] == r['new_clusters'][0] and f[1][1:] == f[4][1:] == ('', '') and f[3] == ('s001', 'X01', '')
    with pytest.raises(ValueError):  # a track that is not (or no longer) of this ID
        hub.act_person(tmp_path, 'X', 'unlabel', 'X01', tracks=[['s1', 'CAM_1', 1]])
    with pytest.raises(ValueError):
        hub.act_person(tmp_path, 'X', 'unlabel', 'X01', tracks=[])
    # whole cluster of one ID (X03 = s003): keeps its cluster id, only the labels go
    assert 'new_clusters' not in hub.act_person(tmp_path, 'X', 'unlabel', 'X03', tracks=[['s1', 'CAM_1', 7]])
    assert _flags(tmp_path)[7] == ('s003', '', '')
    # three undo steps restore everything
    for _ in range(3):
        hub.back(tmp_path, 'X')
    f = _flags(tmp_path)
    assert [f[i] for i in (1, 2, 3, 4, 7)] == [('s001', 'X01', '')] * 4 + [('s003', 'X03', '')]


def test_person_merge_unsure_undo_and_listing(tmp_path):
    d = make_suggest_class(tmp_path)
    before = _flags(tmp_path)
    p = hub.person(tmp_path, 'X', 'X01')
    assert [t['track_id'] for t in p['tracks']] == [1, 2, 3, 4]
    assert [i['id'] for i in p['ids']] == ['X02', 'X03', 'X04']  # merge picker: the other IDs only, tied scores by ID
    with pytest.raises(ValueError):
        hub.act_person(tmp_path, 'X', 'merge', 'X01', target='X01')
    with pytest.raises(ValueError):
        hub.act_person(tmp_path, 'X', 'merge', 'X01', target='X99')
    hub.act_person(tmp_path, 'X', 'merge', 'X03', target='X02')
    f = _flags(tmp_path)
    assert f[7][1] == 'X02' and f[5][1] == 'X02'
    a = hub.assigned(tmp_path, 'X')
    assert [(q['id'], q['tracks']) for q in a['people']] == [('X01', 4), ('X02', 3), ('X04', 1)]
    assert a['people'][0]['sessions'] == ['s1', 's2', 's3'] and a['people'][0]['crop'].startswith('labels/X/crops/')
    hub.act_person(tmp_path, 'X', 'unsure', 'X04')
    a = hub.assigned(tmp_path, 'X')
    assert [q['id'] for q in a['people']] == ['X01', 'X02'] and a['flagged'][0]['status'] == 'unsure' and a['flagged'][0]['cluster'] == 's004'
    assert hub.person(tmp_path, 'X', 'X04')['tracks'] == []
    hub.back(tmp_path, 'X')
    hub.back(tmp_path, 'X')
    after = _flags(tmp_path)
    assert {k: after[k] for k in range(1, 9)} == {k: before[k] for k in range(1, 9)}  # undo restores every labelled track


def test_person_ops_over_http(tmp_path):
    (tmp_path / 'labels').mkdir()
    make_suggest_class(tmp_path / 'labels')
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        a = json.load(urllib.request.urlopen(base + '/api/label/assigned?cls=X'))
        assert len(a['people']) == 4
        p = json.load(urllib.request.urlopen(base + '/api/label/person?cls=X&id=X02'))
        assert p['id'] == 'X02' and len(p['tracks']) == 2 and 'X02' not in [i['id'] for i in p['ids']]
        req = urllib.request.Request(base + '/api/label/person', json.dumps({'cls': 'X', 'op': 'unsure', 'identity': 'X02'}).encode(),
                                     {'Content-Type': 'application/json'}, method='POST')
        assert json.load(urllib.request.urlopen(req))['ok']
        req = urllib.request.Request(base + '/api/label/person', json.dumps({'cls': 'X', 'op': 'merge', 'identity': 'X02', 'target': 'X01'}).encode(),
                                     {'Content-Type': 'application/json'}, method='POST')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + '/api/label/person?cls=NOPE&id=X02')
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def det(tmp_path):
    dl = tmp_path / 'dl'
    (dl / 'det_annot' / 'frames').mkdir(parents=True)
    for f in ('f000', 'f001'):
        (dl / 'det_annot' / 'frames' / f'{f}.jpg').write_bytes(b'\xff\xd8x')
    (dl / 'det_annot' / 'frames.csv').write_text('frame_id,video,time_sec,camera,session,tod,width,height,note\n'
                                                 'f000,v,1,C,s,m,1920,1080,\nf001,v,2,C,s,m,1920,1080,\n')
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(dl))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield dl, f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()
    srv.server_close()


def _put(url, obj):
    req = urllib.request.Request(url, json.dumps(obj).encode(), {'Content-Type': 'application/json'}, method='PUT')
    return json.load(urllib.request.urlopen(req))


def test_det_tab_roundtrip_and_det_eval(det):
    dl, base = det
    assert json.load(urllib.request.urlopen(base + '/api/det/frames')) == ['f000', 'f001']
    assert urllib.request.urlopen(base + '/det/frames/f000.jpg').read().startswith(b'\xff\xd8')
    lab = {'width': 1920, 'height': 1080, 'reviewed': True,
           'boxes': [{'x1': 10, 'y1': 20, 'x2': 60, 'y2': 90, 'uncertain': True}]}
    assert _put(base + '/api/det/label?annotator=A&frame=f001', lab)['ok']
    got = json.load(urllib.request.urlopen(base + '/api/det/label?annotator=A&frame=f001'))
    assert got['reviewed'] and got['boxes'][0]['uncertain'] and not got['boxes'][0]['profile']
    assert json.load(urllib.request.urlopen(base + '/api/det/progress?annotator=A')) == {'reviewed': ['f001']}
    assert json.load(urllib.request.urlopen(base + '/api/det/label?annotator=A&frame=f000'))['boxes'] == []
    # same file the old tool writes, readable by analysis/det_eval
    assert (dl / 'det_annot/labels/A/f001.json').is_file() and not list((dl / 'det_annot/labels/A').glob('*.tmp'))
    import sys
    sys.path.insert(0, str(ROOT))
    from analysis.det_eval import load_labels
    gt, frames = load_labels(dl / 'det_annot/labels', 'A', dl / 'det_annot/frames.csv')
    assert len(gt) == 1 and bool(gt.ignore.iloc[0])


def test_det_tab_rejects_bad_input(det):
    dl, base = det
    ok = {'width': 10, 'height': 10, 'boxes': []}
    for q in ('annotator=../x&frame=f000', 'annotator=A&frame=f999', 'annotator=A&frame=..%2Fx', 'annotator=&frame=f000'):
        with pytest.raises(urllib.error.HTTPError) as e:
            _put(base + '/api/det/label?' + q, ok)
        assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError):
        _put(base + '/api/det/label?annotator=A&frame=f000', {**ok, 'boxes': [{'x1': 5, 'y1': 5, 'x2': 5, 'y2': 9}]})
    for u in ('/det/frames/f999.jpg', '/det/frames/..%2Fframes.csv', '/det/frames.csv'):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + u)
        assert e.value.code == 404
    assert not (dl / 'det_annot/labels').exists()


def test_det_assisted_prefill_suggestions_origin_and_anchoring(det):
    dl, base = det
    d = dl / 'det_annot'
    (d / 'prefill').mkdir()
    (d / 'ai_review').mkdir()
    box = lambda i, x: {'id': i, 'x1': x, 'y1': 10, 'x2': x + 40, 'y2': 60, 'score': 0.8, 'source': 'scrfd'}
    (d / 'prefill/f001.json').write_text(json.dumps({'boxes': [box('p1', 10), box('p2', 100), box('p3', 200)]}))
    (d / 'ai_review/f001.json').write_text(json.dumps({'false': [3], 'flags': {'2': ['occluded']}, 'verdict': 'check',
        'missed': [{'box': [300, 10, 340, 60], 'note': 'a'}, {'box': [400, 10, 440, 60], 'note': 'b'}]}))
    (d / 'ai_review/f000.json').write_text(json.dumps({'verdict': 'ok'}))
    get = lambda u: json.load(urllib.request.urlopen(base + u))
    # check frames first for the assisted annotator only; frame list of the blind mode unchanged
    assert get('/api/det/assist?annotator=U1_assisted') == {'assisted': True, 'ids': ['f001', 'f000'], 'check': ['f001']}
    assert get('/api/det/assist?annotator=A')['ids'] == ['f000', 'f001']
    assert get('/api/det/label?annotator=A&frame=f001') == {'frame_id': 'f001', 'boxes': [], 'reviewed': False}

    lab = get('/api/det/label?annotator=U1_assisted&frame=f001')
    p1, p2, p3 = lab['boxes']
    assert [b['src'] for b in lab['boxes']] == ['p1', 'p2', 'p3'] and p3['ai_false'] and not p1['ai_false']
    assert p2['occluded'] and [m['id'] for m in lab['suggestions']] == ['m1', 'm2'] and lab['verdict'] == 'check'
    assert not (d / 'labels').exists()  # looking saves nothing

    p2.update(x1=115, x2=155)  # moved; p3 deleted; m1 accepted; m2 rejected; one box drawn by the user
    new = {'x1': 500, 'y1': 10, 'x2': 540, 'y2': 60}
    m1 = {'x1': 300, 'y1': 10, 'x2': 340, 'y2': 60, 'src': 'm1'}
    body = {'width': 1920, 'height': 1080, 'reviewed': True, 'boxes': [p1, p2, m1, new], 'rejected': ['m2']}
    assert _put(base + '/api/det/label?annotator=U1_assisted&frame=f001', body)['ok']
    saved = json.loads((d / 'labels/U1_assisted/f001.json').read_text())
    assert [b['origin'] for b in saved['boxes']] == ['prefill_kept', 'prefill_moved', 'ai_accepted', 'user_added']
    assert saved['rejected'] == ['m2'] and 'ai_false' not in saved['boxes'][0]
    again = get('/api/det/label?annotator=U1_assisted&frame=f001')
    assert len(again['boxes']) == 4 and again['suggestions'] == []

    from analysis.det_eval import anchoring_report, load_labels
    r = anchoring_report(d, 'U1_assisted').iloc[0]
    assert (r.added, r.deleted, r.moved, r.unchanged) == (1, 1, 1, 1)
    assert (r.ai_false, r.ai_false_deleted, r.ai_missed_accepted, r.ai_missed_rejected) == (1, 1, 1, 1)
    assert len(load_labels(d / 'labels', 'U1_assisted')[0]) == 4


# ---- auto-new after the last row (the page sends the existing actions) ----
def _unlabelled_suggest_class(tmp_path):
    make_suggest_class(tmp_path)
    (tmp_path / 'X' / 'labels.csv').write_text('log_dir,camera,track_id,cluster,identity,status\n')


def test_auto_new_after_last_row_and_undo(tmp_path):
    _unlabelled_suggest_class(tmp_path)
    assert hub.view(tmp_path, 'X')['cluster']['id'] == 's001'  # 4 tracks over s1, s2, s3: biggest first
    # reference row s1 "Có", row s2 "Có" (page only), row s3 "Không": split; nothing left to ask -> new for the rest
    r = hub.act(tmp_path, 'X', 'split', 's001', tracks=[['s3', 'CAM_1', '3']])
    assert hub.act(tmp_path, 'X', 'new', 's001')['identity'] == 'X01'
    f = _flags(tmp_path)
    assert f[1][1] == f[2][1] == f[4][1] == 'X01' and f[3] == (r['new_cluster'], '', '')
    v = hub.view(tmp_path, 'X')  # the page moves on: the next biggest unlabelled cluster
    assert v['cluster']['id'] == 's002' and v['cluster']['id'] != 's001'
    # Z right after: undoes the assignment (action "new"), a second Z the split, which brings the last row back
    assert hub._back(tmp_path, 'X') == ('s001', 'new')
    assert _flags(tmp_path)[1] == ('s001', '', '') and sorted(t['track_id'] for t in hub.view(tmp_path, 'X')['cluster']['tracks']) == [1, 2, 4]
    assert hub._back(tmp_path, 'X') == ('s001', 'split')
    assert sorted(t['track_id'] for t in hub.view(tmp_path, 'X')['cluster']['tracks']) == [1, 2, 3, 4]
    assert hub._back(tmp_path, 'X') == (None, None)


def test_auto_new_single_session_cluster(tmp_path):
    _unlabelled_suggest_class(tmp_path)
    hub.act(tmp_path, 'X', 'new', 's001')
    v = hub.view(tmp_path, 'X')
    assert v['cluster']['id'] == 's002' and {t['log_dir'] for t in v['cluster']['tracks']} == {'s1'}  # one session
    assert hub.act(tmp_path, 'X', 'new', 's002')['identity'] == 'X02'  # right after the reference row
    f = _flags(tmp_path)
    assert f[5][1] == f[6][1] == 'X02' and hub.view(tmp_path, 'X')['cluster']['id'] != 's002'


# ---- merge review ("Gộp người") ----
def make_merge_class(root, spec, cls='X'):
    """spec: [(log_dir, camera, track_id, identity, vector)], every identity its own cluster; writes clusters.csv,
    labels.csv, track_emb.npz and crops. Returns the class folder."""
    import numpy as np
    d = root / cls
    (d / 'crops').mkdir(parents=True)
    ids = sorted({s[3] for s in spec})
    rows, lab = ['log_dir,camera,track_id,n_faces,width,cluster'], ['log_dir,camera,track_id,cluster,identity,status']
    for ld, cam, tid, ident, _ in spec:
        c = f'c{ids.index(ident) + 1:03d}'
        rows.append(f'{ld},{cam},{tid},{20 + tid},50.0,{c}')
        lab.append(f'{ld},{cam},{tid},s{c[1:]},{ident},')
        (d / 'crops' / f'{ld}__{cam}__{tid}__0.jpg').write_bytes(b'x')
    (d / 'clusters.csv').write_text('\n'.join(rows) + '\n')
    (d / 'labels.csv').write_text('\n'.join(lab) + '\n')
    e = np.array([s[4] for s in spec], dtype=np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    np.savez(d / 'track_emb.npz', log_dir=np.array([s[0] for s in spec]), camera=np.array([s[1] for s in spec]),
             track_id=np.array([s[2] for s in spec], dtype=np.int64), emb=e)
    return d


VA, VB, VC, VD = [1, 0, 0, 0], [0.9, 0.4359, 0, 0], [0.6, 0, 0.8, 0], [0, 0, 0, 1]  # cos: AB .90, AC .60, BC .54, D alone
BASE = [('s1', 'CAM_1', 1, 'X01', VA), ('s2', 'CAM_1', 2, 'X01', VA), ('s3', 'CAM_1', 3, 'X01', VA),
        ('s1', 'CAM_1', 4, 'X02', VB), ('s1', 'CAM_1', 5, 'X03', VC), ('s2', 'CAM_1', 6, 'X03', VC), ('s1', 'CAM_1', 7, 'X04', VD)]


def test_merge_queue_ranking_and_session_rows(tmp_path):
    make_merge_class(tmp_path, BASE)
    m = hub.merge_view(tmp_path, 'X')
    cands = hub.merge_candidates(tmp_path, 'X')
    assert [(p['id_a'], p['id_b']) for p in cands] == [('X01', 'X02'), ('X01', 'X03')]  # BC .54 and D are below 0.55
    assert [round(p['cosine'], 2) for p in cands] == [0.9, 0.6] and not any(p['clash'] for p in cands)
    assert (m['answered'], m['left'], m['n'], m['skipped']) == (0, 2, 2, 0)
    p = m['pair']
    assert (p['id_a'], p['id_b'], p['cosine']) == ('X01', 'X02', 0.9) and (p['keep'], p['drop']) == ('X01', 'X02')  # fewer tracks goes in
    a, b = p['people']
    assert [(s['log_dir'], s['tracks']) for s in a['sessions']] == [('s1', 1), ('s2', 1), ('s3', 1)] and a['tracks'] == 3
    assert [s['log_dir'] for s in b['sessions']] == ['s1'] and a['sessions'][0]['crops'] == ['labels/X/crops/s1__CAM_1__1__0.jpg']
    # "Để sau" skips without saving; when all are put off the queue restarts, not on the last one
    assert hub.merge_view(tmp_path, 'X', ['X01|X02'])['pair']['id_b'] == 'X03'
    assert hub.merge_view(tmp_path, 'X', ['X01|X02', 'X01|X03'])['pair']['id_b'] == 'X02'
    assert not (tmp_path / 'X' / 'merge_answers.csv').exists()
    # up to 4 crops per session, biggest tracks first
    spec = [('s1', 'CAM_1', t, 'X01', VA) for t in range(1, 7)] + [('s1', 'CAM_1', 10, 'X02', VB)]
    make_merge_class(tmp_path / 'b', spec)
    s = hub.merge_view(tmp_path / 'b', 'X')['pair']['people'][0]['sessions'][0]
    assert s['tracks'] == 6 and [c.split('__')[2] for c in s['crops']] == ['6', '5', '4', '3']


def test_merge_answers_persist_and_exclude(tmp_path):
    d = make_merge_class(tmp_path, BASE)
    hub.merge_answer(tmp_path, 'X', 'X02', 'X01', 'no')  # given in the other order: stored sorted, still the same pair
    rows = (d / 'merge_answers.csv').read_text().splitlines()
    assert rows[0] == 'id_a,id_b,answer,cosine,time' and rows[1].startswith('X01,X02,no,0.9')
    assert not list(d.glob('*.tmp'))
    m = hub.merge_view(tmp_path, 'X')  # a fresh read of the file: the pair is not asked again
    assert (m['answered'], m['left'], m['n']) == (1, 1, 2) and m['pair']['id_b'] == 'X03'
    hub.merge_answer(tmp_path, 'X', 'X01', 'X03', 'unsure')
    m = hub.merge_view(tmp_path, 'X')
    assert m['pair'] is None and (m['answered'], m['left'], m['n']) == (2, 0, 2)
    assert [r.split(',')[2] for r in (d / 'merge_answers.csv').read_text().splitlines()[1:]] == ['no', 'unsure']
    for bad in (('X01', 'X01', 'no'), ('X01', 'X99', 'no'), ('X01', 'X02', 'maybe')):
        with pytest.raises(ValueError):
            hub.merge_answer(tmp_path, 'X', *bad)
    # Z on a "no" / "unsure" answer removes it: the pair is asked again
    assert hub._back(tmp_path, 'X')[1] == 'pair_unsure'
    assert hub.merge_view(tmp_path, 'X')['pair']['id_b'] == 'X03'
    assert hub._back(tmp_path, 'X')[1] == 'pair_no'
    m = hub.merge_view(tmp_path, 'X')
    assert m['answered'] == 0 and m['pair']['id_b'] == 'X02' and not (d / 'merge_answers.csv').read_text().splitlines()[1:]


def test_merge_yes_reranks_and_undo(tmp_path):
    d = make_merge_class(tmp_path, BASE)
    before = (d / 'labels.csv').read_text()
    r = hub.merge_answer(tmp_path, 'X', 'X03', 'X01', 'yes')  # X03 (2 tracks) goes into X01 (3 tracks)
    assert (r['drop'], r['keep']) == ('X03', 'X01')
    f = _flags(tmp_path)
    assert f[5][1] == f[6][1] == 'X01' and f[4][1] == 'X02'
    assert (d / 'merge_answers.csv').read_text().splitlines()[1].startswith('X01,X03,yes,0.6')
    m = hub.merge_view(tmp_path, 'X')  # X01 now has the mean of 5 tracks: its pair with X02 is recomputed, no pair with X03
    p = m['pair']
    assert (p['id_a'], p['id_b'], p['tracks_a']) == ('X01', 'X02', 5) and m['left'] == 1
    assert 0.83 < p['cosine'] < 0.85 and p['cosine'] < 0.9  # (3 A + 2 C) / norm, dot B = 0.841
    # Z: labels are back, the answer is gone, the pair is asked again with the old mean
    assert hub.back(tmp_path, 'X')
    assert (d / 'labels.csv').read_text() == before or {k: v[1] for k, v in _flags(tmp_path).items()} == {k: s[3] for k, s in ((s[2], s) for s in BASE)}
    assert 'X01,X03' not in (d / 'merge_answers.csv').read_text()
    m = hub.merge_view(tmp_path, 'X')
    assert m['answered'] == 0 and [q['cosine'] for q in hub.merge_candidates(tmp_path, 'X')] == pytest.approx([0.9, 0.6], abs=0.01)
    # a merge never resurrects an answered pair: the kept ID's earlier answer about another person stays
    hub.merge_answer(tmp_path, 'X', 'X01', 'X02', 'no')
    hub.merge_answer(tmp_path, 'X', 'X01', 'X03', 'yes')
    assert hub.merge_view(tmp_path, 'X')['pair'] is None


def test_merge_same_clip_clash_goes_last(tmp_path):
    spec = [('s1', 'CAM_1', 1, 'X01', VA), ('s1', 'CAM_2', 2, 'X02', VB), ('s2', 'CAM_1', 3, 'X03', VC)]
    make_merge_class(tmp_path / 'labels', spec)
    logs = tmp_path / 'logs'
    (logs / 's1').mkdir(parents=True)

    def write_logs(cam_of_2, frames_2):
        rows = ['camera,frame,time_sec,track_id,x1'] + [f'CAM_1,{f},0.2,1,0' for f in range(1, 11)]
        rows += [f'{cam_of_2},{f},0.2,2,0' for f in frames_2]
        (logs / 's1' / 'CAM_1.csv').write_text('\n'.join(r for r in rows if r.startswith('CAM_1')) + '\n')
        (logs / 's1' / 'CAM_2.csv').write_text('camera,frame,time_sec,track_id,x1\n' + '\n'.join(r for r in rows if r.startswith('CAM_2')) + '\n')
    write_logs('CAM_2', range(1, 11))  # another camera, same frames: one person can be on two cameras, no clash
    assert [(p['id_b'], p['clash']) for p in hub.merge_candidates(tmp_path / 'labels', 'X', logs=logs)] == [('X02', False), ('X03', False)]
    # same camera: the same labels with track 2 on CAM_1; the two tracks share 10 frames
    make_merge_class(tmp_path / 'l2', [('s1', 'CAM_1', 1, 'X01', VA), ('s1', 'CAM_1', 2, 'X02', VB), ('s2', 'CAM_1', 3, 'X03', VC)])
    (logs / 's1' / 'CAM_1.csv').write_text('camera,frame,time_sec,track_id,x1\n' + ''.join(f'CAM_1,{f},0.2,{t},0\n' for t in (1, 2) for f in range(1, 11)))
    c = hub.merge_candidates(tmp_path / 'l2', 'X', logs=logs)
    assert [(p['id_b'], p['clash'], round(p['cosine'], 2)) for p in c] == [('X03', False, 0.6), ('X02', True, 0.9)]  # clash last
    assert hub.merge_view(tmp_path / 'l2', 'X', logs=logs)['pair']['clash'] is False
    # only 2 shared frames: not a clash (a tracker glitch), no logs at all: no clash
    (logs / 's1' / 'CAM_1.csv').write_text('camera,frame,time_sec,track_id,x1\n' + ''.join(f'CAM_1,{f},0.2,{t},0\n' for t, fs in ((1, range(1, 11)), (2, (9, 10))) for f in fs))
    assert not any(p['clash'] for p in hub.merge_candidates(tmp_path / 'l2', 'X', logs=logs))
    assert not any(p['clash'] for p in hub.merge_candidates(tmp_path / 'l2', 'X'))


def test_merge_over_http_and_without_vectors(tmp_path):
    (tmp_path / 'labels').mkdir()
    make_merge_class(tmp_path / 'labels', BASE)
    make_suggest_class(tmp_path / 'labels' / 'nope', with_npz=False)  # class X inside "nope": not a class, ignored
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'

    def post(path, obj):
        req = urllib.request.Request(base + path, json.dumps(obj).encode(), {'Content-Type': 'application/json'}, method='POST')
        return json.load(urllib.request.urlopen(req))
    try:
        m = json.load(urllib.request.urlopen(base + '/api/label/merge?cls=X'))
        assert m['pair']['id_a'] == 'X01' and m['n'] == 2
        m = json.load(urllib.request.urlopen(base + '/api/label/merge?cls=X&skip=X01%7CX02'))
        assert m['pair']['id_b'] == 'X03' and m['skipped'] == 1
        assert post('/api/label/merge', {'cls': 'X', 'a': 'X01', 'b': 'X02', 'answer': 'no'})['ok']
        assert json.load(urllib.request.urlopen(base + '/api/label/merge?cls=X'))['answered'] == 1
        assert post('/api/label/back', {'cls': 'X'}) == {'ok': True, 'cluster': 'X01|X02', 'action': 'pair_no'}
        for bad in ({'cls': 'X', 'a': 'X01', 'b': 'X02', 'answer': 'x'}, {'cls': 'NOPE', 'a': 'X01', 'b': 'X02', 'answer': 'no'}):
            with pytest.raises(urllib.error.HTTPError) as e:
                post('/api/label/merge', bad)
            assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + '/api/label/merge?cls=NOPE')
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
    d = make_suggest_class(tmp_path / 'c', with_npz=False)  # no npz: no candidates, never an error
    assert hub.merge_view(tmp_path / 'c', 'X') == {'answered': 0, 'left': 0, 'n': 0, 'skipped': 0, 'pair': None}


# ---------- class confirmation tab ----------
CAMS = [['S1', 'CAM_1'], ['S2', 'CAM_2']]
X = ['2025-07-10_morning', '2025-07-15_morning', '2025-07-17_morning']
OTHER = '2025-07-17_evening'
W = ['2025-07-11_morning', '2025-07-18_morning', '2025-07-25_morning']


@pytest.fixture
def cls_dl(tmp_path):
    out = tmp_path / 'preview' / 'classes'
    out.mkdir(parents=True)
    (tmp_path / 'labels').mkdir()
    (tmp_path / 'results' / 'recurrence').mkdir(parents=True)
    (out / 'f_30.jpg').write_bytes(b'\xff\xd8x')
    sessions = X + W + ['2025-07-10_afternoon', '2025-07-17_afternoon', '2025-07-11_afternoon', '2025-07-16_afternoon',
                    hub.CLASS1, OTHER]
    (out / 'frames.json').write_text(json.dumps(
        {'cameras': CAMS, 'sessions': {s: {'S2': {'30': 'f_30.jpg', 'guessed': False}} for s in sessions}}))
    (tmp_path / 'results' / 'recurrence' / 'recurrence_assignment.csv').write_text(
        'session,n_good_tracks,X,Y,Z,class_1,assigned,reason\n'
        f'{X[1]},1,0.84,0.16,0.08,0.05,X,r\n{OTHER},1,0.19,0.2,0.33,0.2,,r\n')
    return tmp_path


def test_class_session_grouping(cls_dl):
    v = hub.confirm_view(cls_dl)
    assert v['cameras'] == ['CAM_1', 'CAM_2']
    assert [i['item'] for i in v['items']] == ['X', 'Y', 'Z', 'W', OTHER]  # class_1 is a reference, not asked
    x = v['items'][0]
    assert [(r['session'], r['role'], r['rec']) for r in x['rows']] == [(X[0], 'enroll', None), (X[1], 'test', 0.84),
                                                                     (X[2], 'test', None)]
    assert x['rows'][0]['cams'][0] is None and x['rows'][0]['cams'][1]['30'] == 'f_30.jpg'  # fixed columns
    assert [(r['session'], r['role']) for r in v['items'][3]['rows']] == [(W[0], 'enroll'), (W[1], 'test'), (W[2], 'test')]
    o = v['items'][4]
    assert o['best'] == 'Z' and [r['session'] for r in o['rows']] == ['2025-07-11_afternoon', OTHER]
    assert len(o['others']) == 4 and o['others'][-1]['session'] == hub.CLASS1


def test_class_answers_save_and_overwrite(cls_dl):
    hub.save_confirm(cls_dl, 'X', 'no', [X[2]], 'khác, "phòng"')
    hub.save_confirm(cls_dl, OTHER, 'class_1')
    hub.save_confirm(cls_dl, 'X', 'yes', [], '')
    rows = hub.load_confirm(cls_dl / 'labels')
    assert list(rows) == ['X', OTHER] and rows['X']['answer'] == 'yes' and rows['X']['sessions_excluded'] == ''
    hub.save_confirm(cls_dl, 'X', 'no', [X[2], X[1]], 'ghi, chú')
    x = hub.confirm_view(cls_dl)['items'][0]
    assert (x['answer'], x['excluded'], x['note']) == ('no', [X[1], X[2]], 'ghi, chú')
    head = (cls_dl / 'labels' / 'class_confirm.csv').read_text().splitlines()[0]
    assert head == 'item,answer,sessions_excluded,note,time'
    hub.save_confirm(cls_dl, 'X', '', [], '')
    assert list(hub.load_confirm(cls_dl / 'labels')) == [OTHER]
    for bad in (('nope', 'yes'), ('X', 'Y'), (OTHER, 'yes'), ('X', 'no', [OTHER]), (OTHER, 'X', [OTHER])):
        with pytest.raises(ValueError):
            hub.save_confirm(cls_dl, *bad)


def test_class_frame_path_safety_and_http(cls_dl, tmp_path_factory):
    out = cls_dl / 'preview' / 'classes'
    secret = tmp_path_factory.mktemp('outside') / 's.jpg'
    secret.write_bytes(b'x')
    (out / 'link.jpg').symlink_to(secret)
    (cls_dl / 'preview' / 'secret.jpg').write_bytes(b'x')
    assert hub.safe_frame(cls_dl, 'f_30.jpg')
    for bad in ('../secret.jpg', '..%2fsecret.jpg', 'link.jpg', 'frames.json', 'nope.jpg', '', 'sub/f.jpg', 'f_30.jpg\0',
                str(secret)):
        assert hub.safe_frame(cls_dl, bad) is None, bad
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(cls_dl))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        assert urllib.request.urlopen(base + '/cls/f_30.jpg').read().startswith(b'\xff\xd8')
        for u in ('/cls/link.jpg', '/cls/%2e%2e/secret.jpg', '/cls/..%2fsecret.jpg', '/img/preview/classes/f_30.jpg'):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + u)
            assert e.value.code == 404
        req = urllib.request.Request(base + '/api/classes', json.dumps({'item': 'Y', 'answer': 'unsure'}).encode(),
                                     {'Content-Type': 'application/json'}, method='POST')
        assert json.load(urllib.request.urlopen(req))['ok']
        assert json.load(urllib.request.urlopen(base + '/api/classes'))['items'][1]['answer'] == 'unsure'
    finally:
        srv.shutdown()
        srv.server_close()


# ---- review fixes: retired numbers, confirm rows, shared undo, atomic steps, file lock, http guard ----
def _files(d, cls='X'):
    return {n: (d / cls / n).read_bytes() for n in ('labels.csv', 'merge_answers.csv', 'hub_undo.json') if (d / cls / n).exists()}


def test_new_id_skips_numbers_merged_away(tmp_path):
    make_class(tmp_path)
    hub._record_answer(tmp_path, 'X', 'X01', 'X07', 'yes', None)  # X07 was merged away: its number stays used
    assert hub.act(tmp_path, 'X', 'new', 's002')['identity'] == 'X08'


def test_save_confirm_keeps_rows_the_page_no_longer_lists(cls_dl):
    hub.save_confirm(cls_dl, 'X', 'yes')
    p = cls_dl / 'labels' / 'class_confirm.csv'
    old = '2025-01-01_morning,no,,old note,2025-01-01 00:00:00'
    p.write_text(p.read_text() + old + '\n')
    hub.save_confirm(cls_dl, 'Y', 'no')
    lines = p.read_text().splitlines()
    assert [l.split(',')[0] for l in lines[1:]] == ['X', 'Y', '2025-01-01_morning'] and lines[-1] == old
    hub.save_confirm(cls_dl, 'X', '')  # clearing a listed item removes only that row
    assert [l.split(',')[0] for l in p.read_text().splitlines()[1:]] == ['Y', '2025-01-01_morning']


def test_back_refuses_a_step_of_another_view(tmp_path):
    d, logs = group_class(tmp_path)
    hub.merge_group_answer(d, 'X', 'X01', ['X02'], logs=logs)
    before = _files(d)
    for kinds in (['new', 'same', 'split'], ['person_merge'], ['proposal'], []):
        with pytest.raises(ValueError, match='Gộp người'):
            hub.back(d, 'X', kinds)
    assert _files(d) == before
    assert hub.back(d, 'X', ['group']) == 'X01' and hub.back(d, 'X', ['group']) is None
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(path, obj):
        req = urllib.request.Request(f'http://127.0.0.1:{srv.server_address[1]}{path}', json.dumps(obj).encode(),
                                     {'Content-Type': 'application/json'})
        return json.load(urllib.request.urlopen(req))
    try:
        post('/api/label/person', {'cls': 'X', 'op': 'unsure', 'identity': 'X02'})
        with pytest.raises(urllib.error.HTTPError) as e:
            post('/api/label/back', {'cls': 'X', 'expect': ['proposal']})
        assert e.value.code == 400 and 'Đã gán' in json.load(e.value)['error']
        assert post('/api/label/back', {'cls': 'X', 'expect': ['person_unsure']})['action'] == 'person_unsure'
    finally:
        srv.shutdown()
        srv.server_close()


def test_every_view_names_the_kinds_it_may_undo():
    js = (ROOT / 'tools/review_hub/app.js').read_text()
    assert js.count("/api/label/back") == 1  # only through sendBack, which always sends "expect"
    for kind in hub.VIEW_OF:
        assert f"'{kind}'" in js, kind


def _fail_second_merge(monkeypatch):
    real, n = hub.act_person, []

    def boom(*a, **k):
        n.append(1)
        if len(n) == 2:
            raise OSError('disk full')
        return real(*a, **k)
    monkeypatch.setattr(hub, 'act_person', boom)


@pytest.mark.parametrize('kind', ['group', 'proposal', 'pair'])
def test_failed_operation_changes_nothing(tmp_path, monkeypatch, kind):
    d, logs = group_class(tmp_path)
    hub.merge_answer(d, 'X', 'X03', 'X04', 'no')  # so answers and undo files already exist
    before = _files(d)
    if kind == 'pair':  # fails after the merge was saved
        monkeypatch.setattr(hub, '_record_answers', lambda *a: (_ for _ in ()).throw(OSError('disk full')))
        op = lambda: hub.merge_answer(d, 'X', 'X01', 'X02', 'yes')
    else:
        _fail_second_merge(monkeypatch)
        op = ((lambda: hub.merge_group_answer(d, 'X', 'X01', ['X02', 'X03'], logs=logs)) if kind == 'group' else
              (lambda: hub.propose_answer(d, 'X', ['X01', 'X02', 'X03'], ['X01', 'X02', 'X03'], logs=logs)))
    with pytest.raises(OSError):
        op()
    assert _files(d) == before


def test_undo_restores_the_answer_rows_it_overwrote(tmp_path):
    d, logs = group_class(tmp_path)
    hub._record_answer(d, 'X', 'X01', 'X02', 'unsure', .5)
    before = (d / 'X' / 'merge_answers.csv').read_bytes()
    hub.propose_answer(d, 'X', ['X01', 'X02', 'X03'], ['X01', 'X02'], logs=logs)
    assert hub.load_merge_answers(d, 'X')[('X01', 'X02')]['answer'] == 'yes'
    hub.back(d, 'X', ['proposal'])
    assert (d / 'X' / 'merge_answers.csv').read_bytes() == before


def test_writers_wait_for_the_class_file_lock(tmp_path):
    make_class(tmp_path)
    with open(tmp_path / 'X' / '.lock', 'a') as f:  # another process (auto_label.py) holds it
        fcntl.flock(f, fcntl.LOCK_EX)
        th = threading.Thread(target=hub.act, args=(tmp_path, 'X', 'new', 's002'))
        th.start()
        th.join(.3)
        assert th.is_alive() and not (tmp_path / 'X' / 'labels.csv').exists()
        fcntl.flock(f, fcntl.LOCK_UN)
    th.join(5)
    assert not th.is_alive() and (tmp_path / 'X' / 'labels.csv').exists()


def test_refuses_foreign_host_and_non_json_writes(dl):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(dl))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    body = json.dumps({'id': 'q', 'answer': 'yes'}).encode()

    def status(method, path, headers, data=None):
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data, headers, method=method)
        try:
            return urllib.request.urlopen(req).status
        except urllib.error.HTTPError as e:
            return e.code
    js = {'Content-Type': 'application/json'}
    try:
        for host in ('evil.example', f'evil.example:{port}', '127.0.0.1.evil.example'):
            assert status('GET', '/api/answers', {'Host': host}) == 403, host
            assert status('PUT', '/api/answer', {**js, 'Host': host}, body) == 403
        for ct in ('text/plain', 'application/x-www-form-urlencoded'):
            assert status('PUT', '/api/answer', {'Content-Type': ct}, body) == 415
            assert status('POST', '/api/classes', {'Content-Type': ct}, body) == 415
        assert not (dl / 'review' / 'answers.json').exists()
        assert status('GET', '/api/answers', {'Host': f'localhost:{port}'}) == 200
        assert status('GET', '/api/answers', {'Host': f'127.0.0.1:{port + 1}'}) == 200  # tunnels may change the port
        assert status('PUT', '/api/answer', {'Content-Type': 'application/json; charset=utf-8'}, body) == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_write_track_emb_empty_class(tmp_path):
    from analysis.track_cluster import write_track_emb
    d = tmp_path / 'labels' / 'X'
    d.mkdir(parents=True)
    (d / 'clusters.csv').write_text('log_dir,camera,track_id,n_faces,width,cluster\n')
    r = write_track_emb('X', ['s1'], tmp_path / 'logs', tmp_path / 'labels')
    assert r == {'tracks': 0, 'in_clusters_csv': 0, 'missing': 0}
    with np.load(d / 'track_emb.npz', allow_pickle=False) as z:
        assert z['emb'].shape[0] == 0 and len(z['track_id']) == 0
    assert sorted(p.name for p in d.iterdir()) == ['clusters.csv', 'track_emb.npz']  # no temp file left


# ---- "Ghép buổi": link a test-session ID to an enrolment ID ----
E, T1, T2 = '2025-07-10_morning', '2025-07-15_morning', '2025-07-17_morning'


def link_class(tmp_path):
    """Class X: X01, X02 enrolled; test IDs X03 (top-1 X01, .9), X04 (top-1 X02, .7; 2 tracks in T2), X05 (T1, clashes
    with X01's own T1 track: X01 is enrolled and also seen there)."""
    d = tmp_path / 'labels'
    (d / 'X' / 'crops').mkdir(parents=True)
    vec = lambda a, b=0, c=0: np.array([a, b, c, max(0, 1 - a * a - b * b - c * c) ** .5], np.float32)
    tracks = [(E, 1, 'X01', vec(1)), (T1, 9, 'X01', vec(1)), (E, 2, 'X02', vec(0, 1)), (T1, 3, 'X03', vec(.9, .1)),
              (T2, 4, 'X04', vec(.3, .7)), (T2, 5, 'X04', vec(.3, .7)), (T1, 6, 'X05', vec(.95, .2))]
    head = 'log_dir,camera,track_id,n_faces,width,cluster\n'
    (d / 'X' / 'clusters.csv').write_text(head + ''.join(f'{s},CAM_1,{t},20,50.0,c{t:03d}\n' for s, t, _, _ in tracks))
    (d / 'X' / 'labels.csv').write_text('log_dir,camera,track_id,cluster,identity,status\n' +
                                        ''.join(f'{s},CAM_1,{t},s{t:03d},{i},\n' for s, t, i, _ in tracks))
    for s, t, _, _ in tracks:
        (d / 'X' / 'crops' / f'{s}__CAM_1__{t}__0.jpg').write_bytes(b'x')
    np.savez(d / 'X' / 'track_emb.npz', log_dir=[s for s, *_ in tracks], camera=['CAM_1'] * len(tracks),
             track_id=[t for _, t, _, _ in tracks], emb=np.stack([v for *_, v in tracks]))
    logs = tmp_path / 'logs'
    (logs / T1).mkdir(parents=True)
    (logs / T1 / 'CAM_1.csv').write_text('camera,frame,time_sec,track_id,x1\n' +
                                         ''.join(f'CAM_1,{f},0.2,{t},0\n' for t in (6, 9) for f in range(1, 11)))
    return d, logs


def _ids(d):
    return {int(t['track_id']): t['identity'] for t in hub.OLD.load_state(d, 'X')}


def test_link_order_clash_and_counts(tmp_path):
    d, logs = link_class(tmp_path)
    c = hub.link_candidates(d, 'X', logs=logs)
    assert sorted(c) == ['X03', 'X04', 'X05']
    assert [i for _, i in c['X05']['cands']] == ['X02']  # X01 shares frames with X05
    assert [i for _, i in hub.link_candidates(d, 'X')['X05']['cands']] == ['X01', 'X02']  # without logs: no clash
    v = hub.link_view(d, 'X', logs)
    assert v['question']['test']['id'] == 'X03' and [p['id'] for p in v['question']['cands']] == ['X01', 'X02']
    assert (v['answered'], v['total'], v['remaining']) == (0, 3, {T1: 2, T2: 1})
    assert v['question']['ai'] is None and not (d / 'X' / 'link_answers.csv').exists()


def test_link_merge_and_undo(tmp_path):
    d, logs = link_class(tmp_path)
    before = (d / 'X' / 'labels.csv').read_bytes()
    for bad in (('X03', 'link', 'X04'), ('X05', 'link', 'X01'), ('X01', 'none', None), ('X03', 'yes', None)):
        with pytest.raises(ValueError):
            hub.link_answer(d, 'X', *bad, logs=logs)
    assert (d / 'X' / 'labels.csv').read_bytes() == before and not (d / 'X' / 'hub_undo.json').exists()
    hub.link_answer(d, 'X', 'X03', 'link', 'X01', logs=logs)
    assert _ids(d)[3] == 'X01' and hub.load_link_answers(d, 'X')['X03']['cand_id'] == 'X01'
    v = hub.link_view(d, 'X', logs)
    assert (v['answered'], v['total'], v['remaining']) == (1, 3, {T1: 1, T2: 1})
    assert hub.act(d, 'X', 'new', 's004')['identity'] == 'X06'
    hub.back(d, 'X')
    with pytest.raises(ValueError, match='Ghép buổi'):
        hub.back(d, 'X', ['proposal'])
    assert hub.back(d, 'X', ['link']) is not None
    assert _ids(d)[3] == 'X03' and hub.load_link_answers(d, 'X') == {}
    assert hub.link_view(d, 'X', logs)['question']['test']['id'] == 'X03'


def test_link_answers_persist_and_are_skipped(tmp_path):
    d, logs = link_class(tmp_path)
    first = lambda: (hub.link_view(d, 'X', logs)['question'] or {}).get('test', {}).get('id')
    hub.link_answer(d, 'X', 'X03', 'later', logs=logs)
    assert first() != 'X03' and hub.link_view(d, 'X', logs)['answered'] == 0
    a, b = first(), None
    hub.link_answer(d, 'X', a, 'none', logs=logs)
    b = first()
    hub.link_answer(d, 'X', b, 'unsure', logs=logs)
    assert first() == 'X03'  # "later" comes back after the others
    assert (d / 'X' / 'link_answers.csv').read_text().splitlines()[0] == 'test_id,answer,cand_id,ts'
    with pytest.raises(ValueError):
        hub.link_answer(d, 'X', a, 'unsure', logs=logs)
    hub.link_answer(d, 'X', 'X03', 'none', logs=logs)
    v = hub.link_view(d, 'X', logs)
    assert v['question'] is None and (v['answered'], v['total']) == (3, 3)
    hub.back(d, 'X', ['link_none'])  # back to the "later" row
    assert hub.load_link_answers(d, 'X')['X03']['answer'] == 'later' and first() == 'X03'


def test_link_ai_hint(tmp_path):
    d, logs = link_class(tmp_path)
    (d / 'X' / 'ai_trial').mkdir()
    p = d / 'X' / 'ai_trial' / 'link_suggestions.csv'
    p.write_text('test_id,ai_choice,confidence,reason\nX03,X02,high,"hair, glasses"\n')
    before = (d / 'X' / 'labels.csv').read_bytes()
    ai = hub.link_view(d, 'X', logs)['question']['ai']
    assert (ai['choice'], ai['row'], ai['confidence'], ai['reason']) == ('X02', 2, 'high', 'hair, glasses')
    assert (d / 'X' / 'labels.csv').read_bytes() == before and not (d / 'X' / 'link_answers.csv').exists()
    for choice, row in (('NONE', None), ('unsure', None), ('X99', None)):
        p.write_text(f'test_id,ai_choice,confidence,reason\nX03,{choice},low,\n')
        ai = hub.link_view(d, 'X', logs)['question']['ai']
        assert ai['row'] is row and ai['choice'].upper() == choice.upper()
    p.write_text('test_id,ai_choice\nX04,X02\n')
    assert hub.link_view(d, 'X', logs)['question']['ai'] is None


def test_link_cli_and_http(tmp_path, capsys):
    d, logs = link_class(tmp_path)
    spec = importlib.util.spec_from_file_location('link_cli', ROOT / 'analysis/link_candidates.py')
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cli.main(['--cls', 'X', '--data', str(d), '--logs', str(logs)])
    lines = (d / 'X' / 'link_candidates.csv').read_text().splitlines()
    assert lines[0] == 'test_id,test_session,rank,cand_id,cos' and lines[1].startswith(f'X03,{T1},1,X01,')
    assert len(lines) == 1 + 2 + 2 + 1
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}/api/label/'
    post = lambda path, obj: json.load(urllib.request.urlopen(urllib.request.Request(
        base + path, json.dumps(obj).encode(), {'Content-Type': 'application/json'})))
    try:
        assert json.load(urllib.request.urlopen(base + 'link?cls=X'))['question']['test']['id'] == 'X03'
        assert post('link', {'cls': 'X', 'test_id': 'X03', 'answer': 'link', 'cand_id': 'X01'})['ok']
        assert post('back', {'cls': 'X', 'expect': ['link']})['action'] == 'link'
    finally:
        srv.shutdown()
        srv.server_close()


# ---- profile-only IDs (analysis/face_pose.py) ----
def write_pose(d, frontal):
    """frontal: {(log_dir, track_id): n_frontal}."""
    (d / 'X' / 'face_pose.csv').write_text('id,n_faces,n_frontal\n')
    (d / 'X' / 'face_pose_tracks.csv').write_text('log_dir,camera,track_id,n_frontal\n' + ''.join(
        f'{s},CAM_1,{t},{n}\n' for (s, t), n in frontal.items()))


def test_profile_only_hidden_from_link(tmp_path):
    d, logs = link_class(tmp_path)
    assert hub.link_view(d, 'X', logs)['hidden'] == 0
    keys = [(E, 1), (T1, 9), (E, 2), (T1, 3), (T2, 4), (T2, 5), (T1, 6)]
    write_pose(d, {**dict.fromkeys(keys, 5), (E, 2): 1, (T1, 3): 0})  # X02 (enrolment) and X03 (test) are profile only
    v = hub.link_view(d, 'X', logs)
    assert v['hidden'] == 2 and v['total'] == 2 and v['question']['test']['id'] in ('X04', 'X05')
    assert all(c['id'] == 'X01' for c in v['question']['cands'])
    everything = hub.link_view(d, 'X', logs, show_all=True)
    assert everything['total'] == 3 and everything['question']['test']['id'] == 'X03' and everything['hidden'] == 2
    with pytest.raises(ValueError):
        hub.link_answer(d, 'X', 'X03', 'none', logs=logs)
    hub.link_answer(d, 'X', 'X03', 'none', logs=logs, show_all=True)
    write_pose(d, dict.fromkeys(keys[:-1], 0))  # a track that was never measured keeps its ID visible
    assert hub.profile_only(d, 'X', hub._state(d, 'X')) == {'X01', 'X02', 'X03', 'X04'}


def test_profile_only_hidden_from_proposals(tmp_path):
    d = tmp_path / 'labels'
    d.mkdir(parents=True)
    make_merge_class(d, BASE)
    assert {p['id'] for p in hub.propose_view(d, 'X')['group']['members']} == {'X01', 'X02', 'X03'}
    (d / 'X' / 'face_pose.csv').write_text('id,n_faces,n_frontal\nX01,9,9\nX02,4,1\nX03,8,5\nX04,4,0\n')
    v = hub.propose_view(d, 'X')
    assert v['hidden'] == 2 and v['ids_now'] == 4 and {p['id'] for p in v['group']['members']} == {'X01', 'X03'}
    assert {p['id'] for p in hub.propose_view(d, 'X', show_all=True)['group']['members']} == {'X01', 'X02', 'X03'}
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_address[1]}/api/label/propose?cls=X'
    try:
        assert len(json.load(urllib.request.urlopen(url))['group']['members']) == 2
        assert len(json.load(urllib.request.urlopen(url + '&all=1'))['group']['members']) == 3
    finally:
        srv.shutdown()
        srv.server_close()
