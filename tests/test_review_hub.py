import importlib.util
import json
import threading
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hub', ROOT / 'tools/review_hub/server.py')
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)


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
    assert set(v) == {'done', 'total', 'left', 'cluster', 'ids', 'tracks_done', 'tracks_total'}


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
