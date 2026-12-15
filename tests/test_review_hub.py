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
