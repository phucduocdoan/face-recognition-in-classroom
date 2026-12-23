import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from test_review_hub import ROOT, hub, make_class, make_merge_class
import importlib.util

spec = importlib.util.spec_from_file_location('auto_label', ROOT / 'tools/review_hub/auto_label.py')
auto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(auto)

# cosines: A-B .95, A-C .90, B-C .86 (one tight trio); D-E .80, both far from the trio; F alone
V = {'A': [1, 0, 0, 0], 'B': [.95, .3122, 0, 0], 'C': [.9, 0, .4359, 0], 'D': [0, 0, 0, 1], 'E': [0, .6, 0, .8], 'F': [0, 0, 1, -.5]}
SPEC = [('s1', 'CAM_1', 1, 'X01', V['A']), ('s2', 'CAM_1', 2, 'X01', V['A']), ('s1', 'CAM_1', 3, 'X02', V['B']),
        ('s3', 'CAM_1', 4, 'X03', V['C']), ('s1', 'CAM_1', 5, 'X04', V['D']), ('s2', 'CAM_1', 6, 'X05', V['E']),
        ('s2', 'CAM_1', 7, 'X06', V['F'])]


def setup(tmp_path, clash=()):
    """clash: track ids of session s1 that share frames."""
    d = tmp_path / 'labels'
    d.mkdir(parents=True)
    make_merge_class(d, SPEC)
    logs = tmp_path / 'logs'
    (logs / 's1').mkdir(parents=True)
    (logs / 's1' / 'CAM_1.csv').write_text('camera,frame,time_sec,track_id,x1\n' + ''.join(f'CAM_1,{f},0.2,{t},0\n' for t in clash for f in range(5)))
    return d, logs


def keys(p):
    return [g['key'] for g in p['groups']]


def ids_of(d):
    return sorted({t['identity'] for t in hub._state(d, 'X') if t['identity']})


def test_proposals_groups_stats_and_thr(tmp_path):
    d, logs = setup(tmp_path)
    p = hub.proposals(d, 'X', logs)
    assert keys(p) == ['X01|X02|X03', 'X04|X05'] and (p['ids_now'], p['persons_after'], p['thr']) == (6, 3, .45)
    g = p['groups'][0]
    assert g['min'] == pytest.approx(.855, abs=.01) and g['mean'] == pytest.approx(.90, abs=.01)
    assert g['members'][0]['id'] == 'X01' and g['members'][0]['tracks'] == 2 and g['members'][0]['sessions'] == ['s1', 's2']
    assert all(.9 < m['cosine'] <= 1 for m in g['members'])
    assert keys(hub.proposals(d, 'X', logs, .85)) == ['X01|X02|X03']
    assert keys(hub.proposals(d, 'X', logs, .99)) == ['X01|X02']  # thr is clamped to 0.9; A-B is .95
    assert not (d / 'X' / 'merge_answers.csv').exists()


def test_proposals_respect_clash_and_no(tmp_path):
    d, logs = setup(tmp_path, clash=(1, 3))  # X01 and X02 in the same clip at the same time
    for g in keys(hub.proposals(d, 'X', logs)):
        assert not {'X01', 'X02'} <= set(g.split('|'))  # never in one group, not even through X03
    assert 'X01|X02|X03' in keys(hub.proposals(d, 'X'))
    d, logs = setup(tmp_path / 'b')
    hub._record_answer(d, 'X', 'X02', 'X03', 'no', None)
    assert keys(hub.proposals(d, 'X', logs)) == ['X01|X02', 'X04|X05']
    # a "no" follows its ID through a merge: X07 was merged into X02, and was answered "not X01"
    hub._record_answers(d, 'X', [('X02', 'X07', 'yes', None), ('X01', 'X07', 'no', None)])
    assert 'X01|X02' not in keys(hub.proposals(d, 'X', logs))


def test_agglomerate_average_linkage():
    S = np.array([[1, .9, .3], [.9, 1, .5], [.3, .5, 1]])
    mod = hub._load_propose()
    assert mod.agglomerate(S, .45, lambda a, b: False) == [[0, 1], [2]]  # average .40 < .45 although one pair is .50
    assert mod.agglomerate(S, .40, lambda a, b: False) == [[0, 1, 2]]


def test_confirm_merge_answers_and_undo(tmp_path):
    d, logs = setup(tmp_path)
    before = (d / 'X' / 'labels.csv').read_text()
    for bad in (dict(same=[]), dict(same=['X09']), dict(same=['X01'], mode='none'), dict(same=['X01'], mode='zz')):
        with pytest.raises(ValueError):
            hub.propose_answer(d, 'X', ['X01', 'X02', 'X03'], logs=logs, **bad)
    assert (d / 'X' / 'labels.csv').read_text() == before and not (d / 'X' / 'hub_undo.json').exists()
    r = hub.propose_answer(d, 'X', ['X01', 'X02', 'X03'], ['X02', 'X01'], logs=logs)
    assert (r['keep'], r['dropped'], r['yes'], r['no']) == ('X01', ['X02'], 1, 1)
    assert ids_of(d) == ['X01', 'X03', 'X04', 'X05', 'X06']
    a = hub.load_merge_answers(d, 'X')
    assert {k: v['answer'] for k, v in a.items()} == {('X01', 'X02'): 'yes', ('X01', 'X03'): 'no'}
    assert keys(hub.proposals(d, 'X', logs)) == ['X04|X05']  # recomputed
    assert hub.back(d, 'X') == 'X01'
    assert (d / 'X' / 'labels.csv').read_text() == before and hub.load_merge_answers(d, 'X') == {}
    r = hub.propose_answer(d, 'X', ['X01', 'X02', 'X03'], mode='none', logs=logs)
    assert (r['no'], r['yes'], r['dropped']) == (3, 0, []) and keys(hub.proposals(d, 'X', logs)) == ['X04|X05']
    with pytest.raises(ValueError):
        hub.propose_answer(d, 'X', ['X01', 'X02'], ['X01', 'X02'], logs=logs)  # already answered "no"
    hub.back(d, 'X')
    assert hub.load_merge_answers(d, 'X') == {}
    d2, logs2 = setup(tmp_path / 'c', clash=(1, 3))
    with pytest.raises(ValueError):
        hub.propose_answer(d2, 'X', ['X01', 'X02'], ['X01', 'X02'], logs=logs2)


def test_view_skip_and_http_thr(tmp_path):
    d, logs = setup(tmp_path)
    v = hub.propose_view(d, 'X', logs=logs)
    assert v['group']['key'] == 'X01|X02|X03' and v['group']['members'][0]['sessions'][0]['crops']
    assert hub.propose_view(d, 'X', ['X01|X02|X03'], logs)['group']['key'] == 'X04|X05'
    v = hub.propose_view(d, 'X', ['X04|X05', 'X01|X02|X03'], logs)
    assert v['group']['key'] == 'X04|X05' and v['skipped'] == 0  # restart, not on the last one
    srv = ThreadingHTTPServer(('127.0.0.1', 0), hub.make_handler(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    get = lambda q: json.load(urllib.request.urlopen(base + '/api/label/propose?cls=X' + q))

    def post(obj):
        req = urllib.request.Request(base + '/api/label/propose', json.dumps(obj).encode(), {'Content-Type': 'application/json'})
        return json.load(urllib.request.urlopen(req))
    try:
        assert get('')['n_groups'] == 2 and get('&thr=0.85')['n_groups'] == 1 and get('&thr=0.85')['thr'] == .85
        assert get('&thr=junk')['thr'] == .45 and get('&thr=0.1')['thr'] == .3
        assert get('&skip=X01%7CX02%7CX03')['group']['key'] == 'X04|X05'
        assert post({'cls': 'X', 'members': ['X04', 'X05'], 'same': ['X04', 'X05']})['keep'] == 'X04'
        assert get('')['ids_now'] == 5
        with pytest.raises(urllib.error.HTTPError) as e:
            post({'cls': 'X', 'members': ['X04', 'X05'], 'same': ['X04']})
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            get('NOPE')
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize('by_session,n_ids', [(False, 1), (True, 2)])
def test_auto_label(tmp_path, by_session, n_ids):
    d = make_class(tmp_path)  # c001: 3 tracks over s1, s2; c002, c003: 1 track
    auto.hub.act(tmp_path, 'X', 'new', 's002')  # X01, so labels.csv exists
    before = (d / 'labels.csv').read_text()
    r = auto.auto_label(tmp_path, 'X', by_session)
    assert (r['new_ids'], r['tracks'], r['clusters']) == (n_ids, 3, 1)
    assert open(r['backup']).read() == before and 'labels.before_auto_' in r['backup']
    st = {t['track_id']: t['identity'] for t in auto.hub._state(tmp_path, 'X')}
    assert st[4] == 'X01' and st[5] == '' and st[1] == st[2] == 'X02' and st[3] == ('X03' if by_session else 'X02')
    assert (d / 'labels.csv').read_text().splitlines()[0] == before.splitlines()[0]
    again = auto.auto_label(tmp_path, 'X', by_session)
    assert again['new_ids'] == 0 and again['backup'] != r['backup']


def test_auto_label_without_labels_and_retired_ids(tmp_path):
    make_class(tmp_path)
    hub._record_answer(tmp_path, 'X', 'X01', 'X07', 'yes', None)  # X07 was merged away: not reused
    r = auto.auto_label(tmp_path, 'X')
    assert r['backup'] is None and {t['identity'] for t in hub._state(tmp_path, 'X')} == {'X08', ''}


def test_auto_label_resets_the_undo_stack(tmp_path, capsys, monkeypatch):
    make_class(tmp_path)
    auto.hub.act(tmp_path, 'X', 'new', 's002')
    monkeypatch.setattr('sys.argv', ['auto_label.py', '--cls', 'X', '--data', str(tmp_path)])
    auto.main()
    assert 'hub_undo.json was reset' in capsys.readouterr().out
    assert auto.hub.back(tmp_path, 'X') is None
    assert auto.auto_label(tmp_path, 'X')['undo_reset'] is False  # nothing new: stack left alone


# ---- ranking of the proposed groups ----
def rank_class(tmp_path):
    """Three groups: X01+X02 cos .95 (sure), X03+X04 cos .50 (normal), X05+X06 cos .42 (below .45: doubtful).
    Returns (labels dir, results dir)."""
    spec = [('s1', 'CAM_1', 1, 'X01', [1, 0, 0, 0, 0, 0]), ('s2', 'CAM_1', 2, 'X02', [.95, .3122, 0, 0, 0, 0]),
            ('s1', 'CAM_1', 3, 'X03', [0, 0, 1, 0, 0, 0]), ('s2', 'CAM_1', 4, 'X04', [0, 0, .5, .866, 0, 0]),
            ('s1', 'CAM_1', 5, 'X05', [0, 0, 0, 0, 1, 0]), ('s2', 'CAM_1', 6, 'X06', [0, 0, 0, 0, .42, .9075])]
    d = tmp_path / 'labels'
    d.mkdir(parents=True)
    make_merge_class(d, spec)
    return d, tmp_path / 'results'


def cluster_of(d, ident):
    return next(t['cluster'] for t in hub._state(d, 'X') if t['identity'] == ident)


def tags(p):
    return [(g['key'], g['tag']) for g in p['groups']]


def test_group_tags_order_and_reasons(tmp_path):
    d, res = rank_class(tmp_path)
    before = (d / 'X' / 'labels.csv').read_bytes()
    p = hub.proposals(d, 'X', thr=.3)
    assert tags(p) == [('X01|X02', 'sure'), ('X03|X04', 'normal'), ('X05|X06', 'doubtful')]
    assert p['tags'] == {'sure': 1, 'normal': 1, 'doubtful': 1}
    assert p['groups'][0]['why'] == [] and p['groups'][2]['why'] == ['có cặp chỉ giống 0.42']
    # AdaFace splits the cluster of X02: the best group by cosine goes last, with the ID named
    hint = res / 'cluster_agree_X'
    hint.mkdir(parents=True)
    (hint / 'split_clusters.csv').write_text(f'cluster,tracks,parts_e05\n{cluster_of(d, "X02")},9,"[6, 3]"\n')
    p = hub.proposals(d, 'X', thr=.3)
    assert tags(p)[0] == ('X03|X04', 'normal') and p['tags'] == {'sure': 0, 'normal': 1, 'doubtful': 2}
    g = next(g for g in p['groups'] if g['key'] == 'X01|X02')
    assert g['tag'] == 'doubtful' and g['why'] == ['AdaFace tách X02']
    assert hub.propose_view(d, 'X', thr=.3)['group']['key'] == 'X03|X04'
    assert (d / 'X' / 'labels.csv').read_bytes() == before and not (d / 'X' / 'merge_answers.csv').exists()


def test_mixed_clusters_reads_the_three_hint_formats(tmp_path):
    a, b, c = (tmp_path / f'cluster_agree_{x}' for x in 'XWY')
    for d in (a, b, c):
        d.mkdir()
    (a / 'split_clusters.csv').write_text('cluster,tracks\ns004,59\n')
    (b / 'w_ids.csv').write_text('kind,arc,hub,part,identity\nmixed,c002,s002,1,W07\nsame,c011,s011,1,W09\n')
    (b / 'README.md').write_text('Possible mixed clusters (AdaFace parts): c099 [3,3].\n')  # w_ids.csv wins
    (c / 'README.md').write_text('# Y\n\nPossible mixed clusters (AdaFace parts): c041 [19,10], c046 [14,5,5].\n'
                                 'Possible same person: c004+c070 (84,8).\n')
    assert hub.mixed_clusters(tmp_path, 'X') == {'s004'} and hub.mixed_clusters(tmp_path, 'W') == {'s002'}
    assert hub.mixed_clusters(tmp_path, 'Y') == {'s041', 's046'} and hub.mixed_clusters(tmp_path, 'Z') == set()
