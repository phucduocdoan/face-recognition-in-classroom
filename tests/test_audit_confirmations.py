import pandas as pd
import pytest

from analysis import audit_confirmations as A

LAB = {  # (log_dir, camera, track) -> (status, identity)
    ('d1', 'c1', 1): ('empty', 'P01'), ('d1', 'c1', 2): ('empty', 'P02'),
    ('d1', 'c1', 3): ('not_student', ''), ('d1', 'c1', 4): ('unsure', ''),
}


def acc(rows, rule='B2'):
    return pd.DataFrame([dict(session='X|d1', camera='c1', row=r, track_id=t, time=tm, label=l,
                              rule=rule, tau=0.62) for r, t, tm, l in rows])


def test_classes_and_first_face_rule():
    a = acc([(1, 1, 1.0, 'P01'),   # first face on P01's track: correct
             (2, 2, 2.0, 'P01'),   # later faces are ignored for B2
             (3, 1, 1.0, 'P02'),   # label P02 on P01's track: wrong identity
             (4, 3, 1.0, 'P03'),   # not_student
             (5, 4, 1.0, 'P04'),   # unsure
             (6, 9, 1.0, 'P05')])  # unlabelled
    r = A.audit(a, LAB).set_index('identity')['verdict']
    assert r.to_dict() == {'P01': 'correct', 'P02': 'wrong', 'P03': 'wrong',
                           'P04': 'unresolved', 'P05': 'unresolved'}


def test_log_dir_parsed_from_session_and_mapping():
    a = acc([(1, 1, 1.0, 'P01')])
    a['session'] = 'X|d1|SER1'
    assert A.audit(a, LAB).verdict.iloc[0] == 'correct'
    a['session'] = 's'
    mp = pd.DataFrame([dict(session='s', camera='c1', log_dir='downloads/logs/d1')])
    assert A.audit(a, LAB, mapping=mp).verdict.iloc[0] == 'correct'


def test_b4_all_faces_up_to_confirmation_and_ties_go_to_worse():
    a = acc([(1, 1, 1.0, 'P01'), (2, 2, 2.0, 'P01'), (3, 1, 3.0, 'P01'), (4, 2, 9.0, 'P01'),
             (5, 2, 9.5, 'P01')], rule='B4')
    rp = pd.DataFrame([dict(session='X|d1', camera='ALL', rule='B4', ttc_by_id='P01@3.00')])
    r = A.audit(a, LAB, replay=rp).iloc[0]
    assert (r.n_faces, r.n_correct, r.n_wrong) == (3, 2, 1) and r.verdict == 'correct'
    rp.ttc_by_id = 'P01@2.00'  # faces at 1.0 (correct) and 2.0 (wrong): tie -> wrong
    assert A.audit(a, LAB, replay=rp).iloc[0].verdict == 'wrong'
    with pytest.raises(ValueError, match='--replay'):
        A.audit(a, LAB)


def test_summary_and_stats_file(tmp_path):
    a = acc([(1, 1, 1.0, 'P01'), (3, 1, 1.0, 'P02'), (5, 4, 1.0, 'P04')])
    a.to_csv(tmp_path / 'acc.csv', index=False)
    pd.DataFrame([dict(log_dir=l, camera=c, track_id=t, cluster='c0', identity=i, status=s)
                  for (l, c, t), (s, i) in LAB.items()]).to_csv(tmp_path / 'labels.csv', index=False)
    A.main(['--accepted', str(tmp_path / 'acc.csv'), '--labels', str(tmp_path / 'labels.csv'),
            '--out', str(tmp_path / 'o')])
    s = pd.read_csv(tmp_path / 'o' / 'audit_summary.csv').iloc[0]
    assert (s.confirmations, s.correct, s.wrong, s.unresolved) == (3, 1, 1, 1)
    bad = pd.read_csv(tmp_path / 'o' / 'audit.csv')
    assert sorted(bad.identity) == ['P02', 'P04']
    assert list(bad.columns) == ['session', 'identity', 'rule', 'tau']  # the variant is in the audit rows


def test_unconfirmed_identity_is_skipped_for_b3_b4_fad():
    # P01 is confirmed (ttc given); P02 has an accepted face but no confirmation: no row, no error
    for rule, extra in (('B3', {}), ('B4', {}), ('FAD', dict(hits=1.0, sample_interval=5.0))):
        a = acc([(1, 1, 1.0, 'P01'), (2, 2, 2.0, 'P02')], rule=rule).assign(**extra)
        rp = pd.DataFrame([dict(session='X|d1', camera='ALL', rule=rule, tau=0.62, ttc_by_id='P01@1.00',
                                **extra)])
        r = A.audit(a, LAB, replay=rp)
        assert list(r.identity) == ['P01'], rule
    # a replay without any row for the session/variant is an error, not silence
    rp = pd.DataFrame([dict(session='other', camera='ALL', rule='B3', tau=0.62, ttc_by_id='')])
    with pytest.raises(ValueError, match='no replay row'):
        A.audit(acc([(1, 1, 1.0, 'P01')], rule='B3'), LAB, replay=rp)


def fad_acc(rows, hits, interval, proto=0.0):
    return acc(rows, rule='FAD').assign(hits=float(hits), sample_interval=float(interval),
                                        fad_prototypes=proto)


def test_fad_variants_are_kept_apart():
    # same faces, two variants: hits 1 confirms at 1.0 on the wrong track, hits 2 later on the right one
    rows = [(1, 2, 1.0, 'P01'), (2, 1, 2.0, 'P01'), (3, 1, 3.0, 'P01')]  # track 2 is P02's, track 1 is P01's
    a = pd.concat([fad_acc(rows, 1, 5), fad_acc(rows, 2, 5), fad_acc(rows, 2, 0, 1.0)], ignore_index=True)
    rp = pd.DataFrame([
        dict(session='X|d1', camera='ALL', rule='FAD', tau=0.62, hits=1.0, sample_interval=5.0, ttc_by_id='P01@1.00'),
        dict(session='X|d1', camera='ALL', rule='FAD', tau=0.62, hits=2.0, sample_interval=5.0, ttc_by_id='P01@3.00'),
        dict(session='X|d1', camera='ALL', rule='FAD', tau=0.62, hits=2.0, sample_interval=0.0, ttc_by_id='P01@3.00')])
    rp['fad_prototypes'] = [0.0, 0.0, 1.0]
    r = A.audit(a, LAB, replay=rp).set_index(['hits', 'sample_interval', 'fad_prototypes'])
    assert r.loc[(1.0, 5.0, 0.0), 'verdict'] == 'wrong'
    assert r.loc[(2.0, 5.0, 0.0), 'verdict'] == 'correct' and r.loc[(2.0, 0.0, 1.0), 'verdict'] == 'correct'
    assert len(r) == 3
    # audit.csv keeps the variant columns
    bad = r.reset_index()
    assert {'hits', 'sample_interval', 'fad_prototypes'} <= set(bad.columns)


def test_fad_traced_to_the_track_that_reached_hits_only():
    # P01 has 2 faces on track 2 (P02's) and 2 on track 1 (P01's); hits 2 is reached on track 2 first
    # (t=2). The other faces of P01 on track 1 do not count.
    rows = [(1, 2, 1.0, 'P01'), (2, 1, 1.5, 'P01'), (3, 2, 2.0, 'P01'), (4, 1, 2.5, 'P01')]
    a = fad_acc(rows, 2, 0)
    rp = pd.DataFrame([dict(session='X|d1', camera='ALL', rule='FAD', tau=0.62, hits=2.0,
                            sample_interval=0.0, ttc_by_id='P01@2.00')])
    r = A.audit(a, LAB, replay=rp).iloc[0]
    assert (r.n_faces, r.n_wrong, r.n_correct, r.verdict) == (2, 2, 0, 'wrong')
    # a hit that does not match the replay time is an error
    rp.ttc_by_id = 'P01@2.50'
    with pytest.raises(ValueError, match='replay confirmed'):
        A.audit(a, LAB, replay=rp)


def test_rule_params_mirror_replay():
    from analysis.replay import RULE_PARAMS, PARAM_NAMES
    assert A.RULE_PARAMS == RULE_PARAMS and A.PARAMS == PARAM_NAMES
