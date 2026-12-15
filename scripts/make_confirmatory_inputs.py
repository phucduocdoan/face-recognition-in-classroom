"""Replay inputs of the confirmatory test from locked labels (docs/confirmatory_protocol.md sections 7, 11, 13).

  python scripts/make_confirmatory_inputs.py --class X --labels downloads/labels/X/labels.csv \
      --index downloads/logs/index.csv --logs downloads/logs --enroll_session 2025-07-10_morning \
      --test_sessions 2025-07-15_morning 2025-07-17_morning \
      --gallery_labels downloads/confirmatory/X/gallery_full/labels.pkl --out_dir downloads/confirmatory/X

Writes in --out_dir:
  mapping.csv   log_dir, camera, session, offset_sec: each usable test clip under "<class>|<session>" and,
                when it has a camera serial, again under "<class>|<session>|<serial>". offset_sec = clip
                start minus the earliest clip of the session (index date + time_of_day). Roll-call clips
                and clips without .csv/.npy/.json are not used (the latter are listed in skipped_clips.csv).
  truth.csv     session, identity, present, cluster, for every enrolled identity (a label of the gallery)
                and every session string of the mapping. present = a labelled track (status empty) of that
                identity in a clip of the session (of that serial for the per-camera strings). The
                cluster column is the session string (no student clusters here: stats --cluster_by).
  cameras.csv   class, session, serial, clips, seen (the enroll session has a labelled track on the serial)
  summary.csv   Table 1: per session clips, minutes, serials, faces, tracks, labelled tracks, students
  --only_serial S: only the per-camera strings of serial S (leave-camera-out runs); the roster comes from
                that run's own gallery (--gallery_labels), so removed students are not in its truth.
"""
import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.build_track_gallery import CAMERA_OVERRIDES, UNIDENTIFIED, clip_table, read_labels  # noqa: E402


def n_rows(path):
    with open(path, 'rb') as f:
        return max(sum(1 for _ in f) - 1, 0)


def session_clips(clips, logs, session):
    """(usable clips, skipped clips) of a session: dicts with camera, serial, offset_sec, minutes."""
    rows = [r for (s, _), r in clips.items() if s == session and not r['roll_call']]
    if not rows:
        raise SystemExit(f'no clips of {session} in the index')
    start = {id(r): pd.Timestamp(f"{r['date']} {r['time_of_day']}") for r in rows}
    t0 = min(start.values())
    ok, skipped = [], []
    for r in sorted(rows, key=lambda r: start[id(r)]):
        d = Path(logs) / session
        cam = str(r['camera'])
        missing = [e for e in ('csv', 'npy', 'json') if not (d / f'{cam}.{e}').exists()]
        item = dict(camera=cam, serial=r['serial'], offset_sec=(start[id(r)] - t0).total_seconds(),
                    minutes=float(r.get('duration_s') or 0) / 60, log_dir=str(d))
        (skipped if missing else ok).append(item | ({'missing': ','.join(missing)} if missing else {}))
    return ok, skipped


def check_complete(clips, logs, ref_logs, session):
    """Stops when a clip usable in ref_logs (the extraction logs) is not usable in logs (an embedder
    root): a baseline must see the same clips as embedder A, never silently fewer."""
    if not ref_logs:
        return
    have = {c['camera'] for c in session_clips(clips, logs, session)[0]}
    lost = sorted(c['camera'] for c in session_clips(clips, ref_logs, session)[0] if c['camera'] not in have)
    if lost:
        raise SystemExit(f'{session}: {len(lost)} clips usable in {ref_logs} are missing in {logs}: '
                         f'{lost[:5]}{" ..." if len(lost) > 5 else ""} (re-embed them first)')


def build_inputs(cls, labels, clips, logs, enroll_session, test_sessions, roster, only_serial=None,
                 ref_logs=None):
    roster = sorted(roster)
    for s in (enroll_session, *test_sessions):
        check_complete(clips, logs, ref_logs, s)
    lab = labels[labels.labelled]
    mapping, truth, cams, summ, skipped_all = [], [], [], [], []
    enroll_ok, _ = session_clips(clips, logs, enroll_session)
    serial_of = {c['camera']: c['serial'] for c in enroll_ok}
    enroll_serials = set(lab[lab.log_dir == enroll_session].camera.map(serial_of)) - {None}

    def count(session, ok, with_present):
        cam_ok = {c['camera'] for c in ok}
        s_all = labels[(labels.log_dir == session) & labels.camera.isin(cam_ok)]
        s_lab = s_all[s_all.labelled]
        ids = set(s_lab.identity.str.strip())
        faces = sum(n_rows(Path(c['log_dir']) / f"{c['camera']}.csv") for c in ok)
        row = dict(class_=cls, session=session, role='test' if with_present else 'enroll',
                   clips=len(ok), minutes=round(sum(c['minutes'] for c in ok), 1),
                   serials=len({c['serial'] for c in ok} - {UNIDENTIFIED}), faces=faces,
                   tracks=len(s_all), tracks_labelled=len(s_lab),
                   tracks_not_student=int((s_all.status == 'not_student').sum()),
                   tracks_unsure=int((s_all.status == 'unsure').sum()), students_enrolled=len(roster))
        if with_present:
            present = ids & set(roster)
            row.update(students_present=len(present), students_absent=len(roster) - len(present),
                       students_non_enrolled=len(ids - set(roster)))
        return row

    summ.append(count(enroll_session, enroll_ok, False))
    for s in test_sessions:
        ok, skipped = session_clips(clips, logs, s)
        skipped_all += [dict(session=s, **c) for c in skipped]
        summ.append(count(s, ok, True))
        s_lab = lab[lab.log_dir == s]
        by_serial = {}
        for c in ok:
            by_serial.setdefault(c['serial'], []).append(c)
        groups = [(f'{cls}|{s}', ok)] if not only_serial else []
        groups += [(f'{cls}|{s}|{k}', cs) for k, cs in sorted(by_serial.items())
                   if k != UNIDENTIFIED and (not only_serial or k == only_serial)]
        for name, cs in groups:
            cam_ok = {c['camera'] for c in cs}
            present = set(s_lab[s_lab.camera.isin(cam_ok)].identity.str.strip())
            mapping += [dict(log_dir=c['log_dir'], camera=c['camera'], session=name,
                             offset_sec=c['offset_sec']) for c in cs]
            truth += [dict(session=name, identity=i, present=int(i in present), cluster=name)
                      for i in roster]
        for k, cs in sorted(by_serial.items()):
            if k != UNIDENTIFIED:
                cams.append(dict(class_=cls, session=s, serial=k, clips=len(cs),
                                 seen=int(k in enroll_serials)))
    ren = lambda df: df.rename(columns={'class_': 'class'})
    return dict(mapping=pd.DataFrame(mapping, columns=['log_dir', 'camera', 'session', 'offset_sec']),
                truth=pd.DataFrame(truth, columns=['session', 'identity', 'present', 'cluster']),
                cameras=ren(pd.DataFrame(cams, columns=['class_', 'session', 'serial', 'clips', 'seen'])),
                summary=ren(pd.DataFrame(summ)), skipped=pd.DataFrame(skipped_all))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--class', dest='cls', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--index', default='downloads/logs/index.csv')
    ap.add_argument('--logs', default='downloads/logs', help='root of <session>/<clip>.csv (or an embedder root)')
    ap.add_argument('--enroll_session', required=True)
    ap.add_argument('--test_sessions', nargs='+', required=True)
    ap.add_argument('--gallery_labels', required=True, help='labels.pkl of the gallery that defines the roster')
    ap.add_argument('--only_serial')
    ap.add_argument('--ref_logs', help='extraction logs: every clip usable there must be usable in --logs '
                    '(set with an embedder root)')
    ap.add_argument('--camera_overrides', default=str(CAMERA_OVERRIDES),
                    help='camera serials of clips that index.csv lacks (default docs/camera_overrides.csv)')
    ap.add_argument('--out_dir', required=True)
    a = ap.parse_args(argv)
    with open(a.gallery_labels, 'rb') as f:
        roster = set(pickle.load(f))
    res = build_inputs(a.cls, read_labels(a.labels), clip_table(a.index, a.camera_overrides), a.logs,
                       a.enroll_session, a.test_sessions, roster, a.only_serial, a.ref_logs)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k, df in res.items():
        df.to_csv(out / ('skipped_clips.csv' if k == 'skipped' else f'{k}.csv'), index=False)
    print(f"{a.cls}: {res['mapping'].session.nunique()} session strings, {len(res['mapping'])} mapping rows, "
          f"{len(roster)} enrolled students, {len(res['skipped'])} clips skipped -> {out}")


if __name__ == '__main__':
    main()
