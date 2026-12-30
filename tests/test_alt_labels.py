"""Label clash check and the alternative (sensitivity) labels on synthetic data."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import label_clash_check as CC  # noqa: E402
from analysis import make_alt_labels as AL  # noqa: E402

LEFT, RIGHT = (0, 0, 10, 10), (50, 0, 60, 10)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_log(logs, session, camera, tracks):
    """tracks: {track_id: (frames, box)}."""
    write_csv(logs / session / f"{camera}.csv",
              [dict(frame=f, track_id=t, x1=b[0], y1=b[1], x2=b[2], y2=b[3])
               for t, (frames, b) in tracks.items() for f in frames])


def label(session, track, identity, status=""):
    return dict(log_dir=session, camera="c", track_id=track, cluster="c000", identity=identity, status=status)


def test_clash_needs_disjoint_boxes_in_three_shared_frames(tmp_path):
    write_log(tmp_path, "s", "c", {1: (range(10), LEFT), 2: (range(7, 20), RIGHT),  # 3 shared, disjoint
                                   3: (range(8, 20), RIGHT),                        # 2 shared with 1
                                   4: (range(10), (1, 0, 11, 10)),                  # same face as 1
                                   5: (range(10), RIGHT)})                          # other ID
    rows = [label("s", t, "A") for t in (1, 2, 4)] + [label("s", 3, "B"), label("s", 5, "B"), label("s", 1, "B")]
    got = CC.find_clashes(rows, CC.Boxes(tmp_path))
    assert [(r[0], r[3], r[4], r[5]) for r in got] == [("A", 1, 2, 3), ("A", 2, 4, 3), ("B", 1, 5, 10)]
    two = [label("s", 1, "A"), label("s", 3, "A")]
    assert CC.find_clashes(two, CC.Boxes(tmp_path)) == []  # 2 frames only
    rows = [label("s", 1, "A"), label("s", 2, "A", "unsure")]
    assert CC.find_clashes(rows, CC.Boxes(tmp_path)) == []


def test_alt_labels_link_only_open_test_ids_without_clashes(tmp_path):
    data, logs = tmp_path / "labels", tmp_path / "logs"
    # enrolment: E1, E2. Test IDs: T1 (none), T2 (unsure), T3 (never asked), T4 (answered link, then split back),
    # T5 (close to E2 but in the same frames as T3, which is closer).
    vec = {"E1": (1, 0), "E2": (0, 1), "T1": (1, .1), "T2": (1, .2), "T3": (.05, 1), "T4": (1, .05), "T5": (.3, 1)}
    session = {i: "e" if i[0] == "E" else "t" for i in vec}
    ids = list(vec)
    rows = [label(session[i], n + 1, i) for n, i in enumerate(ids)]
    write_csv(data / "X" / "labels.csv", rows)
    write_csv(data / "X" / "clusters.csv", [dict(log_dir=r["log_dir"], camera="c", track_id=r["track_id"], n_faces=5,
                                                 cluster="c000") for r in rows])
    np.savez(data / "X" / "track_emb.npz", log_dir=np.array([session[i] for i in ids]), camera=np.array(["c"] * len(ids)),
             track_id=np.arange(1, len(ids) + 1), emb=np.array([vec[i] for i in ids], dtype=np.float32))
    write_csv(data / "X" / "link_answers.csv", [dict(test_id=i, answer=a, cand_id=c, ts="x") for i, a, c in
                                                 (("T1", "none", ""), ("T2", "unsure", ""), ("T4", "link", "E1"))])
    n = {i: k + 1 for k, i in enumerate(ids)}
    write_log(logs, "e", "c", {n["E1"]: (range(5), LEFT), n["E2"]: (range(5), RIGHT)})
    far = lambda k: (k * 20, 0, k * 20 + 10, 10)  # noqa: E731
    write_log(logs, "t", "c", {n["T1"]: (range(0, 5), far(1)), n["T2"]: (range(10, 15), far(2)),
                               n["T3"]: (range(20, 25), far(3)), n["T4"]: (range(30, 35), far(4)),
                               n["T5"]: (range(20, 25), far(5))})
    before = (data / "X" / "labels.csv").read_bytes()
    AL.main(["--cls", "X", "--data", str(data), "--out", str(tmp_path / "alt"), "--logs", str(logs), "--enrol", "e"])
    got = {int(r["track_id"]): r["identity"] for r in CC.read_rows(tmp_path / "alt" / "X" / "labels.csv")}
    assert got == {n["E1"]: "E1", n["E2"]: "E2", n["T1"]: "E1", n["T2"]: "E1", n["T3"]: "E2", n["T4"]: "T4",
                   n["T5"]: "T5"}
    assert (data / "X" / "labels.csv").read_bytes() == before
