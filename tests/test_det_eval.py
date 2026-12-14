import json

import numpy as np
import pandas as pd
import pytest

from analysis import det_eval as D


def box(x, y, s):
    return [x, y, x + s, y + s]


def test_iou_and_size_bin():
    assert D.iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]).round(
        3
    ).tolist() == [[1.0, 0.333, 0.0]]
    assert list(D.size_bin([5, 10, 15.9, 16, 47, 48, 500])) == [
        "<10",
        "10-16",
        "10-16",
        "16-24",
        "32-48",
        "48+",
        "48+",
    ]


def test_match_one_to_one_by_score():
    gt = [box(0, 0, 20)]
    det = [box(1, 1, 20), box(0, 0, 20)]  # both overlap, higher score takes it
    st, gi = D.match_frame(gt, [False], det, [0.6, 0.9], 0.5)
    assert list(st) == ["fp", "tp"] and list(gi) == [-1, 0]


def test_ignored_gt_is_neither_tp_nor_fp():
    gt = [box(0, 0, 20), box(100, 100, 20)]
    det = [box(100, 100, 20), box(300, 300, 20)]
    st, _ = D.match_frame(gt, [False, True], det, [0.9, 0.8], 0.5)
    assert list(st) == ["ign", "fp"]


def test_regular_preferred_over_ignored():
    gt = [box(0, 0, 20), box(2, 2, 20)]  # second is ignored but overlaps more
    st, gi = D.match_frame(gt, [False, True], [box(2, 2, 20)], [0.9], 0.5)
    assert st[0] == "tp" and gi[0] == 0


def test_ap_perfect_and_half():
    assert D.average_precision([0.9, 0.8], [1, 1], 2) == pytest.approx(1.0)
    assert D.average_precision([0.9, 0.8], [1, 0], 2) == pytest.approx(0.5)
    assert D.average_precision([0.9, 0.8], [0, 1], 2) == pytest.approx(0.25)
    assert D.average_precision([], [], 3) == 0.0


def make_labels(tmp_path):
    lab = tmp_path / "labels" / "ann"
    lab.mkdir(parents=True)
    spec = {
        "f0": [
            dict(zip("x1 y1 x2 y2".split(), box(0, 0, 40))) | dict(profile=False),
            dict(zip("x1 y1 x2 y2".split(), box(100, 0, 20))) | dict(profile=True),
            dict(zip("x1 y1 x2 y2".split(), box(200, 0, 20))) | dict(uncertain=True),
        ],
        "f1": [dict(zip("x1 y1 x2 y2".split(), box(0, 0, 60)))],
        "f2": [dict(zip("x1 y1 x2 y2".split(), box(0, 0, 60)))],  # not reviewed
    }
    for f, boxes in spec.items():
        (lab / f"{f}.json").write_text(
            json.dumps({"frame_id": f, "reviewed": f != "f2", "boxes": boxes})
        )
    pd.DataFrame(
        {
            "frame_id": ["f0", "f1", "f2"],
            "camera": ["A", "B", "B"],
            "tod": ["morning", "evening", "evening"],
        }
    ).to_csv(tmp_path / "frames.csv", index=False)
    return tmp_path / "labels", tmp_path / "frames.csv"


def test_end_to_end(tmp_path):
    labels, frames_csv = make_labels(tmp_path)
    gt, frames = D.load_labels(labels, "ann", frames_csv)
    assert len(gt) == 4 and set(frames.frame_id) == {"f0", "f1"} and gt.ignore.sum() == 1
    rows = [
        ("f0", *box(0, 0, 40), 0.9),  # TP (40 px)
        ("f0", *box(200, 0, 20), 0.8),  # matches uncertain: ignored
        ("f0", *box(500, 500, 30), 0.7),  # FP
        ("f1", *box(300, 300, 60), 0.6),  # FP; the 60 px face in f1 is missed
        ("f2", *box(0, 0, 60), 0.99),  # unreviewed frame: dropped
    ]
    preds = pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "score"])
    s, gt_m, p_m = D.evaluate(gt, preds, frames, score_thr=0.25)
    a = s[s.group == "all"].iloc[0]
    assert (a.n_gt, a.tp, a.fn, a.fp, a.n_det) == (3, 1, 2, 2, 3)
    assert a.recall == pytest.approx(1 / 3) and a.precision == pytest.approx(1 / 3)
    assert s.attrs["n_preds_dropped"] == 1 and s.attrs["n_ignored_gt"] == 1
    cam = s[s.group == "camera"].set_index("value")
    assert cam.loc["A", "recall"] == pytest.approx(0.5) and cam.loc["B", "recall"] == 0
    assert cam.loc["A", "fp"] == 1 and cam.loc["B", "fp"] == 1
    vp = s[s.group == "viewpoint"].set_index("value")
    assert vp.loc["profile", "recall"] == 0 and vp.loc["frontal", "n_gt"] == 2
    sb = s[s.group == "size_bin"].set_index("value")
    assert sb.loc["32-48", "tp"] == 1 and sb.loc["48+", "fn"] == 1 and sb.loc["16-24", "fn"] == 1
    assert sb.loc["24-32", "fp"] == 1  # the 30 px false positive
    assert a.ap50 == pytest.approx(1 / 3)  # TP first (prec 1, recall 1/3): AP = 1/3


def test_score_threshold_and_empty_frames(tmp_path):
    labels, frames_csv = make_labels(tmp_path)
    gt, frames = D.load_labels(labels, "ann", frames_csv)
    preds = pd.DataFrame(
        [("f0", *box(0, 0, 40), 0.2)], columns=["frame_id", "x1", "y1", "x2", "y2", "score"]
    )
    s, _, _ = D.evaluate(gt, preds, frames, score_thr=0.25)
    a = s[s.group == "all"].iloc[0]
    assert a.tp == 0 and a.n_det == 0 and np.isnan(a.precision)
    assert a.ap50 == pytest.approx(1 / 3)  # all-point AP still sees the low-score hit
    empty = pd.DataFrame(columns=["frame_id", "x1", "y1", "x2", "y2", "score"])
    s, _, _ = D.evaluate(gt, empty, frames)
    assert s[s.group == "all"].iloc[0].recall == 0
