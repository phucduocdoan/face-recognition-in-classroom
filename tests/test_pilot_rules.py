"""analysis.pilot_rules on synthetic data."""
import numpy as np
import pytest

from analysis import pilot_rules as pr
from analysis import replay as rp


def test_gap_count_and_union():
    n, t = pr.gap_count(np.array([0.0, 0.5, 2.0, 2.1, 5.0]), 2)
    assert n == 3 and t.tolist() == [0.0, 2.0, 5.0]
    assert pr.gap_count(np.array([0.0, 0.5]), 0)[0] == 2
    assert pr.union(np.array([0.0, 0.1, 5.0]), 1.0).tolist() == pytest.approx([1.0, 1.1, 2.1])


def test_probe_carries_label_within_a_track_only():
    stats = dict(cand=np.array(["a", "a", "a", "a"]))
    p = pr.Probe(stats, np.array([1, 1, 2, 1]), np.array([0.0, 1.0, 2.0, 3.0]))
    acc = np.array([True, False, False, False])  # order (track, time): 0 s, 1 s, 3 s, 2 s
    assert p.carried(acc)["a"].tolist() == [0.0, 1.0, 3.0]


def test_truth_and_paired_table():
    class Log:
        def __init__(self, camera, track):
            self.camera, self.track = camera, np.array(track)

    truth = pr.truth_of({"T07": [Log("c", [1, 1])]}, {("c", 1): "a", ("c", 2): "b"}, {"a", "b"})
    assert dict(zip(truth.identity, truth.present)) == {"a": 1, "b": 0}  # b has no face in the log
    good = dict(b2={("T07", "a"): 1.0, ("T07", "b"): 2.0}, b0={("T07", "a"): 4.0})
    row = pr.paired_table(good, "b2").set_index("session").loc["T07"]
    assert (row.pairs, row.median_diff, row.b2_earlier) == (1, 3.0, 1)


def test_fill():
    assert pr.fill("x {{a}} y", dict(a=lambda: "1")) == "x 1 y"
    with pytest.raises(KeyError):
        pr.fill("{{b}}", {})


def test_frozen_point_uses_the_frozen_gallery(monkeypatch):
    g = rp.Gallery.from_arrays(np.eye(2, dtype=np.float32), ["C1|1", "C1|2"])
    monkeypatch.setattr(pr, "gallery_m", lambda: g)
    assert pr.roc_gallery("A", "frozen_B2") is g
    assert ("A", "frozen_B2") in pr.roc_runs()
