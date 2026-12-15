import numpy as np
import pandas as pd
import pytest

from analysis.logio import random_identities, write_fake_log
from analysis.replay import (
    Gallery,
    LogData,
    accepted_faces,
    accepted_mask,
    face_stats,
    main,
    param_points,
    replay,
)
from core.decision import UNKNOWN, decide

K = 5


@pytest.fixture()
def world(tmp_path):
    ids = random_identities(6, seed=1)
    gal_emb = (
        np.repeat(ids[:4], 30, axis=0)
        + 0.1 * np.random.default_rng(2).standard_normal((120, 512)) / 22
    )
    gal_labels = [f"P{i}" for i in range(4) for _ in range(30)]
    gallery = Gallery.from_arrays(gal_emb, gal_labels)
    # camera a: identities 0,1 (enrolled); camera b: identities 0 and 5 (not enrolled)
    ta = write_fake_log(tmp_path / "a", "cam_a", ids[:2], n_tracks=4, noise=0.3, seed=3)
    tb = write_fake_log(tmp_path / "b", "cam_b", ids[[0, 5]], n_tracks=4, noise=0.3, seed=4)
    neg = write_fake_log(tmp_path / "n", "cam_n", ids[4:], n_tracks=4, noise=0.3, seed=5)
    return dict(ids=ids, gallery=gallery, tmp=tmp_path, truth_a=ta, truth_b=tb, neg=neg)


def entries(w, neg=False):
    t = w["tmp"]
    return [
        dict(log_dir=t / "a", camera="cam_a", session="s1", negative=False),
        dict(log_dir=t / "b", camera="cam_b", session="s1", negative=False),
        dict(log_dir=t / "n", camera="cam_n", session="neg", negative=True),
    ]


def test_accept_matches_decide(world):
    lg = LogData(world["gallery"], world["tmp"] / "a", "cam_a")
    st = lg.stats(K)
    scores, labels = world["gallery"].search(lg.emb, K)
    for tau, delta, rho in [(0.3, 0.0, 0.0), (0.5, 0.1, 0.6), (0.62, 0.2, 0.8), (0.9, 0.0, 1.0)]:
        mask = accepted_mask(st, tau, delta, rho)
        for i in range(len(lg.emb)):
            d = decide(list(zip(labels[i], scores[i])), tau, delta, rho)
            assert (d.label != UNKNOWN) == bool(mask[i])
            if mask[i]:
                assert d.label == st["cand"][i]


def test_accepted_faces_dump(world):
    pts = param_points(["B2"], dict(top_k=[K], tau=[0.5], delta=[0.1], rho=[0.6]))
    acc = []
    df = replay(world["gallery"], entries(world), pts, accepted_out=acc)
    t = pd.concat(acc, ignore_index=True)
    per_cam = df[df.camera != "ALL"].set_index("camera")
    for cam, g in t.groupby("camera"):
        assert len(g) == per_cam.loc[cam, "accepted_faces"]
    assert set(t.label) == {"P0", "P1"} and (t.rule == "B2").all()
    # rows point back at the csv: frame and track agree, and the best label is the true identity
    raw = pd.read_csv(world["tmp"] / "a" / "cam_a.csv")
    ta = t[t.camera == "cam_a"]
    assert (raw.loc[ta.row, "frame"].to_numpy() == ta.frame.to_numpy()).all()
    assert (raw.loc[ta.row, "track_id"].to_numpy() == ta.track_id.to_numpy()).all()
    truth = world["truth_a"][ta.row.to_numpy()]
    assert (ta.label.to_numpy() == np.array([f"P{i}" for i in truth])).all()
    lg = LogData(world["gallery"], world["tmp"] / "a", "cam_a")
    assert len(accepted_faces(lg, "s", "B0", dict(top_k=K, tau=0.5, delta=0.1, rho=0.6))) >= len(ta)


def test_b2_confirms_enrolled_and_not_unknown_person(world):
    pts = param_points(["B2"], dict(top_k=[K], tau=[0.5], delta=[0.1], rho=[0.6]))
    df = replay(world["gallery"], entries(world), pts)
    s1 = df[(df.session == "s1") & (df.camera == "ALL")].iloc[0]
    assert set(s1.confirmed_ids.split(";")) == {"P0", "P1"}
    # per-session union: P1 is only on cam_a, P0 on both; session ALL faces = sum of cameras
    assert s1.faces == df[(df.session == "s1") & (df.camera != "ALL")].faces.sum()
    neg = df[(df.session == "neg") & (df.camera == "ALL")].iloc[0]
    assert neg.false_attendance == 0 and neg.fpir == 0.0
    assert np.isnan(s1.fpir)


def test_negative_session_with_loose_threshold_accepts_faces(world):
    pts = param_points(["B0"], dict(top_k=[K], tau=[-1.0]))
    df = replay(world["gallery"], entries(world), pts)
    neg = df[(df.session == "neg") & (df.camera == "ALL")].iloc[0]
    assert neg.fpir == 1.0 and neg.false_attendance > 0


def test_union_over_cameras_time_to_confirm(world):
    pts = param_points(["B2"], dict(top_k=[K], tau=[0.5], delta=[0.1], rho=[0.6]))
    df = replay(world["gallery"], entries(world), pts)
    rows = df[df.session == "s1"].set_index("camera")

    def parse(s):
        return {k: float(v) for k, v in (x.split("@") for x in s.split(";"))}

    t, t_a = parse(rows.loc["ALL", "ttc_by_id"]), parse(rows.loc["cam_a", "ttc_by_id"])
    assert t["P0"] <= t_a["P0"]


def test_b4_needs_more_recognitions_than_b2(world):
    grid = dict(top_k=[K], tau=[0.5], delta=[0.1], rho=[0.6], n_min=[1, 3, 1000], min_gap=[0.0])
    df = replay(world["gallery"], entries(world), param_points(["B4"], grid))
    s1 = df[(df.session == "s1") & (df.camera == "ALL")].set_index("n_min")
    assert s1.loc[1, "confirmed"] == 2 and s1.loc[1000, "confirmed"] == 0
    assert s1.loc[3, "ttc_median"] >= s1.loc[1, "ttc_median"]


def test_b3_track_time(world):
    grid = dict(top_k=[K], tau=[0.5], delta=[0.1], rho=[0.6], d_min=[0.0, 1.0, 1e6])
    df = replay(world["gallery"], entries(world), param_points(["B3"], grid))
    s1 = df[(df.session == "s1") & (df.camera == "ALL")].set_index("d_min")
    assert s1.loc[1.0, "confirmed"] >= 1 and s1.loc[1e6, "confirmed"] == 0
    assert s1.loc[1.0, "ttc_median"] >= 0


def test_grid_dedups_unused_params():
    pts = param_points(
        ["B0", "B2"],
        dict(
            top_k=[200],
            tau=[0.6, 0.7],
            delta=[0, 0.1],
            rho=[0, 0.8],
            d_min=[1],
            n_min=[1],
            min_gap=[0],
        ),
    )
    assert sum(r == "B0" for r, _ in pts) == 2 and sum(r == "B2" for r, _ in pts) == 8


def test_unaligned_faces_dropped(world):
    lg = LogData(world["gallery"], world["tmp"] / "a", "cam_a")
    raw = pd.read_csv(world["tmp"] / "a" / "cam_a.csv")
    assert len(lg.faces) == (raw.aligned == 1).sum()
    assert len(
        LogData(world["gallery"], world["tmp"] / "a", "cam_a", keep_unaligned=True).faces
    ) == len(raw)


def test_cli_with_mapping_and_files(world, tmp_path):
    import faiss, pickle

    g = world["gallery"]
    faiss.write_index(g.index, str(tmp_path / "g.index"))
    with open(tmp_path / "g.pkl", "wb") as f:
        pickle.dump(list(g.labels), f)
    t = world["tmp"]
    pd.DataFrame(
        [
            dict(log_dir=t / "a", camera="cam_a", session="s1"),
            dict(log_dir=t / "b", camera="cam_b", session="s1"),
            dict(log_dir=t / "n", camera="cam_n", session="neg", negative=True),
        ]
    ).to_csv(tmp_path / "index.csv", index=False)
    out = tmp_path / "o" / "r.csv"
    main(
        [
            "--dump_accepted",
            str(tmp_path / "o" / "acc.csv"),
            "--mapping",
            str(tmp_path / "index.csv"),
            "--index",
            str(tmp_path / "g.index"),
            "--labels",
            str(tmp_path / "g.pkl"),
            "--rule",
            "B0,B2",
            "--tau",
            "0.5,0.6",
            "--delta",
            "0.1",
            "--rho",
            "0.6",
            "--top_k",
            str(K),
            "--out",
            str(out),
        ]
    )
    df = pd.read_csv(out)
    assert set(df.rule) == {"B0", "B2"} and len(df.session.unique()) == 2
    assert len(df[df.camera == "ALL"]) == 2 * 2 * 2
