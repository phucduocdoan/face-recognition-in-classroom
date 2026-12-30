import numpy as np
import pandas as pd
import pytest

from analysis.logio import random_identities, write_fake_log
from analysis.replay import (
    cached_face_stats,
    Gallery,
    LogData,
    accepted_faces,
    accepted_mask,
    face_stats,
    main,
    param_points,
    prototype_gallery,
    replay,
)
from core.confirmation import Observation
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


FAD = dict(top_k=K, tau=[0.5], hits=[3], sample_interval=[0.0])


def _fad(world, **kw):
    grid = {**FAD, **{k: [v] for k, v in kw.items()}}
    df = replay(world["gallery"], entries(world), param_points(["FAD"], grid))
    return df[(df.session == "s1") & (df.camera == "ALL")].iloc[0]


def test_fad_confirms_enrolled_after_hits_on_one_track(world):
    from analysis.replay import confirm_by_track_hits

    r = _fad(world, top_k=K)
    assert set(r.confirmed_ids.split(";")) == {"P0", "P1"}
    # no unenrolled person is confirmed, even with the loosest rule on a negative session
    df = replay(world["gallery"], entries(world), param_points(["FAD"], {**FAD, "top_k": [K]}))
    assert df[(df.session == "neg") & (df.camera == "ALL")].iloc[0].false_attendance == 0
    # hand-made observations: hits must come from one track, unknowns and untracked never count
    o = lambda t, cam, tr, lab: Observation(t, cam, tr, lab)
    obs = [o(1, "a", 1, "X"), o(2, "a", 2, "X"), o(3, "b", 1, "X"), o(4, "a", 1, "X"),
           o(5, "a", 1, "unknown"), o(6, "a", -1, "X"), o(7, "a", 1, "X")]
    assert confirm_by_track_hits(obs, 3) == {"X": 7}  # a:1 hit at t=1, 4, 7
    assert confirm_by_track_hits(obs, 4) == {}
    assert confirm_by_track_hits(obs, 1) == {"X": 1}


def test_fad_hits_and_sample_interval(world):
    n = lambda **kw: int(_fad(world, top_k=K, **kw).confirmed)
    assert n(hits=1) == 2 and n(hits=10**6) == 0
    t3, t1 = _fad(world, top_k=K, hits=3).ttc_median, _fad(world, top_k=K, hits=1).ttc_median
    assert t3 >= t1
    # one frame per 10**6 s keeps a single logged frame, so 3 hits on one track is impossible
    assert n(sample_interval=1e6) == 0
    assert _fad(world, top_k=K, sample_interval=1e6).accepted_faces < _fad(world, top_k=K).accepted_faces


def test_fad_equals_b0_acceptance_and_leaves_b_rules_alone(world):
    pts = param_points(["B0", "FAD"], dict(top_k=[K], tau=[0.5], hits=[1], sample_interval=[0.0],
                                           delta=[0.3], rho=[0.9]))
    df = replay(world["gallery"], entries(world), pts)
    s = df[(df.session == "s1") & (df.camera == "ALL")].set_index("rule")
    assert s.loc["FAD", "accepted_faces"] == s.loc["B0", "accepted_faces"]
    assert s.loc["FAD", "confirmed_ids"] == s.loc["B0", "confirmed_ids"]
    assert np.isnan(s.loc["B0", "hits"]) and s.loc["FAD", "hits"] == 1


def test_prototype_gallery_one_vector_per_identity(world):
    proto = prototype_gallery(world["gallery"])
    assert proto.index.ntotal == 4 and sorted(proto.labels) == ["P0", "P1", "P2", "P3"]


def test_unaligned_faces_dropped(world):
    lg = LogData(world["gallery"], world["tmp"] / "a", "cam_a")
    raw = pd.read_csv(world["tmp"] / "a" / "cam_a.csv")
    assert len(lg.faces) == (raw.aligned == 1).sum()
    assert len(
        LogData(world["gallery"], world["tmp"] / "a", "cam_a", keep_unaligned=True).faces
    ) == len(raw)


def test_cli_fad_with_prototypes(world, tmp_path):
    import faiss, pickle

    g = world["gallery"]
    faiss.write_index(g.index, str(tmp_path / "g.index"))
    with open(tmp_path / "g.pkl", "wb") as f:
        pickle.dump(list(g.labels), f)
    pd.DataFrame([dict(log_dir=world["tmp"] / "a", camera="cam_a", session="s1")]).to_csv(
        tmp_path / "i.csv", index=False
    )
    base = ["--mapping", str(tmp_path / "i.csv"), "--index", str(tmp_path / "g.index"),
            "--labels", str(tmp_path / "g.pkl"), "--rule", "FAD", "--tau", "0.5",
            "--hits", "2", "--sample_interval", "0", "--top_k", str(K)]
    main(base + ["--fad_prototypes", "--out", str(tmp_path / "p.csv")])
    df = pd.read_csv(tmp_path / "p.csv")
    assert set(df.rule) == {"FAD"} and df.hits.eq(2).all() and df.sample_interval.eq(0).all()
    assert set(df[df.camera == "ALL"].confirmed_ids.iloc[0].split(";")) == {"P0", "P1"}
    with pytest.raises(SystemExit):
        main(base[:-0 or None] + ["--rule", "B0,FAD", "--fad_prototypes", "--out", str(tmp_path / "x.csv")])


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


def test_cli_several_presets_equal_separate_runs(world, tmp_path):
    import faiss, pickle

    g = world["gallery"]
    faiss.write_index(g.index, str(tmp_path / "g.index"))
    with open(tmp_path / "g.pkl", "wb") as f:
        pickle.dump(list(g.labels), f)
    t = world["tmp"]
    pd.DataFrame(
        [
            dict(log_dir=t / "a", camera="cam_a", session="s1"),
            dict(log_dir=t / "n", camera="cam_n", session="neg", negative=True),
        ]
    ).to_csv(tmp_path / "index.csv", index=False)
    base = ["--mapping", str(tmp_path / "index.csv"), "--index", str(tmp_path / "g.index"),
            "--labels", str(tmp_path / "g.pkl"), "--top_k", str(K)]  # fmt: skip

    def run(name, *extra):
        main(base + list(extra) + ["--dump_accepted", str(tmp_path / f"{name}_acc.csv"),
                                   "--out", str(tmp_path / f"{name}.csv")])  # fmt: skip
        return pd.read_csv(tmp_path / f"{name}.csv"), pd.read_csv(tmp_path / f"{name}_acc.csv")

    one, one_acc = run("one", "--preset", "paper_b0,paper_b2,paper_b4", "--rule", "FAD")
    sep, sep_acc = [], []
    for i, extra in enumerate((["--preset", "paper_b0"], ["--preset", "paper_b2"],
                               ["--preset", "paper_b4"],
                               ["--rule", "FAD"])):  # fmt: skip
        d, a = run(f"s{i}", *extra)
        sep.append(d)
        sep_acc.append(a)
    sep, sep_acc = pd.concat(sep), pd.concat(sep_acc)
    assert set(one.rule) == {"B0", "B2", "B4", "FAD"}
    key = ["session", "camera", "rule"]
    pd.testing.assert_frame_equal(
        one.sort_values(key).reset_index(drop=True),
        sep.sort_values(key).reset_index(drop=True),
        check_dtype=False,
    )
    akey = ["session", "camera", "rule", "row"]
    pd.testing.assert_frame_equal(
        one_acc.sort_values(akey).reset_index(drop=True),
        sep_acc.sort_values(akey).reset_index(drop=True),
        check_dtype=False,
    )
    with pytest.raises(SystemExit):
        main(base + ["--preset", "nope", "--out", str(tmp_path / "x.csv")])


def test_fad_sampling_instants_nearest_logged_frame():
    from types import SimpleNamespace
    from analysis.replay import sampled_mask

    # logged frames every 0.2 s from 0.1 to 2.9, except 1.5 and 1.7 (no face logged there)
    ft = np.array([x for x in np.arange(0.1, 3.0, 0.2).round(6) if x not in (1.5, 1.7)])
    # two faces per frame; the first face of the frame at 1.9 is dropped as unaligned (not in clip_time)
    ct = np.repeat(ft, 2)
    keep = ~((ct == 1.9) & (np.arange(len(ct)) % 2 == 0))
    lg = SimpleNamespace(frame_times=ft, clip_time=ct[keep], time=ct[keep] + 100.0, interval=0.2)
    m = sampled_mask(lg, 1.0)
    # instants 0, 1, 2, 3: nearest frames 0.1, 0.9 (tie with 1.1: the earlier), 1.9 (tie with 2.1), 2.9
    assert sorted(set(lg.clip_time[m])) == [0.1, 0.9, 1.9, 2.9]
    assert m.sum() == 2 + 2 + 1 + 2  # all faces of a sampled frame
    # the instant 1.6 falls in the gap (nearest frames 0.3 s away) and 3.2 is past the end: no faces
    assert sorted(set(lg.clip_time[sampled_mask(lg, 1.6)])) == [0.1]
    assert sampled_mask(lg, 0).all()
    # an instant never reuses the last frame once the clip is over
    assert sampled_mask(lg, 1.0).sum() == m.sum()


def test_fad_sampling_clock_is_the_clip_clock_not_the_session_clock(world):
    lg0 = LogData(world["gallery"], world["tmp"] / "a", "cam_a", offset=0.0)
    lg1 = LogData(world["gallery"], world["tmp"] / "a", "cam_a", offset=1234.5)
    from analysis.replay import sampled_mask
    assert (sampled_mask(lg0, 5.0) == sampled_mask(lg1, 5.0)).all()


def test_accepted_dump_separates_fad_variants(world):
    pts = param_points(["B0", "FAD"], dict(top_k=[K], tau=[0.5], hits=[2, 3], sample_interval=[0.0, 5.0]))
    acc = []
    replay(world["gallery"], entries(world), pts, accepted_out=acc)
    t = pd.concat(acc, ignore_index=True)
    fad = t[t.rule == "FAD"]
    assert set(zip(fad.hits, fad.sample_interval, fad.fad_prototypes)) == {(2, 0, 0), (2, 5, 0), (3, 0, 0), (3, 5, 0)}
    assert t[t.rule == "B0"][["hits", "sample_interval", "fad_prototypes"]].isna().all().all()
    acc = []
    replay(prototype_gallery(world["gallery"]), entries(world), pts[-1:], accepted_out=acc)
    assert (pd.concat(acc).fad_prototypes == 1).all()


def test_stats_cache_is_bit_identical_and_keyed_on_content(tmp_path, monkeypatch):
    emb = random_identities(20, seed=3).astype(np.float32)
    g = Gallery.from_arrays(random_identities(30, seed=1), [f"P{i % 3}" for i in range(30)])
    plain = {v: face_stats(g, emb, 5, v) for v in ("k", "candidate")}
    monkeypatch.setenv("REPLAY_STATS_CACHE", str(tmp_path / "cache"))
    cached_face_stats(g, emb, 5)  # miss: saves both vote norms
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2
    monkeypatch.setattr(g, "search", lambda *a, **kw: pytest.fail("searched again"))
    for v, want in plain.items():
        got = cached_face_stats(g, emb, 5, v)
        assert got["cand"].dtype == object
        for name in want:
            assert got[name].dtype == want[name].dtype and np.array_equal(got[name], want[name])
    other = Gallery.from_arrays(random_identities(30, seed=2), [f"P{i % 3}" for i in range(30)])
    cached_face_stats(other, emb, 5)  # another gallery: new entries
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 4
