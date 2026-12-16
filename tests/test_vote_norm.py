"""The normalised vote (vote_norm = candidate: count / min(K, vectors of the candidate)) is a variant of the
decision rule that must never be mixed with the default (vote_norm = k: count / K): decide, replay, audit,
probes and statistics all keep the two apart, and the default path is unchanged."""
import numpy as np
import pandas as pd
import pytest

from analysis import audit_confirmations as A
from analysis import probes as P
from analysis import stats
from analysis.logio import random_identities, write_fake_log
from analysis.replay import Gallery, LogData, accepted_faces, param_points, replay
from config.settings import PRESETS, RecognitionConfig, config_from_preset, parse_args, recognition_config_from_args
from core.decision import UNKNOWN, decide

K = 5


# ---------------------------------------------------------------- decide
def test_decide_default_is_count_over_k_and_candidate_is_over_gallery_size():
    nb = [("a", 0.9)] * 3 + [("b", 0.1)] * 2
    d = decide(nb, 0.5, 0.1, 0.8)
    assert d.vote_ratio == pytest.approx(0.6) and d.label == UNKNOWN
    assert decide(nb, 0.5, 0.1, 0.8, "k") == d
    n = decide(nb, 0.5, 0.1, 0.8, "candidate", {"a": 3, "b": 40})
    assert n.vote_ratio == pytest.approx(1.0) and n.label == "a"
    assert (n.candidate, n.score, n.second_score) == (d.candidate, d.score, d.second_score)  # only the vote moves
    # with at least K vectors the two are the same number
    assert decide(nb, 0.5, 0.1, 0.8, "candidate", {"a": 5, "b": 9}).vote_ratio == pytest.approx(0.6)
    assert decide(nb, 0.5, 0.1, 0.8, "candidate", {"a": 500}).vote_ratio == pytest.approx(0.6)


def test_decide_candidate_needs_counts_and_a_known_norm():
    nb = [("a", 0.9)] * 5
    with pytest.raises(ValueError):
        decide(nb, 0.5, 0.1, 0.8, "candidate")
    with pytest.raises(ValueError):
        decide(nb, 0.5, 0.1, 0.8, "candidate", {"b": 3})
    with pytest.raises(ValueError):
        decide(nb, 0.5, 0.1, 0.8, "nope", {"a": 3})


# ---------------------------------------------------------------- replay
@pytest.fixture()
def world(tmp_path):
    ids = random_identities(6, seed=11)
    emb = np.concatenate([np.repeat(ids[i:i + 1], n, axis=0) for i, n in enumerate((30, 3, 30, 30))])
    emb = emb + 0.1 * np.random.default_rng(2).standard_normal(emb.shape) / 22
    labels = [f"P{i}" for i, n in enumerate((30, 3, 30, 30)) for _ in range(n)]  # P1 has 3 vectors: below rho * K
    ta = write_fake_log(tmp_path / "a", "cam_a", ids[:2], n_tracks=4, noise=0.3, seed=3)
    return dict(gallery=Gallery.from_arrays(emb, labels), tmp=tmp_path, truth=ta)


def entries(w):
    return [dict(log_dir=w["tmp"] / "a", camera="cam_a", session="s1", negative=False)]


GRID = dict(top_k=[K], tau=[0.5], delta=[0.1], rho=[0.8], n_min=[1, 3], min_gap=[0.0])


def run(w, rules, grid=GRID, **kw):
    acc = []
    df = replay(w["gallery"], entries(w), param_points(rules, grid), accepted_out=acc, **kw)
    return df[df.camera == "ALL"], pd.concat(acc, ignore_index=True)


def test_gallery_label_counts(world):
    assert world["gallery"].label_counts == {"P0": 30, "P1": 3, "P2": 30, "P3": 30}


def test_candidate_vote_confirms_the_small_identity_and_the_default_does_not(world):
    df, acc = run(world, ["B2", "B4"], {**GRID, "vote_norm": ["k", "candidate"]})
    assert set(df.vote_norm) == {"k", "candidate"} and set(acc.vote_norm) == {"k", "candidate"}
    for rule in ("B2", "B4"):
        k = df[(df.rule == rule) & (df.vote_norm == "k") & (df.n_min.fillna(1) == 1)].iloc[0]
        c = df[(df.rule == rule) & (df.vote_norm == "candidate") & (df.n_min.fillna(1) == 1)].iloc[0]
        assert set(k.confirmed_ids.split(";")) == {"P0"}  # 3 of 5 neighbours: vote 0.6 < 0.8, the floor
        assert set(c.confirmed_ids.split(";")) == {"P0", "P1"}
    # the accepted faces of P0 (30 vectors >= K) are the same under both; vote ratios agree there
    a = acc[(acc.rule == "B2")]
    p0k = a[(a.vote_norm == "k") & (a.label == "P0")].set_index(["camera", "row"]).vote_ratio
    p0c = a[(a.vote_norm == "candidate") & (a.label == "P0")].set_index(["camera", "row"]).vote_ratio
    pd.testing.assert_series_equal(p0k.sort_index(), p0c.sort_index())
    assert set(a[(a.vote_norm == "k")].label) == {"P0"} and "P1" in set(a[(a.vote_norm == "candidate")].label)
    assert a[(a.vote_norm == "candidate") & (a.label == "P1")].vote_ratio.eq(1.0).all()


def test_default_path_is_unchanged_and_labelled_k(world):
    plain, plain_acc = run(world, ["B2", "B4"])
    explicit, explicit_acc = run(world, ["B2", "B4"], {**GRID, "vote_norm": ["k"]})
    assert set(plain.vote_norm) == {"k"} and set(plain_acc.vote_norm) == {"k"}
    pd.testing.assert_frame_equal(plain, explicit)
    pd.testing.assert_frame_equal(plain_acc, explicit_acc)
    assert all("vote_norm" not in p for _, p in param_points(["B2", "B4"], GRID))  # the points are the old dicts
    # the rules that do not use the vote cannot claim a variant
    pts = param_points(["B0", "B1", "FAD"], {**GRID, "tau": [0.5], "hits": [2], "sample_interval": [0.0],
                                              "vote_norm": ["k", "candidate"]})
    assert len(pts) == 3
    df, _ = run(world, ["B0", "B2"], {**GRID, "vote_norm": ["candidate"]})
    assert df.set_index("rule").vote_norm.to_dict() == {"B0": "k", "B2": "candidate"}


def test_unknown_vote_norm_is_refused(world):
    with pytest.raises(ValueError):
        param_points(["B2"], {**GRID, "vote_norm": ["bogus"]})


def test_candidate_stats_cached_apart_from_default(world):
    lg = LogData(world["gallery"], world["tmp"] / "a", "cam_a")
    k, c = lg.stats(K), lg.stats(K, "candidate")
    assert k is lg.stats(K) and c is lg.stats(K, "candidate") and k is not c
    np.testing.assert_array_equal(k["score"], c["score"])
    assert (c["vote"] >= k["vote"]).all() and (c["vote"] > k["vote"]).any()
    assert len(accepted_faces(lg, "s", "B2", dict(top_k=K, tau=0.5, delta=0.1, rho=0.8, vote_norm="candidate"))) > \
        len(accepted_faces(lg, "s", "B2", dict(top_k=K, tau=0.5, delta=0.1, rho=0.8)))


def test_replay_cli_vote_norm_and_presets(world, tmp_path):
    import faiss
    import pickle
    from analysis.replay import main
    g = world["gallery"]
    faiss.write_index(g.index, str(tmp_path / "g.index"))
    with open(tmp_path / "g.pkl", "wb") as f:
        pickle.dump(list(g.labels), f)
    pd.DataFrame([dict(log_dir=world["tmp"] / "a", camera="cam_a", session="s1")]).to_csv(tmp_path / "i.csv", index=False)
    base = ["--mapping", str(tmp_path / "i.csv"), "--index", str(tmp_path / "g.index"), "--labels", str(tmp_path / "g.pkl"),
            "--top_k", str(K), "--tau", "0.5", "--delta", "0.1"]
    main(base + ["--preset", "conf_b4_n3_vn", "--out", str(tmp_path / "vn.csv"), "--dump_accepted", str(tmp_path / "vn_acc.csv")])
    main(base + ["--preset", "conf_b4_n3", "--out", str(tmp_path / "k.csv")])
    main(base + ["--preset", "conf_b4_n3", "--vote_norm", "candidate", "--out", str(tmp_path / "o.csv")])
    vn, k, o = (pd.read_csv(tmp_path / f"{n}.csv") for n in ("vn", "k", "o"))
    assert set(vn.vote_norm) == {"candidate"} and set(k.vote_norm) == {"k"}
    pd.testing.assert_frame_equal(vn, o)  # the preset and the option are the same thing
    assert set(pd.read_csv(tmp_path / "vn_acc.csv").vote_norm) == {"candidate"}
    assert set(vn[vn.camera == "ALL"].confirmed_ids.iloc[0].split(";")) >= set(k[k.camera == "ALL"].confirmed_ids.iloc[0].split(";"))
    with pytest.raises(SystemExit):
        main(base + ["--vote_norm", "bogus", "--out", str(tmp_path / "x.csv")])


# ---------------------------------------------------------------- audit, stats, probes keep the variants apart
LAB = {("d1", "c1", 1): ("empty", "P01"), ("d1", "c1", 2): ("empty", "P02")}


def acc_rows(vote_norm, rows):
    return pd.DataFrame([dict(session="X|d1", camera="c1", row=r, track_id=t, time=tm, label=l, rule="B2", tau=0.62,
                              vote_norm=vote_norm) for r, t, tm, l in rows])


def test_audit_keeps_the_variants_apart():
    # same session, same faces except that the normalised variant also accepts a wrong-track face of P01
    a = pd.concat([acc_rows("k", [(1, 1, 1.0, "P01")]),
                   acc_rows("candidate", [(2, 2, 0.5, "P01"), (1, 1, 1.0, "P01")])], ignore_index=True)
    r = A.audit(a, LAB).set_index("vote_norm")
    assert r.loc["k", "verdict"] == "correct" and r.loc["candidate", "verdict"] == "wrong"  # first face rule per variant
    assert "vote_norm" in A.variant_columns(a)
    full = A.audit(a, LAB)
    s = A.summarize(full)
    assert set(s.vote_norm) == {"k", "candidate"} and (s.confirmations == 1).all()


def replay_rows(vote_norm, conf, **extra):
    d = dict(session="X|s1", camera="ALL", rule="B2", negative=False, faces=0, accepted_faces=0, tau=0.62,
             confirmed_ids=";".join(conf), ttc_by_id=";".join(f"{c}@1.00" for c in conf), **extra)
    if vote_norm is not None:
        d["vote_norm"] = vote_norm
    return d


def test_stats_selects_the_variant_by_name_and_defaults_to_k():
    truth = pd.DataFrame([dict(session="X|s1", identity=i, present=1) for i in ("X01", "X02")])
    rep = pd.DataFrame([replay_rows("k", ["X01"]), replay_rows("candidate", ["X01", "X02"])])
    assert list(stats.select_rows(rep, {"rule": "B2"}).confirmed_ids) == ["X01"]  # no vote_norm named: k
    assert list(stats.select_rows(rep, {"rule": "B2", "vote_norm": "k"}).confirmed_ids) == ["X01"]
    assert list(stats.select_rows(rep, {"rule": "B2", "vote_norm": "candidate"}).confirmed_ids) == ["X01;X02"]
    res = stats.analyze(rep, truth, [("B2", {"rule": "B2"}), ("B2vn", {"rule": "B2", "vote_norm": "candidate"})],
                        n_boot=20, cluster_by="identity")
    m = res["metrics"].query("metric == 'recall_roster'").set_index("rule").estimate
    assert m["B2"] == pytest.approx(0.5) and m["B2vn"] == pytest.approx(1.0)
    # replay tables of before the variant (no column) and blank / NaN values are all k
    old = pd.DataFrame([replay_rows(None, ["X01"])])
    assert len(stats.select_rows(old, {"rule": "B2"})) == 1 and len(stats.select_rows(old, {"vote_norm": "k"})) == 1
    with pytest.raises(ValueError):
        stats.select_rows(old, {"rule": "B2", "vote_norm": "candidate"})
    blank = pd.DataFrame([replay_rows(np.nan, ["X01"]), replay_rows("candidate", ["X01", "X02"])])
    assert list(stats.select_rows(blank, {"rule": "B2"}).confirmed_ids) == ["X01"]


def test_stats_audit_rows_apply_only_to_their_variant():
    truth = pd.DataFrame([dict(session="X|s1", identity=i, present=1) for i in ("X01", "X02")])
    rep = pd.DataFrame([replay_rows("k", ["X01", "X02"]), replay_rows("candidate", ["X01", "X02"])])
    aud = pd.DataFrame([dict(session="X|s1", identity="X02", rule="B2", tau=0.62, vote_norm="candidate")])
    res = stats.analyze(rep, truth, [("B2", {"rule": "B2"}), ("B2vn", {"rule": "B2", "vote_norm": "candidate"})],
                        audit=aud, n_boot=20, cluster_by="identity")
    m = res["metrics"].query("metric == 'recall_id'").set_index("rule").estimate
    assert m["B2"] == pytest.approx(1.0) and m["B2vn"] == pytest.approx(0.5)


def test_probes_keep_the_variants_apart():
    labels = {("t1", "c1", 1): ("", "X01"), ("t1", "c1", 3): ("", "X90")}
    log = pd.DataFrame(dict(track_id=[1, 1, 3], aligned=[1, 1, 1]))
    mapping = pd.DataFrame(dict(log_dir=["d/t1"], camera=["c1"], session=["X|t1"], offset_sec=0.0))
    base = dict(camera="c1", rule="B2", tau=0.62, delta=0.2, rho=0.8, top_k=200, session="X|t1", **{"class": "X"})
    acc = pd.concat([
        pd.DataFrame([dict(row=0, time=1.0, label="X01", track_id=1, vote_norm="k", **base)]),
        pd.DataFrame([dict(row=r, time=t, label="X01", track_id=tid, vote_norm="candidate", **base)
                      for r, t, tid in ((0, 1.0, 1), (1, 2.0, 1), (2, 0.5, 3))])], ignore_index=True)
    rep = pd.DataFrame([dict(session="X|t1", camera="ALL", vote_norm=v, ttc_by_id="", **{k: x for k, x in base.items()
                        if k not in ("camera", "session")}) for v in ("k", "candidate")])
    fr, pr = P.run(acc, rep, labels, {"X01"}, mapping, 20, lambda d, c: log)
    assert set(fr.vote_norm) == {"k", "candidate"}
    t = fr[(fr["class"] == "X") & (fr.metric == "TPIR")].set_index("vote_norm").estimate
    assert t["k"] == pytest.approx(0.5) and t["candidate"] == pytest.approx(1.0)
    f = fr[(fr["class"] == "X") & (fr.metric == "FPIR")].set_index("vote_norm").estimate
    assert f["k"] == 0.0 and f["candidate"] == 1.0


# ---------------------------------------------------------------- presets, settings, runner
def test_presets_and_online_refusal():
    for name, rule, n_min in (("conf_b4_n3_vn", "B4", 3), ("conf_b2_vn", "B2", None)):
        p = PRESETS[name]
        assert p["vote_norm"] == "candidate" and p["rule"] == rule and p.get("n_min") == n_min
        assert (p["tau"], p["delta"], p["rho"], p["top_k"], p.get("min_gap", 0.0)) == (0.62, 0.20, 0.8, 200, 0.0)
        with pytest.raises(ValueError, match="offline replay only"):
            config_from_preset(name)
        with pytest.raises(ValueError, match="offline replay only"):
            recognition_config_from_args(parse_args_of(["--preset", name]))
    assert all("vote_norm" not in PRESETS[n] for n in PRESETS if not n.endswith("_vn"))  # nothing else changed
    assert RecognitionConfig().vote_norm == "k" and config_from_preset("conf_b4_n3").vote_norm == "k"
    assert recognition_config_from_args(parse_args_of(["--vote_norm", "k"])).vote_norm == "k"
    with pytest.raises(ValueError):
        recognition_config_from_args(parse_args_of(["--preset", "paper_b2", "--vote_norm", "candidate"]))


def parse_args_of(argv):
    import argparse
    from config.settings import add_recognition_args
    ap = argparse.ArgumentParser()
    add_recognition_args(ap)
    return ap.parse_args(argv)


def test_runner_specs_and_presets():
    import scripts.run_confirmatory as RC
    s = RC.rule_specs()
    assert s[0].startswith("B4n3vn:") and "vote_norm=candidate" in s[0]  # the primary rule is the reference
    assert RC.PRIMARY == "conf_b4_n3_vn" and PRESETS[RC.PRIMARY]["vote_norm"] == "candidate"
    vn = [x for x in s if "vote_norm=candidate" in x]
    assert [x.split(":")[0] for x in vn] == ["B4n3vn", "B2vn"] and s[-2:] == [x for x in s if x.split(":")[0] in ("B4n3", "B2vn")]
    assert "vote_norm=candidate" in dict(RC.RULES)["B4n3vn"] and "n_min=3" in dict(RC.RULES)["B4n3vn"]
    assert "vote_norm=candidate" not in dict(RC.RULES)["B4n3"] and "vote_norm=candidate" not in dict(RC.RULES)["B2"]
    assert sum("vote_norm=candidate" in x for x in RC.rule_specs(baseline=True)) == 1  # baselines: the primary rule
    assert [x.split(":")[0] for x in RC.rule_specs(which="primary")][-2:] == ["B4n3", "B2vn"]
    assert [x.split(":")[0] for x in RC.rule_specs(which="primary")][:2] == ["B4n3vn", "B2"]
    assert all(p in PRESETS for _, p in RC.SECONDARY_PRESETS)
