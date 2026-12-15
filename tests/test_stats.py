"""Tests for analysis.stats on synthetic replay output."""

import numpy as np
import pandas as pd
import pytest

from analysis import stats


def replay_rows(rule, sessions, **extra):
    """sessions: {name: (confirmed {id: ttc}, negative, faces, accepted)} -> replay-like frame."""
    rows = []
    for s, (conf, neg, faces, acc) in sessions.items():
        rows.append(dict(
            session=s, camera="ALL", rule=rule, negative=neg, faces=faces, accepted_faces=acc,
            confirmed_ids=";".join(conf), ttc_by_id=";".join(f"{k}@{v:.2f}" for k, v in conf.items()),
            **extra,
        ))  # fmt: skip
    return pd.DataFrame(rows)


def truth_rows(sessions):
    """sessions: {name: (present ids, absent ids)}."""
    return pd.DataFrame(
        [dict(session=s, identity=i, present=int(p)) for s, (pr, ab) in sessions.items()
         for ids, p in ((pr, True), (ab, False)) for i in ids]
    )  # fmt: skip


def test_counts_and_both_precision_definitions():
    # 12 present, 10 confirmed (one of them from someone else's track), 9 correct for real
    present = [f"p{i}" for i in range(12)]
    conf = {f"p{i}": 1.0 + i for i in range(10)}
    rep = replay_rows("B1", {"s1": (conf, False, 0, 0)})
    truth = truth_rows({"s1": (present, [])})
    audit = pd.DataFrame([dict(session="s1", identity="p3")])
    res = stats.analyze(rep, truth, [("B1", {"rule": "B1"})], audit=audit, n_boot=50)
    m = res["metrics"].set_index("metric")["estimate"]
    assert m["precision_roster"] == 1.0 and m["recall_roster"] == pytest.approx(10 / 12)
    assert m["precision_id"] == pytest.approx(9 / 10) and m["recall_id"] == pytest.approx(9 / 12)
    assert m["f1_id"] == pytest.approx(2 * 9 / (2 * 9 + 1 + 3))  # 0.818
    assert res["zero_events"].set_index("category").loc["wrong_identity", "n_events"] == 1


def test_cluster_ci_wider_than_independence_ci():
    # 20 clusters x 10 students; a cluster is either fully confirmed or not at all
    sess, tr = {}, {}
    for c in range(20):
        ids = [f"c{c}_{i}" for i in range(10)]
        sess[f"s{c}"] = ({i: 1.0 for i in ids} if c % 2 == 0 else {}, False, 0, 0)
        tr[f"s{c}"] = (ids, [])
    res = stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=1000, seed=1)
    r = res["metrics"].set_index("metric").loc["recall_roster"]
    assert r["estimate"] == pytest.approx(0.5)
    assert (r["ci_hi"] - r["ci_lo"]) > 2 * (r["naive_hi"] - r["naive_lo"])


def test_seed_is_deterministic_and_paired_diff():
    rng = np.random.default_rng(0)
    sa, sb, tr = {}, {}, {}
    for c in range(12):
        ids = [f"c{c}_{i}" for i in range(5)]
        tr[f"s{c}"] = (ids, [])
        sa[f"s{c}"] = ({i: 5.0 + rng.random() for i in ids[:3]}, False, 0, 0)
        sb[f"s{c}"] = ({i: 2.0 + rng.random() for i in ids[:4]}, False, 0, 0)
    rep = pd.concat([replay_rows("B0", sa), replay_rows("B2", sb)])
    specs = [("B0", {"rule": "B0"}), ("B2", {"rule": "B2"})]
    r1 = stats.analyze(rep, truth_rows(tr), specs, n_boot=300, seed=7)
    r2 = stats.analyze(rep, truth_rows(tr), specs, n_boot=300, seed=7)
    r3 = stats.analyze(rep, truth_rows(tr), specs, n_boot=300, seed=8)
    pd.testing.assert_frame_equal(r1["diffs"], r2["diffs"])
    assert (
        r1["ttc"][["ci_lo", "ci_hi"]].to_numpy() != r3["ttc"][["ci_lo", "ci_hi"]].to_numpy()
    ).any()
    d = r1["diffs"].set_index("metric").loc["recall_roster"]
    assert d["diff"] == pytest.approx(4 / 5 - 3 / 5) and d["ci_excludes_0"]
    t = r1["ttc"].iloc[0]
    assert t["n_pairs"] == 36 and -4.0 < t["median_diff"] < -2.0 and t["ci_hi"] < 0


def test_zero_events_cluster_bound_and_known_absent():
    sess, tr = {}, {}
    for c in range(5):
        sess[f"n{c}"] = ({}, True, 1000, 0)
    sess["c"] = ({"a": 3.0}, False, 0, 0)
    tr["c"] = (["a"], ["b", "d"])
    res = stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=20)
    z = res["zero_events"].set_index("category")
    assert z.loc["unknown_people", "n_events"] == 0 and z.loc["unknown_people", "n_clusters"] == 5
    assert z.loc["unknown_people", "cluster_upper"] == pytest.approx(1 - 0.05 ** (1 / 5))
    assert z.loc["unknown_people", "rule_of_three_clusters"] == pytest.approx(0.6)
    assert z.loc["known_absent", "n_units"] == 2 and z.loc["known_absent", "n_events"] == 0
    assert z.loc["known_absent", "bound_unit"].startswith("clusters")
    f = res["metrics"].set_index("metric").loc["fpir"]
    assert f["estimate"] == 0.0 and not np.isnan(f["ci_lo"])


def test_zero_confirmations_with_empty_truth_gives_zero_rows_and_cis():
    sess = {f"n{c}": ({}, True, 1000 * (c + 1), 0) for c in range(4)}
    rep = pd.concat([replay_rows("B0", sess, tau=0.74), replay_rows("B2", sess, tau=0.62)])
    empty = pd.DataFrame(columns=["session", "identity", "present", "cluster"])
    res = stats.analyze(
        rep, empty, [("B0", {"rule": "B0"}), ("B2", {"rule": "B2"})], n_boot=50
    )
    m = res["metrics"].set_index(["rule", "metric"])
    for rule in ("B0", "B2"):
        f = m.loc[(rule, "fpir")]
        assert f["estimate"] == 0.0 and f["ci_lo"] == 0.0 and f["ci_hi"] == 0.0
    z = res["zero_events"].set_index(["rule", "category"])
    assert z.loc[("B0", "unknown_people"), "n_events"] == 0
    assert z.loc[("B0", "unknown_people"), "n_clusters"] == 4
    assert z.loc[("B0", "unknown_people"), "cluster_upper"] == pytest.approx(1 - 0.05 ** (1 / 4))
    assert res["ttc"].loc[0, "n_pairs"] == 0
    assert (res["coverage"]["coverage"].isna() | (res["coverage"]["coverage"] == 0)).all()


def test_zero_confirmations_cli_with_empty_truth_file(tmp_path):
    sess = {f"n{c}": ({}, True, 500, 0) for c in range(3)}
    replay_rows("B0", sess, tau=0.74).to_csv(tmp_path / "r.csv", index=False)
    (tmp_path / "t.csv").write_text("session,identity,present,cluster\n")
    stats.main(["--replay", str(tmp_path / "r.csv"), "--truth", str(tmp_path / "t.csv"),
                "--rule", "B0:rule=B0", "--n_boot", "30", "--out_dir", str(tmp_path / "o")])  # fmt: skip
    assert (tmp_path / "o" / "metrics.csv").exists()


def test_confirmed_but_absent_is_false_positive_and_event():
    rep = replay_rows("B2", {"s": ({"a": 1.0, "b": 2.0}, False, 0, 0)})
    res = stats.analyze(rep, truth_rows({"s": (["a"], ["b"])}), [("B2", {})], n_boot=20)
    m = res["metrics"].set_index("metric")["estimate"]
    assert m["precision_roster"] == 0.5
    z = res["zero_events"].set_index("category")
    assert (
        z.loc["known_absent", "n_events"] == 1
        and z.loc["known_absent", "n_clusters_with_event"] == 1
    )


def test_coverage_keeps_missed_students_in_denominator():
    tr = {"s1": (["a", "b", "c", "d"], []), "s2": (["e", "f"], [])}
    sess = {"s1": ({"a": 1.0, "b": 3.0}, False, 0, 0), "s2": ({"e": 2.0}, False, 0, 0)}
    res = stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=100,
                        n_times=4)  # fmt: skip
    c = res["coverage"]
    assert list(c["time"]) == [0.0, 1.0, 2.0, 3.0]
    assert list(c["coverage"]) == pytest.approx([0, 1 / 6, 2 / 6, 3 / 6])
    assert (np.diff(c["coverage"]) >= 0).all() and c["n_present"].iloc[0] == 6


def test_ttc_pairs_only_both_correct():
    tr = {"s": (["a", "b", "c"], [])}
    rep = pd.concat([
        replay_rows("B0", {"s": ({"a": 10.0, "b": 12.0}, False, 0, 0)}),
        replay_rows("B2", {"s": ({"a": 2.0, "c": 4.0}, False, 0, 0)}),
    ])  # fmt: skip
    res = stats.analyze(rep, truth_rows(tr), [("B0", {"rule": "B0"}), ("B2", {"rule": "B2"})],
                        n_boot=50)  # fmt: skip
    t = res["ttc"].iloc[0]
    assert t["n_pairs"] == 1 and t["median_diff"] == -8.0


def test_missing_truth_session_raises():
    rep = replay_rows("B2", {"s": ({}, False, 0, 0)})
    with pytest.raises(ValueError, match="truth"):
        stats.analyze(rep, truth_rows({"other": (["a"], [])}), [("B2", {})], n_boot=5)


def test_bounds():
    assert stats.upper_bound(0, 100) == pytest.approx(1 - 0.05**0.01)
    lo, hi = stats.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.3085, abs=1e-3)
    assert stats.rule_of_three(30) == pytest.approx(0.1)


def test_cli_end_to_end_deterministic(tmp_path):
    tr = {f"s{c}": ([f"c{c}_{i}" for i in range(4)], []) for c in range(6)}
    sa = {s: ({i: 4.0 for i in tr[s][0][:2]}, False, 0, 0) for s in tr}
    sb = {s: ({i: 1.5 for i in tr[s][0][:3]}, False, 0, 0) for s in tr}
    rep = pd.concat([replay_rows("B0", sa, tau=0.74), replay_rows("B2", sb, tau=0.62)])
    rep.to_csv(tmp_path / "replay.csv", index=False)
    truth_rows(tr).to_csv(tmp_path / "truth.csv", index=False)
    outs = []
    for k in range(2):
        out = tmp_path / f"o{k}"
        stats.main(["--replay", str(tmp_path / "replay.csv"), "--truth", str(tmp_path / "truth.csv"),
                    "--rule", "B0:rule=B0,tau=0.74", "--rule", "B2:rule=B2", "--n_boot", "200",
                    "--seed", "3", "--out_dir", str(out)])  # fmt: skip
        outs.append(out)
    for f in (
        "metrics.csv",
        "diffs.csv",
        "zero_events.csv",
        "ttc.csv",
        "coverage.csv",
        "coverage.png",
    ):
        assert (outs[0] / f).exists()
    for f in ("metrics.csv", "diffs.csv", "coverage.csv"):
        assert (outs[0] / f).read_text() == (outs[1] / f).read_text()


def test_cluster_by_identity_same_estimates_students_are_clusters():
    # students a..d are in two sessions each; a negative session adds one session-level cluster
    tr = {"s1": (["X01", "X02", "X03"], ["X04"]), "s2": (["X02", "X03", "X04"], ["X01"]), "n": ([], [])}
    sess = {
        "s1": ({"X01": 1.0, "X02": 2.0, "X04": 3.0}, False, 0, 0),  # d is absent in s1: false attendance
        "s2": ({"X02": 1.0, "X03": 2.0}, False, 0, 0),
        "n": ({}, True, 500, 2),
    }
    audit = pd.DataFrame([dict(session="s2", identity="X03")])
    kw = dict(audit=audit, n_boot=200, seed=3)
    by_s = stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], **kw)
    by_i = stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})],
                         cluster_by="identity", **kw)  # fmt: skip
    ms = by_s["metrics"].set_index("metric")
    mi = by_i["metrics"].set_index("metric")
    assert (ms["n_clusters"] == 3).all() and (mi["n_clusters"] == 5).all()  # 4 students + "n"
    for m in ("recall_roster", "recall_id", "precision_id", "f1_id", "fpir"):
        assert mi.loc[m, "estimate"] == pytest.approx(ms.loc[m, "estimate"])
    assert mi.loc["recall_id", "estimate"] == pytest.approx(3 / 6)  # b, a, b right; c wrong; c, d missed
    z = by_i["zero_events"].set_index("category")
    assert z.loc["known_absent", "n_events"] == 1 and z.loc["wrong_identity", "n_events"] == 1
    assert z.loc["known_absent", "n_clusters"] == 2  # students a and d were ever known absent
    cov = by_i["coverage"]
    assert cov["n_present"].iloc[0] == 6 and not cov["ci_lo"].isna().any()


def test_cluster_by_identity_resamples_students_not_sessions():
    # 10 students in 2 sessions: half are always confirmed, half never. Student clusters give a
    # CI of the right width; the two sessions would be two clusters with identical outcomes.
    ids = [f"X{i:02d}" for i in range(10)]
    tr = {"s1": (ids, []), "s2": (ids, [])}
    conf = {i: 1.0 for i in ids[:5]}
    sess = {"s1": (conf, False, 0, 0), "s2": (conf, False, 0, 0)}
    r = stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=2000, seed=1,
                      cluster_by="identity")  # fmt: skip
    m = r["metrics"].set_index("metric").loc["recall_roster"]
    assert m["n_clusters"] == 10 and m["estimate"] == pytest.approx(0.5)
    assert 0.15 < m["ci_lo"] < 0.3 and 0.7 < m["ci_hi"] < 0.85
    with pytest.raises(ValueError, match="cluster_by"):
        stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=5,
                      cluster_by="clip")  # fmt: skip


def test_cluster_by_identity_needs_class_prefix():
    tr = {"s1": (["p1", "X02"], [])}
    sess = {"s1": ({"p1": 1.0}, False, 0, 0)}
    with pytest.raises(ValueError, match="class-prefixed"):
        stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=5,
                      cluster_by="identity")  # fmt: skip
    # the same data is fine by session, and class|id is accepted
    stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=5)
    tr = {"s1": (["X|p1"], [])}
    sess = {"s1": ({"X|p1": 1.0}, False, 0, 0)}
    stats.analyze(replay_rows("B2", sess), truth_rows(tr), [("B2", {})], n_boot=5, cluster_by="identity")


def test_audit_matches_the_exact_variant():
    # two FAD variants confirm X01 in s1; the audit marks it wrong for hits=2 only
    tr = {"s1": (["X01"], [])}
    rows = []
    for h in (1.0, 2.0):
        r = replay_rows("FAD", {"s1": ({"X01": 1.0}, False, 0, 0)}, hits=h, sample_interval=5.0)
        r["gallery"] = "full"
        rows.append(r)
    rep = pd.concat(rows, ignore_index=True)
    audit = pd.DataFrame([dict(session="s1", identity="X01", rule="FAD", hits=2.0, sample_interval=5.0,
                               gallery="full")])
    res = {h: stats.analyze(rep, truth_rows(tr), [("F", {"hits": str(h)})], audit=audit, n_boot=5)
           for h in (1.0, 2.0)}
    rid = lambda h: res[h]["metrics"].set_index("metric").loc["recall_id", "estimate"]
    assert rid(1.0) == 1.0 and rid(2.0) == 0.0
    # another gallery tag or blank-vs-value does not match
    audit.loc[0, "gallery"] = "lco"
    assert stats.analyze(rep, truth_rows(tr), [("F", {"hits": "2"})], audit=audit,
                         n_boot=5)["metrics"].set_index("metric").loc["recall_id", "estimate"] == 1.0
