"""analysis.pilot_funnel on synthetic data."""
import numpy as np
import pandas as pd

from analysis import pilot_funnel as pf
from analysis import replay as rp
from analysis.logio import random_identities, write_fake_log

CAM = "CAM_07__200028.932"  # a T07 camera name of the split map


def test_outcome_row_strict_and_best():
    det = pd.DataFrame(dict(label=["a", "b", "c", "d"], present=[True, True, True, False],
                            first_track_identity=["a", "z", "", ""]))
    r = pf.outcome_row(det, present=4)
    assert (r["correct"], r["wrong_id"], r["unresolved"], r["unresolved_not_present"]) == (1, 1, 2, 1)
    assert (r["roster_tp"], r["strict_tp"], r["best_tp"]) == (3, 1, 3)
    assert r["best_present"] == 5
    assert r["strict_P"] == 0.25 and r["strict_R"] == 0.25


def test_outcome_row_no_confirmations():
    r = pf.outcome_row(pd.DataFrame(columns=["label", "present", "first_track_identity"]), present=3)
    assert r["confirmed"] == 0 and r["roster_R"] == 0 and np.isnan(r["roster_P"])


def test_stress_and_funnel(tmp_path):
    ids = random_identities(3, dim=64, seed=1)
    truth = write_fake_log(tmp_path, CAM, ids, n_tracks=6, faces_per_track=10, noise=0.1)
    names = ["c|1", "c|2", "c|3"]
    g = rp.Gallery.from_arrays(np.repeat(ids, 5, axis=0), [n for n in names for _ in range(5)])
    lg = rp.LogData(g, tmp_path, CAM)
    ident = {(CAM, int(t)): names[i] for t, i in zip(lg.track, truth[lg.rows])}
    p = dict(tau=0.5, delta=0.1, rho=0.0, top_k=5)
    runs = pf.stress_runs(g, [lg], "B2", p, ident, set(names))
    assert [r["student"] for r in runs] == names
    assert not any(r["absent_fail"] or r["loo_fail"] for r in runs)  # well separated identities
    sub = pf.subset(lg, lg.track == 1)
    assert len(sub.faces) == len(sub.emb) == len(sub.stats(5)["score"]) == int((lg.track == 1).sum())

    full = rp.LogData(g, tmp_path, CAM, keep_unaligned=True)
    det = pd.DataFrame(dict(session=["T07"], first_track_identity=["c|1"]))
    rows = pf.funnel([full], "T07", [full.stats(200)], ident, det, 0.5)
    by = {r["population"]: r for r in rows}
    assert by["all"]["faces"] == 60 and by["all"]["tracks"] == 6
    assert by["labelled"]["faces"] + by["unlabelled"]["faces"] == 60
    assert by["all"]["aligned_faces"] == len(lg.faces)
    assert by["all"]["confirmations"] == 1 and by["unlabelled"]["confirmations"] == 0


def test_present_needs_an_aligned_face_and_time_from_first_clip(tmp_path):
    (tmp_path / f"{CAM}.csv").write_text("track_id,aligned\n1,1\n1,0\n2,0\n")
    tracks = pd.DataFrame(dict(camera=[CAM, CAM], track_id=[1, 2], identity=["c|1", "c|2"]))
    assert pf.present_pairs(tracks, tmp_path) == {("T07", "c|1")}
    t = pf.truth_table(tracks, {"c|1", "c|2"}, ("T07",), tmp_path)
    assert dict(zip(t.identity, t.present)) == {"c|1": 1, "c|2": 0}

    ids = random_identities(2, dim=64, seed=1)
    write_fake_log(tmp_path / "log", CAM, ids, n_tracks=2, faces_per_track=5, noise=0.1)
    g = rp.Gallery.from_arrays(np.repeat(ids, 3, axis=0), ["c|1"] * 3 + ["c|2"] * 3)
    pts = [("B2", "B2", dict(tau=0.5, delta=0.1, rho=0.0, top_k=3, d_min=1.0, n_min=1, min_gap=0.0,
                              hits=3, sample_interval=5.0))]
    firsts = []
    for offset in (0.0, 1000.0):
        e = [dict(log_dir=tmp_path / "log", camera=CAM, session="T07", offset_sec=offset)]
        det = pf.run_model(g, e, {}, pd.DataFrame(columns=tracks.columns), pts, stress=False)[1]
        firsts.append(det.first_time.tolist())
    assert firsts[0] == firsts[1]


def test_cross_models_with_both_votes(tmp_path, monkeypatch):
    det = pd.DataFrame(dict(session=["T07"], label=["class_1|1"], first_track_identity=["class_1|1"],
                            rule=["B2"]))
    for m in "ADEQ":
        rows = [dict(session=s, camera="ALL", rule=r, vote_norm=v, confirmed_ids="class_1|1", ttc_by_id="class_1|1@1.0")
                for r, v in (("B2", "k" if m == "A" else "candidate"), ("B2_k", "k"))
                if m != "A" or r == "B2" for s in pf.TEST]
        pd.DataFrame(rows).to_csv(tmp_path / f"replay_{m}.csv", index=False)
        det.to_csv(tmp_path / f"confirmations_{m}.csv", index=False)
    monkeypatch.setattr(pf, "truth_table", lambda *a, **k: pd.DataFrame(
        [dict(session=s, identity="class_1|1", present=1) for s in pf.TEST]))
    monkeypatch.setattr(pf.pd, "read_csv", lambda p, *a, _read=pd.read_csv, **k: pd.DataFrame(
        dict(identity=["1"])) if str(p).endswith("track_labels_m.csv") else _read(p, *a, **k))
    pf.cross_models(tmp_path, 10, 0)
    names = set(pd.read_csv(tmp_path / "stats_models_strict_metrics.csv").rule)
    assert names == {"B2_A", "B2_D", "B2_E", "B2_Q", "B2k_D", "B2k_E", "B2k_Q"}
