import numpy as np
import pandas as pd

from analysis import pairs as P
from analysis.logio import random_identities, write_fake_log


def make_root(tmp_path, noise=0.35, emb_seed=0):
    """3 sessions: A1, A2 (class_1), O1/O2 (other_class); identities differ per class."""
    root = tmp_path / "logs"
    rows = []
    for name, cls, ses, seed in [
        ("a1", "class_1", "s1", 1),
        ("a2", "class_1", "s2", 2),
        ("o1", "other_class", "s3", 3),
        ("o2", "other_class", "s4", 4),
    ]:
        ids = random_identities(4, seed=10 + seed if cls == "other_class" else 1)
        write_fake_log(
            root / name,
            "CAM_02",
            ids,
            n_tracks=4,
            faces_per_track=12,
            frame_skip=25,
            noise=noise,
            seed=seed,
        )
        rows.append({"log_dir": name, "class_label": cls, "session": ses})
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    return root, tmp_path / "index.csv"


def test_pairs_rules_and_separation(tmp_path):
    root, idx = make_root(tmp_path)
    s = P.run(root, idx, tmp_path / "o", seed=0, n_impostor=2000)
    pr = pd.read_csv(tmp_path / "o" / "pairs.csv")
    gen, imp = pr[pr.label == 1], pr[pr.label == 0]
    assert s["n_genuine"] > 0 and len(imp) > 0
    assert (gen.dt >= 2.0).all()
    assert ((gen.dir_a == gen.dir_b) & (gen.track_id_a == gen.track_id_b)).all()
    assert (imp.sess_a != imp.sess_b).all()
    same_class = imp[(imp.sess_a.isin(["s1", "s2"])) & (imp.sess_b.isin(["s1", "s2"]))]
    assert same_class.empty  # class_1 vs class_1 is never impostor
    m = pd.read_csv(tmp_path / "o" / "metrics.csv").set_index("stratum")
    assert m.loc["all", "tar@0.01"] > 0.95 and m.loc["all", "eer"] < 0.05
    assert not m.loc["all", "resolvable@0.0001"] or s["n_impostor_global"] >= 100000


def test_deterministic(tmp_path):
    root, idx = make_root(tmp_path)
    P.run(root, idx, tmp_path / "o1", seed=3, n_impostor=500)
    P.run(root, idx, tmp_path / "o2", seed=3, n_impostor=500)
    a, b = (pd.read_csv(tmp_path / d / "pairs.csv") for d in ("o1", "o2"))
    pd.testing.assert_frame_equal(a, b)


def test_contamination_and_drop(tmp_path):
    root, idx = make_root(tmp_path)
    # ID switch: make track 1 of a1 contain a second identity by relabeling track ids
    csv = root / "a1" / "CAM_02.csv"
    df = pd.read_csv(csv)
    df.loc[df.track_id.isin([2, 3]), "track_id"] = 1  # one track, three identities
    df.to_csv(csv, index=False)
    P.run(root, idx, tmp_path / "o", seed=0, n_impostor=500)
    c = pd.read_csv(tmp_path / "o" / "contamination.csv").set_index("camera")
    assert c.loc["all", "genuine_below_low_cos"] > 0.01
    P.run(root, idx, tmp_path / "od", seed=0, n_impostor=500, drop_low_genuine=True)
    m0 = pd.read_csv(tmp_path / "o" / "metrics.csv").set_index("stratum")
    m1 = pd.read_csv(tmp_path / "od" / "metrics.csv").set_index("stratum")
    assert m1.loc["all", "n_genuine"] < m0.loc["all", "n_genuine"]


def test_rescore_same_pairs_other_embeddings(tmp_path):
    root, idx = make_root(tmp_path)
    P.run(root, idx, tmp_path / "o1", seed=0, n_impostor=500)
    # second embedder: same rows, different noise level -> same keys, different cosines
    root2, _ = make_root(tmp_path / "e2", noise=1.5)
    for d in root.iterdir():  # copy csvs so rows are identical, keep root2 embeddings
        (root2 / d.name / "CAM_02.csv").write_text((d / "CAM_02.csv").read_text())
    s = P.run(root2, idx, tmp_path / "o2", pairs_in=tmp_path / "o1" / "pairs.csv")
    p1, p2 = (pd.read_csv(tmp_path / d / "pairs.csv") for d in ("o1", "o2"))
    assert s["pairs_dropped_missing_keys"] == 0 and len(p1) == len(p2)
    assert (p1.label == p2.label).all() and (p1.frame_a == p2.frame_a).all()
    assert p2.loc[p2.label == 1, "cos"].mean() < p1.loc[p1.label == 1, "cos"].mean()


def test_metrics_basic():
    g = np.array([0.9, 0.8, 0.7, 0.1])
    i = np.linspace(-0.5, 0.5, 1000)
    assert P.tar_at_far(g, i, 1e-2) == 0.75
    assert P.eer(np.ones(10), -np.ones(10)) == 0.0


def test_real_camera_strata(tmp_path):
    root, idx = make_root(tmp_path)
    for d in root.iterdir():  # clip stems, one per session
        for ext in ("csv", "npy", "json"):
            p = d / f"CAM_02.{ext}"
            if p.exists():
                p.rename(d / f"UNIDENTIFIED__{d.name}.{ext}")
    rows = [
        {"log_dir": f"x/{d}", "camera": f"UNIDENTIFIED__{d}", "camera_serial": "UNIDENTIFIED"}
        for d in ("a1", "a2", "o1", "o2")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "cams.csv", index=False)
    ov = [dict(r, log_dir=r["log_dir"][2:], camera_serial="SER1") for r in rows[:3]]
    pd.DataFrame(ov).to_csv(tmp_path / "ov.csv", index=False)
    P.run(
        root,
        idx,
        tmp_path / "o",
        n_impostor=500,
        cameras_index=tmp_path / "cams.csv",
        overrides=tmp_path / "ov.csv",
        n_boot=20,
    )
    m = pd.read_csv(tmp_path / "o" / "metrics.csv").set_index("stratum")
    cams = [s for s in m.index if s.startswith("camera=")]
    assert cams == ["camera=SER1"]  # three clips pooled, the unidentified one left out
    assert m.loc["camera=SER1", "n_impostor"] > 0
    assert m.loc["all", "eer_lo"] <= m.loc["all", "eer_hi"]


def test_weighted_metrics_match_repeated_pairs():
    rng = np.random.default_rng(0)
    g, i = rng.normal(0.5, 0.2, 300).round(2), rng.normal(0.0, 0.2, 5000).round(2)
    f = P.weighted_metrics(g, i)
    for w_g, w_i in [
        (np.ones(300, int), np.ones(5000, int)),
        (rng.integers(0, 4, 300), rng.integers(0, 4, 5000)),
    ]:
        rg, ri = np.repeat(g, w_g), np.repeat(i, w_i)
        np.testing.assert_allclose(f(w_g, w_i), (P.tar_at_far(rg, ri, 1e-3), P.eer(rg, ri)))
