import csv
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import track_cluster as TC
from analysis.logio import random_identities, write_fake_log

spec = importlib.util.spec_from_file_location(
    "label_server", Path(__file__).resolve().parents[1] / "tools/label_clusters/server.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_list_clips_handles_dots(tmp_path):
    ids = random_identities(2)
    write_fake_log(tmp_path / "s", "CAM_05__084324.053", ids, n_tracks=2)
    write_fake_log(tmp_path / "s", "CAM_06__1.2", ids, n_tracks=2)
    (tmp_path / "s" / "CAM_06__1.2.npy").unlink()
    assert list(TC.list_clips(tmp_path / "s")) == [(tmp_path / "s", "CAM_05__084324.053")]


def make_logs(tmp_path, noise=0.2):
    ids = random_identities(4, seed=5)
    root = tmp_path / "logs"
    for ses in ("s1", "s2"):
        write_fake_log(root / ses, "CAM_01__a", ids, n_tracks=4, faces_per_track=15, noise=noise,
                       seed=hash(ses) % 100)
    return root, ids


def test_good_tracks_filters(tmp_path):
    root, _ = make_logs(tmp_path)
    ts = TC.good_tracks(root / "s1", "CAM_01__a", min_width=0, min_norm=0, min_faces=5)
    assert len(ts) == 4 and all(abs(np.linalg.norm(t["emb"]) - 1) < 1e-5 for t in ts)
    assert TC.good_tracks(root / "s1", "CAM_01__a", min_faces=100) == []
    assert TC.good_tracks(root / "s1", "CAM_01__a", min_width=1000) == []


def test_cluster_embeddings_groups_identities():
    ids = random_identities(3, seed=1)
    x = np.vstack([ids[i % 3] + 0.05 * np.random.default_rng(i).standard_normal(512) / 22 for i in range(9)])
    lab = TC.cluster_embeddings(x / np.linalg.norm(x, axis=1, keepdims=True), 0.5)
    assert len(set(lab)) == 3 and all(lab[i] == lab[i % 3] for i in range(9))
    assert TC.cluster_embeddings(np.zeros((0, 4))).size == 0


def test_run_clusters_across_sessions_and_skips_missing(tmp_path):
    root, _ = make_logs(tmp_path)
    (root / "s2" / "CAM_01__a.npy").rename(root / "s2" / "hidden.npy")  # clip not extracted yet
    (root / "s3").mkdir()
    res = TC.run("X", ["s1", "s2", "s3"], root, tmp_path / "lab", crops=0, min_width=0, min_norm=0)
    assert res["tracks"] == 4 and res["clusters"] == 4 and res["clusters_ge2_sessions"] == 0
    (root / "s2" / "hidden.npy").rename(root / "s2" / "CAM_01__a.npy")
    res = TC.run("X", ["s1", "s2"], root, tmp_path / "lab", crops=0, min_width=0, min_norm=0)
    assert res["tracks"] == 8 and res["clusters"] == 4 and res["clusters_ge2_sessions"] == 4
    df = pd.read_csv(tmp_path / "lab/X/clusters.csv")
    assert set(df.columns) >= {"log_dir", "camera", "track_id", "cluster"}


def test_min_faces_test_sessions(tmp_path):
    ids = random_identities(2, seed=3)
    root = tmp_path / "logs"
    for s in ("s1", "s2"):
        write_fake_log(root / s, "CAM_01__a", ids, n_tracks=2, faces_per_track=7, seed=1)
    kw = dict(crops=0, min_width=0, min_norm=0)
    res = TC.run("X", ["s1", "s2"], root, tmp_path / "lab", **kw)  # enroll needs 10, test needs 5
    assert res["tracks"] == 2
    assert pd.read_csv(tmp_path / "lab/X/clusters.csv").log_dir.unique().tolist() == ["s2"]
    assert TC.run("X", ["s1", "s2"], root, tmp_path / "lab", min_faces_test=10, **kw)["tracks"] == 0
    assert TC.run("X", ["s1", "s2"], root, tmp_path / "lab", min_faces=5, **kw)["tracks"] == 4


def test_alt_embedding_root(tmp_path):
    root, _ = make_logs(tmp_path)
    alt = tmp_path / "emb" / "s1"
    alt.mkdir(parents=True)
    np.save(alt / "CAM_01__a.npy", np.load(root / "s1" / "CAM_01__a.npy")[:, ::-1].copy())
    res = TC.run("X", ["s1", "s2"], root, tmp_path / "lab", emb_root=tmp_path / "emb", crops=0,
                 min_width=0, min_norm=0)
    assert res["tracks"] == 4  # s2 has no alt embeddings: skipped


def test_crops_cut_from_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    vid = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 25, (200, 200))
    for i in range(60):
        w.write(np.full((200, 200, 3), i * 4, np.uint8))
    w.release()
    log = tmp_path / "logs" / "s1"
    write_fake_log(log, "c", random_identities(2), n_tracks=2, faces_per_track=10, frame_skip=5)
    import json
    j = log / "c.json"
    meta = json.loads(j.read_text())
    meta["video"] = str(vid)
    j.write_text(json.dumps(meta))
    # keep boxes inside the frame
    df = pd.read_csv(log / "c.csv")
    df["x1"], df["y1"], df["x2"], df["y2"] = 20.0, 20.0, 100.0, 100.0
    df["frame"] = df.frame % 55
    df.to_csv(log / "c.csv", index=False)
    ts = TC.good_tracks(log, "c", min_width=0, min_norm=0, min_faces=1)
    n = TC.cut_crops({(str(log), "c"): ts}, tmp_path / "crops", k=3)
    assert n > 0 and len(list((tmp_path / "crops").glob("*.jpg"))) == n
    assert TC.cut_crops({(str(log), "c"): ts}, tmp_path / "crops", k=3) == 0  # re-run keeps crops


def test_crop_frame_numbers_are_one_based(tmp_path):
    """The log's frame n is the n-th frame read (extract.py counts from 1): the crop must come from it."""
    cv2 = pytest.importorskip("cv2")
    vid = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 25, (200, 200))
    for i in range(1, 31):  # the n-th frame has grey level 8 * n
        w.write(np.full((200, 200, 3), i * 8, np.uint8))
    w.release()
    log = tmp_path / "logs" / "s1"
    write_fake_log(log, "c", random_identities(1), n_tracks=1, faces_per_track=3, frame_skip=5)
    import json
    meta = json.loads((log / "c.json").read_text())
    meta["video"] = str(vid)
    (log / "c.json").write_text(json.dumps(meta))
    df = pd.read_csv(log / "c.csv")
    df["x1"], df["y1"], df["x2"], df["y2"] = 20.0, 20.0, 100.0, 100.0
    df["frame"] = [5, 10, 15]
    df.to_csv(log / "c.csv", index=False)
    ts = TC.good_tracks(log, "c", min_width=0, min_norm=0, min_faces=1)
    assert TC.cut_crops({(str(log), "c"): ts}, tmp_path / "crops", k=3) == 3
    for p in (tmp_path / "crops").glob("*.jpg"):
        grey = float(cv2.imread(str(p)).mean())
        assert min(abs(grey - 8 * n) for n in (5, 10, 15)) < 3, (p.name, grey)  # frame n, not n + 1


def seed_labels(tmp_path):
    d = tmp_path / "lab" / "X"
    (d / "crops").mkdir(parents=True)
    rows = [("s1", "cam.a", 1, "c000", 12), ("s1", "cam.a", 2, "c001", 20), ("s2", "cam.b", 1, "c000", 15)]
    with open(d / "clusters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["log_dir", "camera", "track_id", "n_faces", "width", "cluster"])
        for ses, cam, t, c, n in rows:
            w.writerow([ses, cam, t, n, 50, c])
    (d / "crops" / "s1__cam.a__1__0.jpg").write_bytes(b"x")
    return tmp_path / "lab"


def test_state_and_save_roundtrip(tmp_path):
    data = seed_labels(tmp_path)
    st = S.load_state(data, "X")
    assert [t["cluster"] for t in st] == ["c000", "c001", "c000"] and st[0]["crops"] == ["s1__cam.a__1__0.jpg"]
    rows = [{k: t[k] for k in ("log_dir", "camera", "track_id", "cluster", "identity", "status")} for t in st]
    rows[1]["cluster"] = "c000"  # merge
    for r in rows:
        r["identity"] = "X01"
    rows[2]["status"] = "unsure"
    assert S.save_labels(data, "X", rows) == 3
    st = S.load_state(data, "X")
    assert {t["cluster"] for t in st} == {"s000"} and st[2]["status"] == "unsure" and st[0]["identity"] == "X01"
    # a new run adds a track: it takes its automatic cluster, saved tracks keep theirs
    with open(data / "X" / "clusters.csv", "a") as f:
        f.write("s3,cam.c,7,11,50,c000\n")
    st = S.load_state(data, "X")
    assert st[-1]["cluster"] == "c000" and st[-1]["identity"] == "" and st[0]["cluster"] == "s000"


@pytest.mark.parametrize("patch", [{"identity": "P01"}, {"identity": "x1"}, {"status": "bad"},
                                   {"cluster": "../x"}, {"track_id": 99}])
def test_save_rejects_bad_rows(tmp_path, patch):
    data = seed_labels(tmp_path)
    rows = [{k: t[k] for k in ("log_dir", "camera", "track_id", "cluster", "identity", "status")}
            for t in S.load_state(data, "X")]
    rows[0].update(patch)
    with pytest.raises(ValueError):
        S.save_labels(data, "X", rows)
    assert not (data / "X" / "labels.csv").exists()


def test_save_rejects_duplicate_track(tmp_path):
    data = seed_labels(tmp_path)
    r = {"log_dir": "s1", "camera": "cam.a", "track_id": 1, "cluster": "c000", "identity": "", "status": ""}
    with pytest.raises(ValueError):
        S.save_labels(data, "X", [r, r])
