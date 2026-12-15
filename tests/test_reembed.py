import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import reembed  # noqa: E402

N_FRAMES = 40


def make_video(path):
    """Frame k (1-based) is a flat grey image of value 5 * k (lossless-ish with FFV1/PNG-like codec)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 10, (64, 64))
    assert writer.isOpened()
    for k in range(1, N_FRAMES + 1):
        writer.write(np.full((64, 64, 3), 5 * k, np.uint8))
    writer.release()


def make_log(log_dir, frames=(5, 10, 10, 25, 40)):
    log_dir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "camera": "C",
            "frame": frames,
            "time_sec": [f / 10 for f in frames],
            "track_id": range(len(frames)),
            "x1": 1.0,
            "y1": 1.0,
            "x2": 30.0,
            "y2": 30.0,
            "det_conf": 0.9,
            "aligned": 1,
            "norm": 20.0,
        }
    )
    df.to_csv(log_dir / "C.csv", index=False)
    np.save(log_dir / "C.npy", np.zeros((len(df), 512), np.float16))
    (log_dir / "C.json").write_text(json.dumps({"camera": "C", "video_fps": 10.0}))


class FakeAligner:
    def align(self, image, box):
        return cv2.resize(image[:30, :30], (112, 112)), True


class FakeEmbedder:
    """Embedding of a face = (unnormalized) one-hot at its grey value, in 6 dims."""

    tag, device, dim, seconds, count = "fake", "cpu", None, 0.0, 0

    def __init__(self, model_file):
        self.file = str(model_file)

    def embed(self, faces):
        out = np.zeros((len(faces), 6), np.float32)
        for i, f in enumerate(faces):
            out[i, int(f.mean()) // 40] = 3.0
        self.count += len(faces)
        self.dim = 6
        return out


def test_rows_follow_log_order_and_frames(tmp_path):
    make_video(tmp_path / "v.avi")
    make_log(tmp_path / "logs" / "day")
    emb = FakeEmbedder(tmp_path / "model.onnx")
    (tmp_path / "model.onnx").write_bytes(b"abc")
    out = tmp_path / "out" / "day"
    meta = reembed.reembed_log(
        tmp_path / "logs" / "day",
        "C",
        tmp_path / "v.avi",
        emb,
        out,
        FakeAligner(),
        log=lambda *a: None,
    )
    new = np.load(out / "C.npy")
    assert new.dtype == np.float16 and new.shape == (5, 6)
    assert np.allclose(np.linalg.norm(new.astype(np.float32), axis=1), 1, atol=1e-3)
    # frame k has grey 5k -> one-hot index 5k // 40: frames 5,10,10,25,40 -> 0,1,1,3,5
    assert new.argmax(1).tolist() == [0, 1, 1, 3, 5]
    assert (out / "C.csv").read_text() == (tmp_path / "logs" / "day" / "C.csv").read_text()
    assert meta["dims"] == 6 and len(meta["embedder_sha256"]) == 64
    assert json.loads((out / "C.json").read_text())["source_log"].endswith("day/C")
    # resume: second call does nothing
    assert (
        reembed.reembed_log(
            tmp_path / "logs" / "day",
            "C",
            tmp_path / "v.avi",
            emb,
            out,
            FakeAligner(),
            log=lambda *a: None,
        )
        is None
    )


def test_row_count_mismatch_asserts(tmp_path):
    make_video(tmp_path / "v.avi")
    make_log(tmp_path / "logs" / "day")
    np.save(tmp_path / "logs" / "day" / "C.npy", np.zeros((3, 512), np.float16))
    with pytest.raises(AssertionError):
        reembed.reembed_log(
            tmp_path / "logs" / "day",
            "C",
            tmp_path / "v.avi",
            FakeEmbedder(__file__),
            tmp_path / "o",
            FakeAligner(),
        )


def test_short_video_raises(tmp_path):
    make_video(tmp_path / "v.avi")
    make_log(tmp_path / "logs" / "day", frames=(5, N_FRAMES + 10))
    with pytest.raises(RuntimeError):
        reembed.reembed_log(
            tmp_path / "logs" / "day",
            "C",
            tmp_path / "v.avi",
            FakeEmbedder(__file__),
            tmp_path / "o",
            FakeAligner(),
        )
    assert not (tmp_path / "o" / "C.json").exists()


def test_output_layout_mirrors_logs_root(tmp_path):
    out = reembed.out_dir_for(tmp_path / "emb", tmp_path / "logs" / "a" / "b", tmp_path / "logs")
    assert out == tmp_path / "emb" / "a" / "b"


def test_select_jobs_by_session():
    idx = pd.DataFrame({"log_dir": ["d/logs/s1", "d/logs/s1", "d/logs/s2", "d/logs/s3"],
                        "class_label": ["X", "X", "X", "Y"], "camera": list("abcd")})
    assert list(reembed.select_jobs(idx, ["s1", "s3"]).camera) == ["a", "b", "d"]
    assert list(reembed.select_jobs(idx, ["s1", "s2"], "X").camera) == ["a", "b", "c"]
    assert len(reembed.select_jobs(idx)) == 4
    with pytest.raises(SystemExit):
        reembed.select_jobs(idx, ["nope"])


def test_resolve_embedder(tmp_path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"x")
    assert reembed.resolve_embedder(str(onnx)) == (str(onnx), "m")
    assert reembed.resolve_embedder("A") == ("buffalo_l", "buffalo_l")
    assert reembed.resolve_embedder("buffalo_l")[0] == "buffalo_l"
    path, tag = reembed.resolve_embedder("H")
    assert path.endswith("face_recognition_sface_2021dec.onnx") and tag.startswith("H_")


def test_batch_one_graph_is_looped():
    class Model:
        calls = []

        def get_feat(self, faces):
            assert len(faces) == 1  # a fixed-batch-1 graph would raise on more
            return np.ones((1, 128), np.float32)

    e = reembed.Embedder.__new__(reembed.Embedder)
    e.model, e.fixed_one, e.device, e.dim, e.seconds, e.count = Model(), True, "cpu", None, 0.0, 0
    out = e.embed([np.zeros((112, 112, 3), np.uint8)] * 5)
    assert out.shape == (5, 128) and e.dim == 128


class FakeEmbedder2(FakeEmbedder):
    """A second model: embedding = one-hot at the opposite index."""

    tag = "fake2"

    def embed(self, faces):
        out = super().embed(faces)
        return out[:, ::-1].copy() + 0.5


def _run(tmp_path, targets):
    return reembed.reembed_log_multi(
        tmp_path / "logs" / "day", "C", tmp_path / "v.avi", targets, FakeAligner(), log=lambda *a: None
    )


def test_multi_equals_separate_runs(tmp_path):
    make_video(tmp_path / "v.avi")
    make_log(tmp_path / "logs" / "day")
    (tmp_path / "m.onnx").write_bytes(b"abc")
    e1, e2 = FakeEmbedder(tmp_path / "m.onnx"), FakeEmbedder2(tmp_path / "m.onnx")
    _run(tmp_path, [(e1, tmp_path / "multi1"), (e2, tmp_path / "multi2")])
    _run(tmp_path, [(FakeEmbedder(tmp_path / "m.onnx"), tmp_path / "sep1")])
    _run(tmp_path, [(FakeEmbedder2(tmp_path / "m.onnx"), tmp_path / "sep2")])
    for a, b in [("multi1", "sep1"), ("multi2", "sep2")]:
        assert np.array_equal(np.load(tmp_path / a / "C.npy"), np.load(tmp_path / b / "C.npy"))
        ma, mb = (json.loads((tmp_path / d / "C.json").read_text()) for d in (a, b))
        assert ma["embedder"] == mb["embedder"] and ma["dims"] == mb["dims"]


def test_multi_only_runs_missing_models(tmp_path):
    make_video(tmp_path / "v.avi")
    make_log(tmp_path / "logs" / "day")
    (tmp_path / "m.onnx").write_bytes(b"abc")
    e1, e2 = FakeEmbedder(tmp_path / "m.onnx"), FakeEmbedder2(tmp_path / "m.onnx")
    _run(tmp_path, [(e1, tmp_path / "o1")])
    before = (tmp_path / "o1" / "C.json").read_text()
    e1.count = 0
    res = _run(tmp_path, [(e1, tmp_path / "o1"), (e2, tmp_path / "o2")])
    assert res[0] is None and res[1] is not None
    assert e1.count == 0 and e2.count == 5  # first model not run again
    assert (tmp_path / "o1" / "C.json").read_text() == before
    assert (tmp_path / "o2" / "C.json").exists()
    # everything done: no video needed
    (tmp_path / "v.avi").unlink()
    assert _run(tmp_path, [(e1, tmp_path / "o1"), (e2, tmp_path / "o2")]) == [None, None]


def test_select_jobs_follows_session_order():
    idx = pd.DataFrame({"log_dir": ["d/s1", "d/s2", "d/s1"], "class_label": "X", "camera": list("abc")})
    assert list(reembed.select_jobs(idx, ["s2", "s1"]).camera) == ["b", "a", "c"]
