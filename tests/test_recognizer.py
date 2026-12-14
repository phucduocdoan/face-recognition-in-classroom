import numpy as np
import pytest

from core.confirmation import Observation, confirm_by_track_time
from core.database import FaceIndexDatabase
from core.decision import UNKNOWN
from core.recognizer import FaceRecognizer, TrackTimeCounter

DIM = 512


def unit(seed):
    v = np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def gallery(tmp_path):
    db = FaceIndexDatabase(dim=DIM, use_cosine=True)
    db.add_batch([unit(0) + 0.01 * unit(i) for i in range(1, 6)], ["a"] * 5)
    db.add_batch([unit(100) + 0.01 * unit(i) for i in range(1, 6)], ["b"] * 5)
    index, labels = str(tmp_path / "g.index"), str(tmp_path / "g.pkl")
    db.save(index, labels)
    return index, labels


def make(gallery, **kw):
    return FaceRecognizer(*gallery, {}, tau=0.6, delta=0.1, rho=0.8, top_k=5, **kw)


def test_unaligned_faces_are_skipped_by_default(gallery):
    rec = make(gallery, n_min=1, min_gap=0.0)
    emb = np.stack([unit(0), unit(0), unit(100)])
    confirmed, _ = rec.recognize(emb, [1, 2, 3], 1.0, aligned=[False, False, True])
    assert [(i, label) for i, label, _ in confirmed] == [(2, "b")]
    assert 1 not in rec.track_decision and 3 in rec.track_decision


def test_keep_unaligned_recognizes_everything(gallery):
    rec = make(gallery, n_min=1, min_gap=0.0, skip_unaligned=False)
    confirmed, _ = rec.recognize(np.stack([unit(0)]), [1], 1.0, aligned=[False])
    assert [label for _, label, _ in confirmed] == ["a"]


def test_no_aligned_info_means_no_skip(gallery):
    rec = make(gallery, n_min=1, min_gap=0.0)
    confirmed, _ = rec.recognize(np.stack([unit(0)]), [1], 1.0)
    assert [label for _, label, _ in confirmed] == ["a"]


def test_all_unaligned_returns_nothing(gallery):
    rec = make(gallery)
    assert rec.recognize(np.stack([unit(0)]), [1], 1.0, aligned=[False])[0] == []


def test_default_rule_counts_recognitions(gallery):
    rec = make(gallery, n_min=2, min_gap=1.0)
    assert rec.recognize(np.stack([unit(0)]), [1], 0.0)[0] == []
    assert rec.recognize(np.stack([unit(0)]), [1], 2.0)[0][0][1] == "a"
    assert rec.confirmed_label(1) == "a"


def test_b3_carries_label_through_rejected_faces(gallery):
    rec = make(gallery, rule="B3", d_min=0.5, interval=0.2)
    assert rec.recognize(np.stack([unit(0)]), [7], 0.0)[0] == []  # 0.2 s covered
    # an unrecognizable face on the same track still counts as time on screen
    confirmed, _ = rec.recognize(np.stack([unit(555)]), [7], 0.2)
    assert confirmed == []
    confirmed, _ = rec.recognize(np.stack([unit(555)]), [7], 0.4)
    assert [(i, label) for i, label, _ in confirmed] == [(0, "a")]
    assert rec.counter.confirmed_at == {"a": 0.4}


def test_b3_without_accepted_face_never_confirms(gallery):
    rec = make(gallery, rule="B3", d_min=0.2, interval=0.2)
    for t in range(10):
        assert rec.recognize(np.stack([unit(555)]), [7], t * 0.2)[0] == []


def test_track_time_counter_matches_offline_function():
    rng = np.random.default_rng(3)
    observations = []
    for step in range(300):
        for track in range(4):
            if rng.random() < 0.6:
                label = rng.choice(["a", "b", UNKNOWN, UNKNOWN])
                observations.append(
                    Observation(step * 0.2, "c", track if track < 3 else -1, str(label))
                )
    for d_min in (0.2, 1.0, 5.0, 30.0):
        counter = TrackTimeCounter(d_min, 0.2)
        online = {}
        for obs in observations:
            counter.add(obs.track_id, obs.label, obs.time)
        online = set(counter.confirmed_at)
        assert online == set(confirm_by_track_time(observations, d_min, 0.2))
