import numpy as np
import pytest

from scripts.speed_benchmark import STAGES, run_clip, summarize


class Cap:
    def __init__(self, n):
        self.n = n

    def read(self):
        self.n -= 1
        return self.n >= 0, np.zeros((64, 64, 3), np.uint8)


class Fake:
    """Detector, aligner, embedder and recognizer in one, without any model."""
    model = None

    def __init__(self):
        self.face_index = type('Index', (), {'query_batch': lambda self, e, k: [[]] * len(e)})()
        self.seen = 0

    def detect(self, frame):
        return 2, 0.0

    def align(self, frame, box):
        return np.zeros((112, 112, 3), np.uint8), True

    def extract_embeddings(self, faces):
        return np.ones((len(faces), 512)), np.ones(len(faces), bool), 0.0

    def recognize(self, embeddings, track_ids, time, aligned):
        self.seen += len(self.face_index.query_batch(embeddings, 200))


def test_run_and_summarize_synthetic_frames():
    fake = Fake()
    original = fake.face_index.query_batch
    boxes = lambda n: (np.zeros((n, 4)), np.arange(n), np.ones(n))
    rows = [dict(rep=1, **r) for r in run_clip(Cap(12), fake, fake, fake, fake, boxes, 100, 25.0)]
    assert len(rows) == 12 and fake.seen == 4 and fake.face_index.query_batch == original
    assert [r['frame'] for r in rows if r['recog']] == [5, 10]
    assert all(r['total'] >= sum(r[s] for s in STAGES) - 1e-6 for r in rows)
    s = summarize(rows, warmup=2)
    assert s['frames'] == 10 and s['recognition_frames_with_faces'] == 2
    assert s['mean_faces_per_frame'] == 2 and s['aligned_share'] == 1
    with pytest.raises(ValueError):
        summarize(rows, warmup=12)
