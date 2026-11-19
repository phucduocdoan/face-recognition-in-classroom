import cv2
import numpy as np

from core.aligner import FaceAligner
from core.embedder import FaceEmbedder


class FakeArcFace:
    """Embedding norm = mean pixel value of the face, direction = one-hot of that value."""

    def get_feat(self, faces):
        out = np.zeros((len(faces), 512), np.float32)
        for i, face in enumerate(faces):
            value = float(face.mean())
            out[i, int(value)] = value
        return out


def make_embedder(norm_threshold):
    embedder = FaceEmbedder.__new__(FaceEmbedder)
    embedder.model = FakeArcFace()
    embedder.norm_threshold = norm_threshold
    return embedder


def test_keep_mask_stays_aligned_with_inputs():
    faces = [np.full((112, 112, 3), v, np.uint8) for v in (30, 5, 40, 2)]
    embeddings, keep, _ = make_embedder(10.0).extract_embeddings(faces)
    assert embeddings.shape == (4, 512)
    assert keep.tolist() == [True, False, True, False]
    # Rows that survive are the ones of the kept faces, not the first len(kept) rows.
    track_ids = np.array([7, 8, 9, 10])
    assert track_ids[keep].tolist() == [7, 9]
    assert np.argmax(embeddings[keep], axis=1).tolist() == [30, 40]


def test_process_folder_drops_labels_together_with_embeddings(tmp_path):
    for label, values in {"a": [30, 5], "b": [2, 40, 50]}.items():
        (tmp_path / label).mkdir()
        for i, v in enumerate(values):
            cv2.imwrite(str(tmp_path / label / f"{i}.png"), np.full((50, 40, 3), v, np.uint8))

    embeddings, labels, n_aligned = make_embedder(10.0).process_folder(
        str(tmp_path), FaceAligner(enabled=False), batch_size=2)

    assert labels == ["a", "b", "b"]
    assert np.argmax(embeddings, axis=1).tolist() == [30, 40, 50]
    assert n_aligned == 0


def test_every_model_call_gets_the_same_batch_size():
    sizes = []

    class RecordingArcFace(FakeArcFace):
        def get_feat(self, faces):
            sizes.append(len(faces))
            return super().get_feat(faces)

    embedder = make_embedder(0.0)
    embedder.model = RecordingArcFace()
    faces = [np.full((112, 112, 3), 1 + i % 200, np.uint8) for i in range(40)]
    embeddings, keep, _ = embedder.extract_embeddings(faces)
    assert sizes == [32, 32]
    assert embeddings.shape == (40, 512)
    assert np.argmax(embeddings, axis=1).tolist() == [1 + i % 200 for i in range(40)]
