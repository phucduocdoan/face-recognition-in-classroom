import numpy as np
import pytest

from core.aligner import FACE_SIZE, FaceAligner, crop_with_margin, tight_crop


def test_margin_crop_is_square_centered_and_padded_outside_the_image():
    image = np.full((100, 100, 3), 255, np.uint8)
    crop = crop_with_margin(image, (0, 0, 20, 40), margin=0.5)
    # side = 40 * 2 = 80 around center (10, 20): x from -30, y from -20.
    assert crop.shape == (80, 80, 3)
    assert crop[:20, :].max() == 0 and crop[:, :30].max() == 0
    assert crop[20:, 30:].min() == 255


def test_tight_crop_never_empty():
    image = np.zeros((10, 10, 3), np.uint8)
    assert tight_crop(image, (3.2, 3.7, 3.9, 3.9)).shape == (1, 1, 3)
    assert tight_crop(image, (12, 12, 15, 15)).shape == (1, 1, 3)


def test_disabled_aligner_resizes_the_tight_box():
    image = np.zeros((50, 50, 3), np.uint8)
    image[10:20, 10:30] = 200
    face, aligned = FaceAligner(enabled=False).align(image, (10, 10, 30, 20))
    assert not aligned
    assert face.shape == (FACE_SIZE, FACE_SIZE, 3) and face.min() == 200


def test_real_face_is_aligned_from_a_detector_box():
    pytest.importorskip("onnxruntime")
    import os
    import cv2
    import insightface
    from insightface.model_zoo import get_model

    image = cv2.imread(os.path.join(os.path.dirname(insightface.__file__), "data/images/t1.jpg"))
    detector = get_model(os.path.expanduser("~/.insightface/models/buffalo_l/det_10g.onnx"))
    detector.prepare(ctx_id=-1, input_size=(640, 640))
    bboxes, _ = detector.detect(image)
    assert len(bboxes) >= 3

    aligner = FaceAligner(enabled=True, device="cpu")
    for x1, y1, x2, y2, _ in bboxes:
        face, aligned = aligner.align(image, (x1, y1, x2, y2))
        assert aligned and face.shape == (FACE_SIZE, FACE_SIZE, 3)
    # A box with no face falls back to a resize.
    _, aligned = aligner.align(np.zeros_like(image), (10, 10, 60, 60))
    assert not aligned
