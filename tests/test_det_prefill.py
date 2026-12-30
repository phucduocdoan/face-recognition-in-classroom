import json

import cv2
import numpy as np

from analysis import det_prefill as P


class FakeSCRFD:
    """Finds the bright square of the synthetic image (stands in for det_10g)."""

    def detect(self, img, input_size=None):
        assert input_size == (img.shape[1], img.shape[0]) and not any(v % 32 for v in input_size)
        n, _, st, _ = cv2.connectedComponentsWithStats((img[..., 0] > 128).astype(np.uint8))
        det = [[x, y, x + w, y + h, 0.9] for x, y, w, h, _a in st[1:n]]
        return np.array(det, np.float32).reshape(-1, 5), None


def test_prefill_on_synthetic_image(tmp_path):
    (tmp_path / "frames").mkdir()
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[300:340, 930:960] = 255  # one "face" near a tile border: found once after merging
    cv2.imwrite(str(tmp_path / "frames" / "f000.jpg"), img)
    assert P.run(tmp_path, FakeSCRFD(), 0.3, do_render=True) == {"f000": 1}
    rec = json.loads((tmp_path / "prefill" / "f000.json").read_text())
    b = rec["boxes"][0]
    assert b["id"] == "p1" and b["source"] == "scrfd" and b["score"] == 0.9
    assert abs(b["x1"] - 930) <= 2 and abs(b["y2"] - 340) <= 2
    assert not any(b[k] for k in P.FLAGS)
    assert (tmp_path / "ai_review" / "img" / "f000.jpg").is_file()


def test_nms_drops_contained_duplicate():
    d = np.array([[0, 0, 20, 20, 0.9], [1, 1, 16, 20, 0.8], [100, 100, 120, 120, 0.5]], float)
    assert len(P.nms(d)) == 2
