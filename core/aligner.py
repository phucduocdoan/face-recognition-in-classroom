from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np
from insightface.model_zoo import get_model
from insightface.utils import ensure_available, face_align

FACE_SIZE = 112
DEFAULT_LANDMARK_MODEL = Path.home() / ".insightface/models/buffalo_l/det_10g.onnx"


def crop_with_margin(image: np.ndarray, xyxy: Sequence[float], margin: float) -> np.ndarray:
    """Square crop around a box, enlarged by margin * side on each side.

    Parts outside the image are filled with black so the face keeps its position in the crop.
    """
    x1, y1, x2, y2 = map(float, xyxy)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (0.5 + margin)
    left, top = int(round(cx - half)), int(round(cy - half))
    side = max(int(round(2 * half)), 1)
    h, w = image.shape[:2]
    crop = np.zeros((side, side, 3), dtype=image.dtype)
    sx1, sy1 = max(left, 0), max(top, 0)
    sx2, sy2 = min(left + side, w), min(top + side, h)
    if sx2 > sx1 and sy2 > sy1:
        crop[sy1 - top:sy2 - top, sx1 - left:sx2 - left] = image[sy1:sy2, sx1:sx2]
    return crop


def tight_crop(image: np.ndarray, xyxy: Sequence[float]) -> np.ndarray:
    # At least one pixel, so a degenerate box still yields an image.
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)
    x1, y1 = min(max(x1, 0), w - 1), min(max(y1, 0), h - 1)
    x2, y2 = max(min(x2, w), x1 + 1), max(min(y2, h), y1 + 1)
    return image[y1:y2, x1:x2]


class FaceAligner:
    """Turns a detector box into the 112x112 BGR face the embedder expects.

    With alignment on, SCRFD finds 5 landmarks in a margin crop around the box and the face is
    warped to the ArcFace template, which is how the embedding models were trained. When no
    landmarks are found, or alignment is off (ablation), the tight box is resized instead.
    """

    def __init__(self,
                 enabled: bool = True,
                 landmark_model: str = str(DEFAULT_LANDMARK_MODEL),
                 device: str = 'cuda',
                 margin: float = 0.3,
                 input_size: int = 160,
                 det_thresh: float = 0.3):
        self.enabled = enabled
        self.margin = margin
        if enabled:
            if landmark_model == str(DEFAULT_LANDMARK_MODEL):
                ensure_available('models', 'buffalo_l')
            self.model = get_model(landmark_model)
            self.model.prepare(ctx_id=0 if device == 'cuda' else -1,
                               input_size=(input_size, input_size), det_thresh=det_thresh)

    def align(self, image_bgr: np.ndarray, xyxy: Sequence[float]) -> Tuple[np.ndarray, bool]:
        """Returns (face_112_bgr, aligned)."""
        if self.enabled:
            crop = crop_with_margin(image_bgr, xyxy, self.margin)
            _, kpss = self.model.detect(crop, max_num=1)
            if kpss is not None and len(kpss) > 0:
                return face_align.norm_crop(crop, kpss[0], image_size=FACE_SIZE), True
        return cv2.resize(tight_crop(image_bgr, xyxy), (FACE_SIZE, FACE_SIZE)), False
