import time
from typing import Tuple

import cv2
import numpy as np
from ultralytics import YOLO


class FaceDetector:
    def __init__(self, model_path: str, device: str = 'cuda', conf: float = 0.25, half: bool = False):
        self.model = YOLO(model_path).to(device)
        self.conf = conf
        self.half = half and device == 'cuda'

    def detect(self, frame):
        """Detects and tracks faces with ByteTrack (track ids persist across calls)."""
        start_time = time.time()
        results = self.model.track(
            frame,
            tracker='bytetrack.yaml',
            persist=True,
            verbose=False,
            conf=self.conf,
            half=self.half,
            imgsz=640,
        )
        elapsed = time.time() - start_time
        fps_detect = 1.0 / (elapsed + 1e-6)

        boxes = results[0].boxes if results and len(results) > 0 else []
        return boxes, fps_detect


def box_arrays(boxes) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyxy float (n, 4), track_ids int (n,), confs float (n,)); track id -1 = untracked."""
    if len(boxes) == 0:
        return np.empty((0, 4), np.float32), np.empty(0, np.int64), np.empty(0, np.float32)
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    if boxes.id is None:
        track_ids = np.full(len(xyxy), -1, np.int64)
    else:
        track_ids = boxes.id.cpu().numpy().astype(np.int64)
    return xyxy, track_ids, confs


def draw_boxes(frame, xyxy):
    for x1, y1, x2, y2 in xyxy.astype(int):
        cv2.rectangle(frame, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=2)
    return frame
