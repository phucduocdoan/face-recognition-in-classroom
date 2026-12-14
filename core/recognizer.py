import time
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from core.confirmation import EPS, RecognitionCounter
from core.database import FaceIndexDatabase
from core.decision import UNKNOWN, Decision, decide
from core.resolver import LabelResolver

# (index of the face in the batch, student label, score) for each student confirmed by a batch
Confirmed = List[Tuple[int, str, float]]


def _query(face_index: FaceIndexDatabase, embeddings: np.ndarray, top_k: int):
    start_query = time.time()
    results_batch = face_index.query_batch(embeddings, k=top_k)
    return results_batch, 1.0 / (time.time() - start_query + 1e-6)


def _draw_label(frame, x1, y1, text):
    cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


class TrackTimeCounter:
    """Online rule B3: a student is present after d_min seconds on screen.

    Same result as core.confirmation.confirm_by_track_time on the observations added so far
    (observations must come in time order). A track takes the label of its latest accepted
    recognition and keeps it on later observations, including rejected ones; each covers
    [time, time + interval) and overlapping coverage of one student counts once.
    """

    def __init__(self, d_min: float, interval: float):
        self.d_min = d_min
        self.interval = interval
        self.track_label: Dict[int, str] = {}
        self.covered: Dict[str, float] = {}
        self.end: Dict[str, float] = {}
        self.confirmed_at: Dict[str, float] = {}

    def add(self, track_id: int, label: str, time: float) -> Optional[str]:
        """Adds one observation (label may be UNKNOWN); returns a newly confirmed label."""
        if track_id < 0:  # untracked face: nothing to carry
            carried = label if label != UNKNOWN else None
        else:
            if label != UNKNOWN:
                self.track_label[track_id] = label
            carried = self.track_label.get(track_id)
        if carried is None:
            return None
        stop = time + self.interval
        self.covered[carried] = self.covered.get(carried, 0.0) + max(
            0.0, stop - max(time, self.end.get(carried, -float('inf'))))
        self.end[carried] = max(stop, self.end.get(carried, stop))
        if carried not in self.confirmed_at and self.covered[carried] >= self.d_min - EPS:
            self.confirmed_at[carried] = time
            return carried
        return None


class FaceRecognizer:
    """Method of the paper: open-set decision per face (tau, delta, rho over the top-K
    neighbors), labels carried along ByteTrack tracks for display, and attendance by one of
    two confirmation rules.

    Default (B0-B2, B4): a student is confirmed after n_min accepted recognitions at least
    min_gap seconds apart. rule="B3": confirmed after d_min seconds on screen, where a track
    keeps its label through rejected faces and each recognition covers `interval` seconds
    (frame_skip_recognition / fps). With skip_unaligned, faces flagged as not aligned in
    `recognize` are dropped before the search, as the paper does.
    """

    def __init__(self,
                 index_path: str,
                 label_path: str,
                 dict_id_to_name: Dict[str, str],
                 tau: float = 0.6,
                 delta: float = 0.1,
                 rho: float = 0.8,
                 top_k: int = 200,
                 n_min: int = 3,
                 min_gap: float = 2.0,
                 rule: str = 'B4',
                 d_min: float = 1.0,
                 interval: float = 0.2,
                 skip_unaligned: bool = True):

        self.face_index = FaceIndexDatabase(dim=512, use_cosine=True)
        self.face_index.load(index_path, label_path)
        self.id_to_name = dict_id_to_name
        self.tau = tau
        self.delta = delta
        self.rho = rho
        self.top_k = top_k
        self.skip_unaligned = skip_unaligned
        self.by_track_time = rule == 'B3'
        self.counter = (TrackTimeCounter(d_min, interval) if self.by_track_time
                        else RecognitionCounter(n_min, min_gap))

        self.track_decision: Dict[int, Decision] = {}  # track_id -> latest accepted decision

    def recognize(self, embeddings: np.ndarray, track_ids: Sequence[int],
                  video_time: float,
                  aligned: Optional[Sequence[bool]] = None) -> Tuple[Confirmed, float]:
        """Returns the students confirmed by this batch as (face index, label, score).

        aligned flags each face (FaceAligner.align); with skip_unaligned the others are skipped.
        """
        keep = (np.flatnonzero(np.asarray(aligned, dtype=bool))
                if aligned is not None and self.skip_unaligned
                else np.arange(len(embeddings)))
        if len(keep) == 0:
            return [], 0.0
        results_batch, fps_query = _query(self.face_index, embeddings[keep], self.top_k)
        confirmed = []
        for idx, results in zip(keep, results_batch):
            idx, track_id = int(idx), int(track_ids[idx])
            d = decide(results, self.tau, self.delta, self.rho)
            if d.label != UNKNOWN and track_id >= 0:
                self.track_decision[track_id] = d
            if self.by_track_time:
                label = self.counter.add(track_id, d.label, video_time)
                if label is not None:
                    score = self.track_decision[track_id].score if track_id >= 0 else d.score
                    confirmed.append((idx, label, score))
            elif d.label != UNKNOWN and self.counter.add(d.label, video_time):
                confirmed.append((idx, d.label, d.score))
        return confirmed, fps_query

    def confirmed_label(self, track_id: int) -> Optional[str]:
        """Label of the track if that student is already confirmed present."""
        d = self.track_decision.get(int(track_id))
        return d.label if d is not None and d.label in self.counter.confirmed_at else None

    def annotate_faces(self, frame, xyxy: np.ndarray, track_ids: Sequence[int]):
        for (x1, y1, _, _), track_id in zip(xyxy.astype(int), track_ids):
            d = self.track_decision.get(int(track_id))
            if d is not None:
                name = self.id_to_name.get(d.label, d.label) if self.id_to_name else d.label
                _draw_label(frame, x1, y1, f"{name} T{track_id} Sim:{d.score:.2f}")
        return frame


class LegacyRecognizer:
    """Recognizer of the first paper version (branch main), kept to reproduce its numbers.

    The label is the majority of the top-K neighbors if it holds at least majority_ratio of
    them, scored by its highest cosine. A track keeps its label and switches only when another
    label scores sim_margin_update higher. A student is recorded the first time a track holds
    the label with a score of at least sim_threshold.
    """

    def __init__(self,
                 index_path: str,
                 label_path: str,
                 dict_id_to_name: Dict[str, str],
                 sim_threshold: float = 0.6,
                 majority_ratio: float = 0.7,
                 top_k: int = 100,
                 sim_margin_update: float = 0.1):

        self.face_index = FaceIndexDatabase(dim=512, use_cosine=True)
        self.face_index.load(index_path, label_path)
        self.id_to_name = dict_id_to_name
        self.sim_threshold = sim_threshold
        self.label_resolver = LabelResolver('soft', majority_ratio, score_strategy='max')
        self.top_k = top_k
        self.sim_margin_update = sim_margin_update

        self.best_face_memory: Dict[int, Tuple[float, str]] = {}  # track_id -> (sim, label)
        self.recorded = set()

    def recognize(self, embeddings: np.ndarray, track_ids: Sequence[int],
                  video_time: float, aligned=None) -> Tuple[Confirmed, float]:
        results_batch, fps_query = _query(self.face_index, embeddings, self.top_k)
        for track_id, results in zip(track_ids, results_batch):
            best_label, best_sim = self.label_resolver(results)
            prev_sim, prev_label = self.best_face_memory.get(track_id, (-1, UNKNOWN))

            if prev_label != UNKNOWN:
                if best_label != prev_label and best_sim >= prev_sim + self.sim_margin_update:
                    self.best_face_memory[track_id] = (best_sim, best_label)
                elif best_label == prev_label and best_sim > prev_sim:
                    self.best_face_memory[track_id] = (best_sim, best_label)
            else:
                self.best_face_memory[track_id] = (best_sim, best_label)

        confirmed = []
        for idx, track_id in enumerate(track_ids):
            sim, label = self.best_face_memory[track_id]
            if label != UNKNOWN and label not in self.recorded and sim >= self.sim_threshold:
                self.recorded.add(label)
                confirmed.append((idx, label, sim))
        return confirmed, fps_query

    def _shown_label(self, track_id: int) -> Optional[Tuple[float, str]]:
        sim, label = self.best_face_memory.get(int(track_id), (-1, UNKNOWN))
        return (sim, label) if label != UNKNOWN and sim >= self.sim_threshold else None

    def confirmed_label(self, track_id: int) -> Optional[str]:
        shown = self._shown_label(track_id)
        return shown[1] if shown is not None and shown[1] in self.recorded else None

    def annotate_faces(self, frame, xyxy: np.ndarray, track_ids: Sequence[int]):
        for (x1, y1, _, _), track_id in zip(xyxy.astype(int), track_ids):
            shown = self._shown_label(track_id)
            if shown is not None:
                sim, label = shown
                name = self.id_to_name.get(label, label) if self.id_to_name else label
                _draw_label(frame, x1, y1, f"{name} T{track_id} Sim:{sim:.2f}")
        return frame
