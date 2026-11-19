from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from core.decision import UNKNOWN


@dataclass(frozen=True)
class Observation:
    """One recognition attempt on a tracked face.

    time is in seconds on a clock shared by all cameras of the session.
    label is the accepted identity or UNKNOWN.
    """
    time: float
    camera: str
    track_id: int
    label: str


class RecognitionCounter:
    """Confirms a student after n_min accepted recognitions that are at least min_gap seconds
    apart.

    Only real recognitions are counted, never labels carried along a track, so one wrong
    recognition cannot be multiplied by the tracker. Recognitions closer than min_gap
    (nearby frames, or the same moment seen by several cameras) count once.
    Recognitions must be added in time order.
    """

    def __init__(self, n_min: int, min_gap: float):
        self.n_min = n_min
        self.min_gap = min_gap
        self.counts: Dict[str, int] = {}
        self.last_counted: Dict[str, float] = {}
        self.confirmed_at: Dict[str, float] = {}

    def add(self, label: str, time: float) -> bool:
        """Returns True when this recognition confirms the student for the first time."""
        if label == UNKNOWN or label in self.confirmed_at:
            return False
        last = self.last_counted.get(label)
        if last is not None and time - last < self.min_gap:
            return False
        self.last_counted[label] = time
        self.counts[label] = self.counts.get(label, 0) + 1
        if self.counts[label] >= self.n_min:
            self.confirmed_at[label] = time
            return True
        return False


def confirm_by_recognitions(observations: Iterable[Observation],
                            n_min: int,
                            min_gap: float) -> Dict[str, float]:
    """Present students and the time each was confirmed.

    n_min=1, min_gap=0 marks a student present on the first accepted recognition
    (the per-image baselines B0-B2).
    """
    counter = RecognitionCounter(n_min, min_gap)
    for obs in sorted(observations, key=lambda o: o.time):
        counter.add(obs.label, obs.time)
    return dict(counter.confirmed_at)


# Frame times are floats (frame_idx / fps), so touching intervals and totals are off by ~1e-16.
EPS = 1e-9


def _union_length(intervals: List[Tuple[float, float]]) -> float:
    merged: List[List[float]] = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1] + EPS:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return sum(stop - start for start, stop in merged)


def confirm_by_track_time(observations: Iterable[Observation],
                          d_min: float,
                          interval: float) -> Dict[str, float]:
    """Present students and their on-screen time, with labels carried along tracks.

    A track takes the label of its latest accepted recognition and keeps it on later
    observations, including rejected ones. Each observation of a labelled track covers
    [time, time + interval). Coverage is merged across cameras so the same moment is not
    counted twice. A student is present when the merged time reaches d_min.
    """
    track_label: Dict[Tuple[str, int], str] = {}
    intervals: Dict[str, List[Tuple[float, float]]] = {}
    for obs in sorted(observations, key=lambda o: o.time):
        key = (obs.camera, obs.track_id)
        if obs.track_id < 0:  # untracked face: nothing to carry
            label = obs.label if obs.label != UNKNOWN else None
        else:
            if obs.label != UNKNOWN:
                track_label[key] = obs.label
            label = track_label.get(key)
        if label is not None:
            intervals.setdefault(label, []).append((obs.time, obs.time + interval))

    on_screen = {label: _union_length(spans) for label, spans in intervals.items()}
    return {label: seconds for label, seconds in on_screen.items() if seconds >= d_min - EPS}
