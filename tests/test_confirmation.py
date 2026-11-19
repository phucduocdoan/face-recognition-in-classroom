import pytest

from core.confirmation import (Observation, RecognitionCounter, confirm_by_recognitions,
                               confirm_by_track_time)
from core.decision import UNKNOWN


def obs(time, label, camera="c1", track_id=1):
    return Observation(time=time, camera=camera, track_id=track_id, label=label)


def test_first_recognition_confirms_when_n_min_is_one():
    result = confirm_by_recognitions([obs(3.0, "a"), obs(5.0, "a")], n_min=1, min_gap=0.0)
    assert result == {"a": 3.0}


def test_single_wrong_recognition_does_not_confirm():
    result = confirm_by_recognitions([obs(1.0, "a"), obs(2.0, "b"), obs(4.0, "a")],
                                     n_min=2, min_gap=1.0)
    assert result == {"a": 4.0}


def test_recognitions_closer_than_min_gap_count_once():
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    assert confirm_by_recognitions([obs(t, "a") for t in times], n_min=2, min_gap=1.0) == {}


def test_same_moment_from_two_cameras_counts_once():
    observations = [obs(10.0, "a", camera="c1"), obs(10.1, "a", camera="c2")]
    assert confirm_by_recognitions(observations, n_min=2, min_gap=1.0) == {}


def test_unknown_is_never_counted():
    observations = [obs(t, UNKNOWN) for t in range(10)]
    assert confirm_by_recognitions(observations, n_min=1, min_gap=0.0) == {}


def test_counter_reports_confirmation_once():
    counter = RecognitionCounter(n_min=2, min_gap=1.0)
    assert counter.add("a", 0.0) is False
    assert counter.add("a", 1.0) is True
    assert counter.add("a", 2.0) is False
    assert counter.confirmed_at == {"a": 1.0}


def test_track_time_carries_label_over_rejected_observations():
    # One accepted recognition, then 9 rejected ones on the same track: 10 * 0.2 s on screen.
    observations = [obs(0.0, "a")] + [obs(0.2 * i, UNKNOWN) for i in range(1, 10)]
    result = confirm_by_track_time(observations, d_min=2.0, interval=0.2)
    assert result == {"a": pytest.approx(2.0)}


def test_track_time_shows_how_one_error_is_amplified():
    # The weakness the paper must measure: one wrong label held by a long track.
    observations = [obs(0.0, "b")] + [obs(0.2 * i, UNKNOWN) for i in range(1, 100)]
    assert "b" in confirm_by_track_time(observations, d_min=5.0, interval=0.2)
    assert confirm_by_recognitions(observations, n_min=2, min_gap=1.0) == {}


def test_track_takes_latest_accepted_label():
    observations = [obs(0.0, "a"), obs(0.2, UNKNOWN), obs(0.4, "b"), obs(0.6, UNKNOWN)]
    result = confirm_by_track_time(observations, d_min=0.0, interval=0.2)
    assert result == {"a": pytest.approx(0.4), "b": pytest.approx(0.4)}


def test_track_time_is_merged_across_cameras():
    observations = [obs(0.0, "a", camera="c1"), obs(0.0, "a", camera="c2")]
    result = confirm_by_track_time(observations, d_min=0.0, interval=0.2)
    assert result == {"a": pytest.approx(0.2)}


def test_untracked_faces_do_not_carry_labels():
    observations = [obs(0.0, "a", track_id=-1), obs(0.2, UNKNOWN, track_id=-1)]
    result = confirm_by_track_time(observations, d_min=0.0, interval=0.2)
    assert result == {"a": pytest.approx(0.2)}
