from analysis.track_cluster import CLASSES as SESSIONS
from tools.class_overview import CLASSES, clips_by_length, pick_view, session_of


def test_session_of_splits_at_noon():
    assert session_of("a/20250710081910406.MOV") == ("2025-07-10_morning", "08:19:10")
    assert session_of("a/20250711115959000_X_video.mov")[0] == "2025-07-11_morning"
    assert session_of("a/20250711120000000_X_video.mov")[0] == "2025-07-11_afternoon"
    assert session_of("a/20250717182204330_X_video.mov")[0] == "2025-07-17_evening"
    assert session_of("a/no_timestamp.mov") is None


def test_clips_by_length_skips_short_clips_only_when_a_longer_one_exists():
    clips = [{"duration_s": s} for s in (7, 300, 19.9, 45)]
    assert [c["duration_s"] for c in clips_by_length(clips)] == [300, 45]
    assert [c["duration_s"] for c in clips_by_length([{"duration_s": 7}, {"duration_s": 9}])] == [9, 7]


def test_pick_view_needs_a_clear_winner():
    assert pick_view({"a": 90, "b": 40}) == "a"
    assert pick_view({"a": 45, "b": 40}) is None
    assert pick_view({"a": 20, "b": 2}) is None
    assert pick_view({}) is None


def test_classes_come_from_track_cluster():
    assert list(CLASSES) == list(SESSIONS)
    for c, sessions in SESSIONS.items():
        assert [s for s, _ in CLASSES[c]] == sessions and [r for _, r in CLASSES[c]] == ["enroll"] + ["test"] * (len(sessions) - 1)
