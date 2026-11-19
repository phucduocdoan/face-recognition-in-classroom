import pytest

from core.decision import UNKNOWN, decide


def test_accepts_when_all_three_conditions_hold():
    neighbors = [("a", 0.80), ("a", 0.75), ("a", 0.70), ("a", 0.65), ("b", 0.55)]
    d = decide(neighbors, tau=0.6, delta=0.1, rho=0.8)
    assert d.label == "a"
    assert d.score == pytest.approx(0.80)
    assert d.second_score == pytest.approx(0.55)
    assert d.vote_ratio == pytest.approx(0.8)


def test_rejects_below_tau():
    d = decide([("a", 0.59), ("a", 0.58)], tau=0.6, delta=0.0, rho=0.0)
    assert d.label == UNKNOWN
    assert d.candidate == "a"


def test_rejects_when_second_identity_is_too_close():
    neighbors = [("a", 0.70), ("b", 0.65)] + [("a", 0.6)] * 8
    d = decide(neighbors, tau=0.6, delta=0.1, rho=0.0)
    assert d.label == UNKNOWN
    assert d.second_score == pytest.approx(0.65)


def test_rejects_when_consensus_is_too_low():
    neighbors = [("a", 0.9)] + [("b", 0.5)] * 3
    d = decide(neighbors, tau=0.6, delta=0.1, rho=0.8)
    assert d.label == UNKNOWN
    assert d.vote_ratio == pytest.approx(0.25)


def test_baseline_is_cosine_top1_with_threshold():
    # delta=0, rho=0: the nearest vector decides, even against a majority of other votes.
    neighbors = [("a", 0.9)] + [("b", 0.85)] * 9
    assert decide(neighbors, tau=0.6, delta=0.0, rho=0.0).label == "a"


def test_candidate_is_highest_score_not_most_votes():
    neighbors = [("a", 0.9), ("b", 0.7), ("b", 0.7), ("b", 0.7)]
    d = decide(neighbors, tau=0.6, delta=0.1, rho=0.5)
    assert d.candidate == "a"
    assert d.label == UNKNOWN  # a holds only 25% of the votes


def test_single_identity_has_no_second_candidate():
    d = decide([("a", 0.7)] * 5, tau=0.6, delta=0.1, rho=0.8)
    assert d.label == "a"
    assert d.second_score == -1.0


def test_empty_and_padding_results_are_unknown():
    # FAISS pads with -1 indices, which the database maps to UNKNOWN.
    assert decide([], tau=0.6, delta=0.1, rho=0.8).label == UNKNOWN
    assert decide([(UNKNOWN, -1.0)] * 3, tau=0.6, delta=0.1, rho=0.8).label == UNKNOWN


def test_padding_does_not_dilute_vote_ratio():
    # A gallery smaller than K: missing slots must not count against the candidate.
    neighbors = [("a", 0.7)] * 4 + [(UNKNOWN, -1.0)] * 6
    assert decide(neighbors, tau=0.6, delta=0.1, rho=0.8).label == "a"
