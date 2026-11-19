from collections import Counter
from dataclasses import dataclass
from typing import Sequence, Tuple

UNKNOWN = "unknown"


@dataclass(frozen=True)
class Decision:
    """Open-set decision for one face query.

    label is the accepted identity or UNKNOWN. candidate, score, second_score and vote_ratio
    are kept even when the face is rejected so that offline analysis can see why.
    """
    label: str
    candidate: str
    score: float
    second_score: float
    vote_ratio: float


def decide(neighbors: Sequence[Tuple[str, float]],
           tau: float,
           delta: float,
           rho: float) -> Decision:
    """Accept the best identity among the top-K neighbors only if all three conditions hold.

    neighbors: (label, cosine) pairs returned by FAISS for one query.
    Each identity is scored by its highest cosine among the neighbors. The best identity is
    accepted iff
      1. its score >= tau,
      2. its score exceeds the best other identity by >= delta,
      3. at least a fraction rho of the K neighbors belong to it.

    delta=0 and rho=0 reduce this to cosine top-1 with a rejection threshold (baseline B0).
    """
    neighbors = [(label, float(score)) for label, score in neighbors if label != UNKNOWN]
    if not neighbors:
        return Decision(UNKNOWN, UNKNOWN, -1.0, -1.0, 0.0)

    best_score_by_label = {}
    for label, score in neighbors:
        if score > best_score_by_label.get(label, -1.0):
            best_score_by_label[label] = score

    ranked = sorted(best_score_by_label.items(), key=lambda item: item[1], reverse=True)
    candidate, score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -1.0
    vote_ratio = Counter(label for label, _ in neighbors)[candidate] / len(neighbors)

    accepted = score >= tau and score - second_score >= delta and vote_ratio >= rho
    return Decision(candidate if accepted else UNKNOWN, candidate, score, second_score, vote_ratio)
