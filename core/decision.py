from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

UNKNOWN = "unknown"
# How the vote ratio is normalised. "k": count / (number of neighbors returned, K), the paper's rule.
# "candidate": count / min(K, number of gallery vectors of the candidate identity), which removes the
# floor "no acceptance below rho * K vectors" (docs/confirmatory_protocol.md, section 10).
VOTE_NORMS = ("k", "candidate")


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
           rho: float,
           vote_norm: str = "k",
           label_counts: Optional[Mapping[str, int]] = None) -> Decision:
    """Accept the best identity among the top-K neighbors only if all three conditions hold.

    neighbors: (label, cosine) pairs returned by FAISS for one query.
    Each identity is scored by its highest cosine among the neighbors. The best identity is
    accepted iff
      1. its score >= tau,
      2. its score exceeds the best other identity by >= delta,
      3. at least a fraction rho of the K neighbors belong to it.

    delta=0 and rho=0 reduce this to cosine top-1 with a rejection threshold (baseline B0).

    vote_norm "k" (default) divides the candidate's neighbor count by the number of neighbors.
    vote_norm "candidate" divides it by min(number of neighbors, label_counts[candidate]), the
    number of gallery vectors of the candidate (label_counts: label -> vectors in the gallery,
    required then). Everything else is identical.
    """
    if vote_norm not in VOTE_NORMS:
        raise ValueError(f"vote_norm must be one of {VOTE_NORMS}, not {vote_norm!r}")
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
    denominator = len(neighbors)
    if vote_norm == "candidate":
        if label_counts is None or label_counts.get(candidate, 0) < 1:
            raise ValueError(f"vote_norm 'candidate' needs label_counts with the vectors of {candidate!r}")
        denominator = min(denominator, int(label_counts[candidate]))
    vote_ratio = Counter(label for label, _ in neighbors)[candidate] / denominator

    accepted = score >= tau and score - second_score >= delta and vote_ratio >= rho
    return Decision(candidate if accepted else UNKNOWN, candidate, score, second_score, vote_ratio)
