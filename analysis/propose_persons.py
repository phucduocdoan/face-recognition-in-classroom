"""Proposed person groups: which current IDs of a class are probably one person (read-only, nothing is written).

  .venv/bin/python analysis/propose_persons.py --cls X [--thr 0.45]      -> JSON on stdout
Constrained average-linkage agglomerative clustering on the cosine of the ID embeddings (L2-normalised mean of the ID's
track embeddings): the two groups with the highest average cosine are merged while it is >= thr, never when a member
pair was in the same clip at the same time or was answered "no" in merge_answers.csv. The class-level logic is
proposals() in tools/review_hub/server.py (the hub's "Nhóm đề xuất" tab uses the same function).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def agglomerate(S, thr, blocked):
    """S: n x n cosine matrix. blocked(a, b) -> True when the index lists a and b must not be merged (a property of
    member pairs, so a merged group inherits it). Returns the groups (index lists), singletons included."""
    n = len(S)
    total = np.array(S, dtype=float)  # total[i][j] = sum of the member-pair cosines of groups i and j
    size = np.ones(n)
    alive = np.ones(n, bool)
    banned = np.eye(n, dtype=bool)
    groups = [[i] for i in range(n)]
    while n > 1:
        avg = np.where(banned | ~alive[:, None] | ~alive[None, :], -np.inf, total / np.outer(size, size))
        i, j = divmod(int(avg.argmax()), n)
        if not avg[i, j] >= thr:
            break
        if blocked(groups[i], groups[j]):
            banned[i, j] = banned[j, i] = True
            continue
        total[i, :] += total[j, :]
        total[:, i] += total[:, j]
        size[i] += size[j]
        alive[j] = False
        banned[i, :] |= banned[j, :]
        banned[:, i] |= banned[:, j]
        banned[i, i] = True
        groups[i] += groups[j]
    return [g for k, g in enumerate(groups) if alive[k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cls", required=True)
    ap.add_argument("--thr", type=float, default=None, help="average cosine cut (default 0.45, clamped to 0.3-0.9)")
    ap.add_argument("--data", default=str(ROOT / "downloads" / "labels"))
    ap.add_argument("--logs", default=str(ROOT / "downloads" / "logs"), help="clip logs, for the same-clip clashes")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("hub", ROOT / "tools/review_hub/server.py")
    hub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hub)
    if a.cls not in hub.class_list(a.data):
        ap.error(f"unknown class {a.cls}")
    if not Path(a.logs).is_dir():
        ap.error(f"no logs folder {a.logs}: same-clip clashes could not be checked")
    print(json.dumps(hub.proposals(a.data, a.cls, Path(a.logs), a.thr), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
