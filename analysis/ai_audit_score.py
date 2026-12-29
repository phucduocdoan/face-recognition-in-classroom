"""Agreement of the human audit with the AI labelling: downloads/review/answers.json against ai_audit_key.csv.

  .venv/bin/python analysis/ai_audit_score.py
Agreement = the human answer equals the AI decision (link / merge = yes, none / no = no), with a Wilson 95% interval;
a human "unsure" on such a card counts as not agreeing. The AI's own unsure cards are not decisions: their human
answers are only counted. "overall" is the unweighted pool of the decision cards (the sample is stratified).
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECT = {"link": "yes", "merge": "yes", "none": "no", "no": "no"}
STRATA = ("same_high", "same_medium", "none", "different")


def wilson(k, n, z=1.959964):
    if n == 0:
        return (math.nan, math.nan)
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def stratum(row):
    a = row["ai_answer"]
    if a in ("link", "merge"):
        return "same_" + row["confidence"]
    return {"none": "none", "no": "different"}.get(a, "unsure")


def score(key_rows, answers):
    """{"agree": {stratum: (k, n)}, "unsure": Counter of human answers, "missing": [card ids], "disagree": [rows]}."""
    agree = {s: [0, 0] for s in STRATA + ("overall",)}
    unsure, missing, disagree = Counter(), [], []
    for r in key_rows:
        human = (answers.get(r["card_id"]) or {}).get("answer")
        if not human:
            missing.append(r["card_id"])
            continue
        s = stratum(r)
        if s == "unsure":
            unsure[human] += 1
            continue
        ok = human == EXPECT[r["ai_answer"]]
        for name in (s, "overall"):
            agree[name][0] += ok
            agree[name][1] += 1
        if not ok:
            disagree.append({**r, "human": human})
    return {"agree": {s: tuple(v) for s, v in agree.items()}, "unsure": unsure, "missing": missing, "disagree": disagree}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--answers", default=ROOT / "downloads/review/answers.json")
    ap.add_argument("--key", default=ROOT / "downloads/review/ai_audit_key.csv")
    a = ap.parse_args(argv)
    with open(a.key, newline="") as f:
        key = list(csv.DictReader(f))
    answers = json.loads(Path(a.answers).read_text()) if Path(a.answers).exists() else {}
    r = score(key, answers)
    for s, (k, n) in r["agree"].items():
        lo, hi = wilson(k, n)
        print(f"{s:12s} {k}/{n}" + (f" = {k / n:.3f}  [{lo:.3f}, {hi:.3f}]" if n else ""))
    print("AI unsure cards, human answers:", dict(r["unsure"]))
    print("unanswered:", len(r["missing"]))
    print("disagreements:")
    for d in r["disagree"]:
        print(f"  {d['card_id']} {d['class']} {d['view']} {d['id_a']}-{d['id_b']} ai={d['ai_answer']}({d['confidence']}) human={d['human']}")


if __name__ == "__main__":
    main()
