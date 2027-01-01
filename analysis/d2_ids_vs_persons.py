"""Protocol D2 table: identity IDs per class and session next to the number of persons estimated.

  .venv/bin/python analysis/d2_ids_vs_persons.py      -> downloads/results/d2_ids_vs_persons/

Labels are only read. No per-session person estimate exists, so that column is "[TODO: authors]".
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.make_alt_labels import load_hub  # noqa: E402

SESSIONS = {"X": ["2025-07-10_morning", "2025-07-15_morning", "2025-07-17_morning"],
            "Y": ["2025-07-10_afternoon", "2025-07-17_afternoon"],
            "Z": ["2025-07-11_afternoon", "2025-07-16_afternoon"],
            "W": ["2025-07-11_morning", "2025-07-18_morning", "2025-07-25_morning"]}  # first = enrolment
TODO = "[TODO: authors]"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ids(rows, session=None):
    return {r["identity"] for r in rows if r["identity"] and session in (None, r["log_dir"])}


def table(labels, alt, classes=SESSIONS):
    """One row per class and session, then one "all" row per class (union over its sessions)."""
    hub, out = load_hub(), []
    for cls, sessions in classes.items():
        d = Path(labels) / cls
        now = read(d / "labels.csv")
        before = read(d / "labels.before_ai_2026-12-29.csv")
        other = read(Path(alt) / cls / "labels.csv")
        prof = hub.profile_only(Path(labels), cls, now)  # flagged on all of the ID's current tracks
        enrolled = ids(now, sessions[0])
        for s in [*sessions, None]:
            here = ids(now, s)
            test = s not in (None, sessions[0])
            out.append(dict(
                cls=cls, session=s or "all", role="class total" if s is None else "test" if test else "enroll",
                ids_before_ai=len(ids(before, s)), ids_locked=len(here),
                ids_enrolled=len(here & enrolled) if test else "",
                ids_not_enrolled=len(here - enrolled) if test else "",
                ids_profile_only=len(here & prof), ids_without_profile_only=len(here - prof),
                ids_alt_labels=len(ids(other, s)), persons_estimated=TODO))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", default=str(ROOT / "downloads" / "labels"))
    ap.add_argument("--alt", default=str(ROOT / "downloads" / "labels_alt"))
    ap.add_argument("--out", default=str(ROOT / "downloads" / "results" / "d2_ids_vs_persons"))
    a = ap.parse_args(argv)
    rows = table(a.labels, a.alt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ids_vs_persons.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*r.values(), sep=",")


if __name__ == "__main__":
    main()
