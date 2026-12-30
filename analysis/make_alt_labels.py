"""Alternative labels for the sensitivity analysis (protocol deviation D3), declared before the label lock.

  .venv/bin/python analysis/make_alt_labels.py --cls X      -> downloads/labels_alt/X/labels.csv
The current labels, plus one change: every "Ghép buổi" test ID (no track in the enrolment session) that is still
unlinked (link_answers.csv says none or unsure, or it was never answered; "later" counts as never answered) is
linked to its cosine top-1 enrolment candidate (the list of analysis/link_candidates.py), unless that creates a
clash (analysis/label_clash_check.py). Links are made from the highest cosine down, so of two test IDs that
would clash under one candidate the closer one gets it. A skipped ID gets no second choice. The candidates and
their means come from the current labels only. The current labels are not changed.
"""
import argparse
import csv
import importlib.util
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.label_clash_check import Boxes, groups_clash, read_rows  # noqa: E402

OPEN = (None, "none", "unsure", "later")


def load_hub():
    spec = importlib.util.spec_from_file_location("hub", ROOT / "tools/review_hub/server.py")
    hub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hub)
    return hub


def make(data, cls, logs, enrol=None):
    """(rows of the alternative labels, links [(test_id, cand_id, cosine)], skipped for a clash, same form)."""
    hub = load_hub()
    cands = hub.link_candidates(data, cls, logs=Path(logs), enrol=enrol)
    answers = {i: r["answer"] for i, r in hub.load_link_answers(data, cls).items()}
    rows = read_rows(Path(data) / cls / "labels.csv")
    tracks = {}
    for r in rows:
        if r["identity"]:
            tracks.setdefault(r["identity"], []).append(r)
    todo = sorted(((r["cands"][0][0], i, r["cands"][0][1]) for i, r in cands.items()
                   if r["cands"] and answers.get(i) in OPEN), key=lambda x: (-x[0], x[1]))
    boxes, links, skipped = Boxes(logs), [], []
    for cos, i, c in todo:
        if groups_clash(boxes, tracks[i], tracks[c]):
            skipped.append((i, c, cos))
            continue
        for r in tracks[i]:
            r["identity"] = c
        tracks[c] += tracks.pop(i)
        links.append((i, c, cos))
    return rows, links, skipped


def id_counts(rows):
    out = {}
    for r in rows:
        if r["identity"]:
            out.setdefault(r["log_dir"], set()).add(r["identity"])
    return {s: len(v) for s, v in sorted(out.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cls", required=True)
    ap.add_argument("--data", default=str(ROOT / "downloads" / "labels"))
    ap.add_argument("--out", default=str(ROOT / "downloads" / "labels_alt"))
    ap.add_argument("--logs", default=str(ROOT / "downloads" / "logs"))
    ap.add_argument("--enrol", help="enrolment session (default: the class's first session)")
    a = ap.parse_args(argv)
    if Path(a.out).resolve() == Path(a.data).resolve():
        ap.error("--out must differ from --data: the primary labels are never overwritten")
    if not (Path(a.data) / a.cls / "track_emb.npz").is_file():
        ap.error("no track_emb.npz: candidates cannot be ranked")
    before = id_counts(read_rows(Path(a.data) / a.cls / "labels.csv"))
    rows, links, skipped = make(a.data, a.cls, a.logs, a.enrol)
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    out = Path(a.out) / a.cls / "labels.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    load_hub()._atomic_write(out, buf.getvalue())
    print(f"{out}: {len(links)} links added, {len(skipped)} skipped for a clash "
          f"({' '.join(f'{i}>{c}' for i, c, _ in skipped) or '-'})")
    print("IDs per session, before -> after:", ", ".join(f"{s} {n} -> {id_counts(rows)[s]}" for s, n in before.items()))


if __name__ == "__main__":
    main()
