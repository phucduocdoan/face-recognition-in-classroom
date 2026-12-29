"""Builds the human audit set of the AI labelling pass (protocol deviation D3): downloads/review/questions_ai_audit.json
(cards of tools/review_hub, tab "Câu hỏi"), strips under downloads/review/img/audit and downloads/review/ai_audit_key.csv.

  .venv/bin/python analysis/ai_audit_build.py
Each card shows two IDs with their tracks from labels.before_ai_2026-12-29.csv; the AI answer is only in the key.
Pairs: link / merge = the two joined IDs (one random member pair for a group); "none" / link "unsure" = the test ID and
its best candidate of link_candidates.csv; propose "no" / "later" = two random members. Pairs the user had already
answered are left out. Fixed seed SEED.
"""
import csv
import json
import random
import re
from pathlib import Path

DL = Path(__file__).resolve().parents[1] / "downloads"
SEED = 20261229
QUOTA = {"same_high": 8, "same_medium": 8, "none": 8, "different": 8, "unsure": 8}
K = 6
PART = {"morning": "sáng", "afternoon": "chiều", "evening": "tối"}


def stratum(ai_answer, confidence):
    if ai_answer in ("link", "merge"):
        return "same_" + confidence
    return {"none": "none", "no": "different", "unsure": "unsure", "later": "unsure"}[ai_answer]


def read(p):
    return list(csv.DictReader(open(p, newline=""))) if p.exists() else []


def decisions(cls, rng):
    d = DL / "labels" / cls
    user = {frozenset((r["id_a"], r["id_b"])) for r in read(d / "merge_answers.before_ai_2026-12-29.csv")}
    cands = {}
    for r in sorted(read(d / "link_candidates.csv"), key=lambda r: int(r["rank"])):
        cands.setdefault(r["test_id"], []).append(r["cand_id"])
    for r in read(d / "ai_labelling_log.csv"):
        view, ans, qid = r["view"], r["answer"], r["question_id"]
        if view == "link":
            if ans == "link":
                pairs = [(qid, r["chosen_ids"])]
            else:
                pairs = [(qid, c) for c in cands.get(qid, []) if frozenset((qid, c)) not in user][:1]
        else:
            ids = re.findall(r"[A-Z]\d+", r["chosen_ids"] if ans == "merge" else qid)
            pairs = [(a, b) for n, a in enumerate(ids) for b in ids[n + 1:]]
        pairs = [p for p in pairs if frozenset(p) not in user]
        if pairs:
            a, b = rng.sample(rng.choice(pairs), 2)  # random side
            yield {"class": cls, "view": view, "ai_answer": ans, "confidence": r["confidence"], "id_a": a, "id_b": b}


def crops_of(cls, ident):
    """{session: [crop paths]} of one ID as labelled before the AI pass."""
    d = DL / "labels" / cls
    out = {}
    for t in read(d / "labels.before_ai_2026-12-29.csv"):
        if t["identity"] == ident:
            stem = f"{t['log_dir']}__{t['camera']}__{t['track_id']}__"
            out.setdefault(t["log_dir"], []).extend(sorted((d / "crops").glob(stem + "*.jpg")))
    return {s: c for s, c in sorted(out.items()) if c}


def even(items, k):
    if len(items) <= k:
        return items
    return [items[round(i * (len(items) - 1) / max(k - 1, 1))] for i in range(k)]


def images(cls, ident, qid, side):
    import cv2
    import numpy as np
    by = crops_of(cls, ident)
    assert by, f"no crops for {cls} {ident}"
    out = []
    for n, (session, paths) in enumerate(by.items()):
        strip = np.hstack([cv2.resize(cv2.imread(str(p)), (128, 128)) for p in even(paths, max(2, K // len(by)))])
        rel = f"review/img/audit/{qid}_{side}{n}.jpg"  # no ID or answer in the name
        cv2.imwrite(str(DL / rel), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
        date, part = session.split("_", 1)
        out.append({"src": rel, "caption": f"Người {side} · {date[8:]}/{date[5:7]} {PART.get(part, part)}"})
    return out


def main():
    review = DL / "review"
    answered = json.loads((review / "answers.json").read_text()) if (review / "answers.json").exists() else {}
    if any(k.startswith("audit_") for k in answered):
        raise SystemExit("audit cards already answered: not rebuilding")
    rng = random.Random(SEED)
    pool = [x for c in "XYZW" for x in decisions(c, rng)]
    picked, seen = [], set()
    for name, n in QUOTA.items():
        items = [x for x in pool if stratum(x["ai_answer"], x["confidence"]) == name]
        rng.shuffle(items)
        got = 0
        for x in items:
            key = (x["class"], frozenset((x["id_a"], x["id_b"])))
            if got < n and key not in seen:
                seen.add(key)
                picked.append(x)
                got += 1
        print(name, "available", len(items), "picked", got)
    rng.shuffle(picked)
    (review / "img/audit").mkdir(parents=True, exist_ok=True)
    qs = []
    for i, x in enumerate(picked, 1):
        x["card_id"] = f"audit_{i:02d}"
        ims = images(x["class"], x["id_a"], x["card_id"], "A") + images(x["class"], x["id_b"], x["card_id"], "B")
        qs.append({"id": x["card_id"], "group": "Kiểm tra gán nhãn (40 cặp)", "text": "Cùng một người?",
                   "images": ims, "options": [{"value": "yes", "label": "Có"}, {"value": "no", "label": "Không"},
                                              {"value": "unsure", "label": "Không rõ"}]})
    (review / "questions_ai_audit.json").write_text(json.dumps(qs, ensure_ascii=False, indent=1))
    with open(review / "ai_audit_key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["card_id", "class", "view", "ai_answer", "confidence", "id_a", "id_b"], lineterminator="\n")
        w.writeheader()
        w.writerows(picked)
    print(len(qs), "cards, seed", SEED)


if __name__ == "__main__":
    main()
