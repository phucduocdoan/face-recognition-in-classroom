"""Cross-session link candidates of a class: for every ID absent from the enrolment (first) session, the closest
enrolment IDs. Same function as the hub's "Ghép buổi" view (link_candidates in tools/review_hub/server.py).

  .venv/bin/python analysis/link_candidates.py --cls X      -> downloads/labels/X/link_candidates.csv
"""
import argparse
import csv
import importlib.util
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cls", required=True)
    ap.add_argument("--data", default=str(ROOT / "downloads" / "labels"))
    ap.add_argument("--logs", default=str(ROOT / "downloads" / "logs"), help="clip logs, for the same-clip clashes")
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("hub", ROOT / "tools/review_hub/server.py")
    hub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hub)
    if a.cls not in hub.class_list(a.data):
        ap.error(f"unknown class {a.cls}")
    if not Path(a.logs).is_dir():
        ap.error(f"no logs folder {a.logs}: same-clip clashes could not be checked")
    if not (Path(a.data) / a.cls / "track_emb.npz").is_file():
        ap.error("no track_emb.npz: candidates cannot be ranked")
    res = hub.link_candidates(a.data, a.cls, logs=Path(a.logs))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(("test_id", "test_session", "rank", "cand_id", "cos"))
    for i, r in res.items():
        for n, (cos, c) in enumerate(r["cands"], 1):
            w.writerow((i, ";".join(r["sessions"]), n, c, f"{cos:.4f}"))
    out = Path(a.data) / a.cls / "link_candidates.csv"
    hub._atomic_write(out, buf.getvalue())
    print(f"{out}: {len(res)} test IDs")


if __name__ == "__main__":
    main()
