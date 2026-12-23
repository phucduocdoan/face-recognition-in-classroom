"""Gives every unlabelled cluster with >= MIN_TRACKS tracks a new ID (to be merged into persons afterwards).

  .venv/bin/python tools/review_hub/auto_label.py --cls Y [--by_session]
labels.csv is first copied to labels.before_auto_<timestamp>.csv (restore = copy it back; a class without labels.csv
had no labels: delete labels.csv). Stop the hub first (the file lock only keeps a save from interleaving; an open page
shows the old labels). The hub's undo stack (hub_undo.json) is reset when IDs were given: its older steps would
overwrite the new IDs; the copy of labels.csv is the way back. --by_session: each (cluster, session) part gets its own ID, because clusters often
mix people across sessions. Tracks that already have an ID or a status are left alone.
"""
import argparse
import importlib.util
import json
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("hub", HERE / "server.py")
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)


def auto_label(data, cls, by_session=False):
    """Returns {"new_ids", "tracks", "clusters", "backup", "undo_reset"}. Numbering also skips IDs named in merge_answers.csv, so an
    ID that was merged away is not reused (its old answers would then apply to another person)."""
    if not hub.OLD.CLASS_RE.match(cls) or cls not in hub.class_list(data):
        raise ValueError("bad class")
    with hub.locked(data, cls):
        st = hub._state(data, cls)
        used = hub.retired_ids(data, cls)
        lab, backup = Path(data) / cls / "labels.csv", None
        if lab.exists():
            backup = lab.with_name(f"labels.before_auto_{time.strftime('%Y%m%d_%H%M%S')}.csv")
            n = 1
            while backup.exists():
                n += 1
                backup = backup.with_name(f"{backup.stem.split('-')[0]}-{n}.csv")
            shutil.copy2(lab, backup)
        res = {"new_ids": 0, "tracks": 0, "clusters": 0, "backup": str(backup) if backup else None,
               "undo_reset": False}
        for _, ts in sorted(hub.clusters_of(st).items(), key=lambda x: (-len(x[1]), x[0])):
            todo = [t for t in ts if not hub._done(t)]
            if len(todo) < hub.MIN_TRACKS:
                continue
            parts = {}
            for t in todo:
                parts.setdefault(t["log_dir"] if by_session else "", []).append(t)
            for _, part in sorted(parts.items()):
                ident = hub.next_identity(st + used, cls)
                for t in part:
                    t["identity"] = ident
                res["new_ids"] += 1
            res["tracks"] += len(todo)
            res["clusters"] += 1
        if res["new_ids"]:
            hub._save(data, cls, st)
            undo = hub._undo_path(data, cls)
            if undo.exists():
                hub._atomic_write(undo, "[]")
                res["undo_reset"] = True
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cls", required=True)
    ap.add_argument("--by_session", action="store_true")
    ap.add_argument("--data", default=str(HERE.parents[1] / "downloads" / "labels"))
    a = ap.parse_args()
    res = auto_label(a.data, a.cls, a.by_session)
    print(json.dumps(res, indent=1))
    if res["undo_reset"]:
        print("hub_undo.json was reset: earlier steps can no longer be undone in the hub (restore the labels backup instead)")


if __name__ == "__main__":
    main()
