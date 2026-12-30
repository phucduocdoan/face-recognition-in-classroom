"""Impossible identities in the labels: two tracks of one ID in the same clip that are two faces at the same time.

  .venv/bin/python analysis/label_clash_check.py [--classes X Y Z W] [--data downloads/labels]
A clash: same identity, same clip (log_dir, camera), and in at least MIN_FRAMES shared frames the two boxes have
IoU < MAX_IOU (boxes that overlap more are taken as one face tracked twice). Only reports; changes nothing.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_FRAMES = 3
MAX_IOU = 0.3


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0.0) * max(h, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Boxes:
    """{track_id: {frame: (x1, y1, x2, y2)}} per clip, read once from <logs>/<log_dir>/<camera>.csv."""

    def __init__(self, logs):
        self.logs, self.clips = Path(logs), {}

    def __call__(self, log_dir, camera, track_id):
        if (log_dir, camera) not in self.clips:
            tracks = {}
            with open(self.logs / log_dir / f"{camera}.csv", newline="") as f:  # a missing log stops the check
                for r in csv.DictReader(f):
                    box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
                    tracks.setdefault(int(r["track_id"]), {})[int(r["frame"])] = box
            self.clips[log_dir, camera] = tracks
        return self.clips[log_dir, camera].get(int(track_id), {})


def disjoint_frames(a, b):
    """Number of shared frames of two tracks ({frame: box}) where the boxes are two different faces."""
    return sum(iou(a[f], b[f]) < MAX_IOU for f in a.keys() & b.keys())


def groups_clash(boxes, ta, tb):
    """True when a track of ta clashes with a track of tb (label rows: log_dir, camera, track_id)."""
    return any((x["log_dir"], x["camera"]) == (y["log_dir"], y["camera"]) and
               disjoint_frames(boxes(x["log_dir"], x["camera"], x["track_id"]),
                               boxes(y["log_dir"], y["camera"], y["track_id"])) >= MIN_FRAMES
               for x in ta for y in tb)


def find_clashes(rows, boxes):
    """[(identity, log_dir, camera, track_a, track_b, disjoint shared frames)] of the label rows."""
    by = {}
    for r in rows:
        if r["identity"] and not r["status"]:
            by.setdefault((r["identity"], r["log_dir"], r["camera"]), []).append(int(r["track_id"]))
    out = []
    for (identity, log_dir, camera), tracks in sorted(by.items()):
        for a, b in combinations(sorted(tracks), 2):
            n = disjoint_frames(boxes(log_dir, camera, a), boxes(log_dir, camera, b))
            if n >= MIN_FRAMES:
                out.append((identity, log_dir, camera, a, b, n))
    return out


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--classes", nargs="+", default=["X", "Y", "Z", "W"])
    ap.add_argument("--data", default=str(ROOT / "downloads" / "labels"))
    ap.add_argument("--logs", default=str(ROOT / "downloads" / "logs"))
    a = ap.parse_args(argv)
    boxes = Boxes(a.logs)
    for c in a.classes:
        res = find_clashes(read_rows(Path(a.data) / c / "labels.csv"), boxes)
        print(f"{c}: {len(res)} clashing track pairs, IDs: {' '.join(sorted({r[0] for r in res})) or '-'}")
        for identity, log_dir, camera, ta, tb, n in res:
            print(f"  {identity} {log_dir} {camera} tracks {ta} {tb} ({n} frames)")


if __name__ == "__main__":
    main()
