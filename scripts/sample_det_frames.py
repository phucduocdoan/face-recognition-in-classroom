"""Sample frames for the blind face-detection annotation set (no detector involved).

Rule: eligible clips = decodable, not duplicate, not roll_call, known camera serial (6 cameras),
session not used in the paper (excludes 2025-07-15 evening and 2025-06-16), not screen_recording.
Strata = camera serial x time of day (morning/afternoon/evening). Target 144 frames, equal quota
per stratum; a stratum with fewer available slots (2 per clip) gives all it has and the shortfall
is redistributed round-robin to strata that still have slots. Max 2 frames per clip, uniform
random time in [0.5 s, duration - 0.5 s], at least 5 s apart within a clip when possible.
Run: .venv/bin/python scripts/sample_det_frames.py [--n 144] [--seed 20251214]
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_SESSIONS = ("2025-07-15 evening",)
EXCLUDE_DATES = ("2025-06-16",)
TODS = ("morning", "afternoon", "evening")


def eligible(m):
    """Filters the manifest to clips that may be sampled; adds a 'tod' column."""
    keep = (
        (m.decodable.astype(str) == "True")
        & (m.duplicate_of.fillna("") == "")
        & (m.roll_call.astype(str) == "False")
        & (m.camera_serial != "UNIDENTIFIED")
        & (m.class_label != "screen_recording")
        & ~m.session.isin(EXCLUDE_SESSIONS)
        & ~m.date.isin(EXCLUDE_DATES)
    )
    m = m[keep].copy()
    m["tod"] = m.session.str.split().str[-1]
    return m[m.tod.isin(TODS)]


def allocate(capacity, n):
    """Equal quota per stratum, capped by capacity; leftover goes round-robin to strata with room."""
    keys = sorted(k for k, c in capacity.items() if c > 0)
    quota = {k: 0 for k in keys}
    left = n
    while left > 0 and any(quota[k] < capacity[k] for k in keys):
        for k in keys:
            if left > 0 and quota[k] < capacity[k]:
                quota[k] += 1
                left -= 1
    return quota


def pick_times(rng, dur, k):
    """k uniform random times in [0.5, dur-0.5], >= 5 s apart when k == 2 and the clip allows."""
    lo, hi = 0.5, max(0.5, dur - 0.5)
    for _ in range(100):
        t = np.sort(rng.uniform(lo, hi, size=k))
        if k == 1 or hi - lo < 5 or t[1] - t[0] >= 5:
            return t
    return t


def sample(m, n, seed):
    """Returns a DataFrame of (video path, time_sec, camera, session, ...) rows."""
    rng = np.random.default_rng(seed)
    strata = {k: g for k, g in m.groupby(["camera_serial", "tod"])}
    quota = allocate({k: 2 * len(g) for k, g in strata.items()}, n)
    rows = []
    for k, q in quota.items():
        g = strata[k].sort_values("path").reset_index(drop=True)
        order = rng.permutation(len(g))
        # first pass one frame per clip, then a second frame for clips if quota remains
        picks = [(i, 1) for i in order[:q]]
        if q > len(g):
            picks = [(i, 2 if j < q - len(g) else 1) for j, i in enumerate(order)]
        for i, cnt in picks:
            r = g.iloc[i]
            for t in pick_times(rng, float(r.duration_s), cnt):
                rows.append(
                    dict(
                        video=r.path,
                        time_sec=round(float(t), 3),
                        camera=r.camera_serial,
                        session=r.session,
                        tod=r.tod,
                        width=int(r.width),
                        height=int(r.height),
                    )
                )
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffled annotation order
    df.insert(0, "frame_id", [f"f{i:03d}" for i in range(len(df))])
    return df


def grab(video, t, out):
    """One ffmpeg full-resolution frame at t seconds; True if a non-empty file was written."""
    out.unlink(missing_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{t}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out),
    ]
    subprocess.run(cmd, check=False)
    return out.exists() and out.stat().st_size > 0


def extract(df, drive_root, out_dir):
    """Writes one JPG per row (ffmpeg -q:v 2). Some clips are truncated (manifest says decodable
    but the tail is missing): then the time is halved until a frame decodes (column 'note')."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df["note"] = ""
    for i, r in df.iterrows():
        out = out_dir / f"{r.frame_id}.jpg"
        t = float(r.time_sec)
        while not grab(drive_root / r.video, t, out):
            if t <= 0.5:
                raise RuntimeError(f"no frame decodable for {r.frame_id} ({r.video})")
            t = max(0.5, round(t / 2, 3))
            df.loc[i, "note"] = f"truncated clip, requested {r.time_sec}"
            df.loc[i, "time_sec"] = t


README = """# Detection annotation set (blind)

Frames for the blind face-detection evaluation (reviewer R1.6). Created by
`scripts/sample_det_frames.py`. No detector was run to select frames.

- Seed: {seed}
- Frames: {n} (target {target})
- Eligible clips: decodable, not duplicate, not roll_call, one of the 6 identified camera serials,
  not screen_recording, session not used in the paper (excludes 2025-07-15 evening and 2025-06-16).
- Strata: camera serial x time of day (morning/afternoon/evening). Equal quota per stratum
  (round-robin); strata with too few clips give all their slots and the shortfall goes to the
  others. Truncated clips (frame not decodable at the drawn time) get the time halved until it
  decodes (see `note` in frames.csv). Max 2 frames per clip; time uniform random in [0.5 s, duration - 0.5 s]; frames from one
  clip at least 5 s apart when possible.
- Frame order (frame_id) is shuffled so that annotation order does not follow camera or session.
- Files: `frames/<frame_id>.jpg` (ffmpeg, -q:v 2, native resolution), `frames.csv`.
- Labels: `labels/<annotator>/<frame_id>.json` written by `tools/annotate/`.
- Protocol: `docs/det_annotation_protocol.md`. Biometric data: do not commit or upload.

Per-stratum counts:

```
{table}
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--seed", type=int, default=20251214)
    ap.add_argument("--manifest", default=str(ROOT / "downloads/manifest.csv"))
    ap.add_argument("--drive_root", default=str(ROOT / "downloads/drive_videos"))
    ap.add_argument("--out", default=str(ROOT / "downloads/det_annot"))
    ap.add_argument("--dry_run", action="store_true", help="plan only, no ffmpeg")
    a = ap.parse_args()
    m = eligible(pd.read_csv(a.manifest, keep_default_na=False))
    df = sample(m, a.n, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = df.groupby(["camera", "tod"]).size().unstack(fill_value=0).to_string()
    print(table)
    if a.dry_run:
        return
    extract(df, Path(a.drive_root), out / "frames")
    df.to_csv(out / "frames.csv", index=False)
    print(f"{(df.note != '').sum()} frames moved earlier because the clip is truncated")
    (out / "README.md").write_text(README.format(seed=a.seed, n=len(df), target=a.n, table=table))
    print(f"wrote {len(df)} frames to {out}")


if __name__ == "__main__":
    main()
