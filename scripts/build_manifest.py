#!/usr/bin/env python3
"""Build downloads/manifest.csv + manifest_summary.md for downloads/drive_videos.
Stdlib + ffprobe/ffmpeg only, python 3.8 compatible. Videos are only read as data."""
import csv, hashlib, json, os, re, subprocess, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "downloads")
ROOT = os.path.normpath(ROOT)
VID = os.path.join(ROOT, "drive_videos")
CAMS = {"F90136076": "CAM_02", "F90136126": "CAM_03", "F90136119": "CAM_06",
        "FY3407255": "CAM_07", "FK4135332": "CAM_05", "F90136073": "unknown"}
COLS = ["path", "tree", "camera_serial", "camera_name", "date", "start_time", "duration_s",
        "width", "height", "fps", "n_frames", "codec", "size_bytes", "sha1", "duplicate_of",
        "same_ts_as", "session", "class_label", "roll_call", "decodable"]


def run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_name(rel):
    base = os.path.basename(rel)
    m = re.match(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{3})", base)
    ser = "UNIDENTIFIED"
    if m:
        date = "%s-%s-%s" % m.groups()[:3]
        t = "%s:%s:%s.%s" % m.groups()[3:]
        ts = "".join(m.groups())
        m2 = re.match(r"\d{17}_([A-Z0-9]+?)_", base)
        if m2 and m2.group(1) in CAMS:
            ser = m2.group(1)
        elif m2:
            ser = m2.group(1)
        return date, t, ts, ser
    m = re.match(r"ScreenRecording_(\d\d)-(\d\d)-(\d{4}) (\d\d)-(\d\d)-(\d\d)", base)
    if m:
        mo, d, y, hh, mm, ss = m.groups()
        return "%s-%s-%s" % (y, mo, d), "%s:%s:%s.000" % (hh, mm, ss), "", ser
    return "", "", "", ser


def session_of(date, t):
    if not date:
        return ""
    h = int(t[:2]) if t else 0
    return date + (" morning" if h < 12 else " afternoon" if h < 17 else " evening")


def label(tree, rel, date, sess):
    if tree == "Grouped_by_time":
        return "class_1" if sess == "2025-07-15 evening" else "other_class"
    if "ScreenRecording" in rel:
        return "screen_recording"
    if date == "2025-06-16":
        return "held_out_negative_16jun"
    if date == "2025-07-10":
        return "other_class"
    return "unlabeled"


def probe(rel):
    p = os.path.join(VID, rel)
    d = {"duration_s": "", "width": "", "height": "", "fps": "", "n_frames": "", "codec": ""}
    ok = False
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-print_format", "json",
             "-show_format", "-show_streams", p])
    if r.returncode == 0:
        try:
            j = json.loads(r.stdout.decode())
            s = j["streams"][0]
            d["width"], d["height"], d["codec"] = s.get("width", ""), s.get("height", ""), s.get("codec_name", "")
            a = s.get("avg_frame_rate", "0/0").split("/")
            if len(a) == 2 and float(a[1]) != 0:
                d["fps"] = round(float(a[0]) / float(a[1]), 3)
            d["n_frames"] = s.get("nb_frames", "")
            dur = s.get("duration") or j.get("format", {}).get("duration")
            d["duration_s"] = round(float(dur), 3) if dur else ""
            ok = True
        except Exception:
            ok = False
    if ok:
        r2 = run(["ffmpeg", "-v", "error", "-i", p, "-frames:v", "1", "-f", "null", "-"])
        ok = r2.returncode == 0
    d["decodable"] = str(ok).lower()
    d["sha1"] = sha1(p)
    d["size_bytes"] = os.path.getsize(p)
    return rel, d


def main():
    rels = []
    for dp, _, fs in os.walk(VID):
        for f in fs:
            rels.append(os.path.relpath(os.path.join(dp, f), VID))
    rels.sort()
    with ThreadPoolExecutor(max_workers=6) as ex:
        info = dict(ex.map(probe, rels))
    rows, first_hash, first_ts = [], {}, {}
    for rel in rels:
        d = info[rel]
        tree = rel.split(os.sep)[0]
        date, t, ts, ser = parse_name(rel)
        sess = session_of(date, t)
        dup = first_hash.setdefault(d["sha1"], rel)
        dup = "" if dup == rel else dup
        key = (ser, ts)
        same = ""
        if ts:
            f = first_ts.setdefault(key, rel)
            if f != rel and info[f]["sha1"] != d["sha1"]:
                same = f
        row = dict(d)
        row.update(path=rel, tree=tree, camera_serial=ser, camera_name=CAMS.get(ser, "") ,
                   date=date, start_time=t, duplicate_of=dup, same_ts_as=same, session=sess,
                   class_label=label(tree, rel, date, sess),
                   roll_call=str("diem_danh" in os.path.basename(rel)).lower())
        if ser == "UNIDENTIFIED":
            row["camera_name"] = ""
        rows.append(row)
    out = os.path.join(ROOT, "manifest.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    summary(rows)
    print("wrote %d rows to %s" % (len(rows), out))


def summary(rows):
    g = defaultdict(lambda: [0, 0.0])
    for r in rows:
        k = (r["session"], r["camera_serial"], r["camera_name"])
        g[k][0] += 1
        g[k][1] += float(r["duration_s"] or 0)
    L = ["# Manifest summary", "",
         "Generated by scripts/build_manifest.py. %d videos, %.1f total minutes." % (
             len(rows), sum(float(r["duration_s"] or 0) for r in rows) / 60), "",
         "## Clips and minutes per session x camera (all files, duplicates included)", "",
         "| session | camera_serial | camera_name | clips | minutes |", "|---|---|---|---|---|"]
    for k in sorted(g):
        L.append("| %s | %s | %s | %d | %.1f |" % (k + (g[k][0], g[k][1] / 60)))
    # unique (by hash) version
    u = defaultdict(lambda: [0, 0.0])
    for r in rows:
        if not r["duplicate_of"]:
            k = (r["session"], r["camera_serial"], r["camera_name"])
            u[k][0] += 1
            u[k][1] += float(r["duration_s"] or 0)
    L += ["", "## Same, unique-by-sha1 files only", "",
          "| session | camera_serial | camera_name | clips | minutes |", "|---|---|---|---|---|"]
    for k in sorted(u):
        L.append("| %s | %s | %s | %d | %.1f |" % (k + (u[k][0], u[k][1] / 60)))
    dups = [r for r in rows if r["duplicate_of"]]
    L += ["", "## Exact duplicates (same sha1): %d files" % len(dups), ""]
    cross = [r for r in dups if r["tree"] != r["duplicate_of"].split(os.sep)[0]]
    L.append("Cross-tree (Grouped vs Grouped_by_time) duplicates: %d" % len(cross))
    L.append("")
    for r in dups:
        L.append("- %s  ==  %s" % (r["path"], r["duplicate_of"]))
    sm = [r for r in rows if r["same_ts_as"]]
    L += ["", "## Same camera + timestamp, different hash: %d files" % len(sm), ""]
    for r in sm:
        L.append("- %s  vs  %s" % (r["path"], r["same_ts_as"]))
    bad = [r for r in rows if r["decodable"] != "true"]
    L += ["", "## Undecodable files: %d" % len(bad), ""]
    for r in bad:
        L.append("- %s" % r["path"])
    rc = [r for r in rows if r["roll_call"] == "true"]
    L += ["", "## Roll-call (diem_danh) clips: %d" % len(rc), ""]
    L += ["- %s" % r["path"] for r in rc]
    with open(os.path.join(ROOT, "manifest_summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
