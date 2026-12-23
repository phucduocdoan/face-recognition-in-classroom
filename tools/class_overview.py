#!/usr/bin/env python3
"""Whole-class overview page: two full frames per camera for every session of classes X, Y, Z, W, plus a summary
table per class. Frames are real student faces: keep --out under downloads/ and serve on 127.0.0.1 only.

    .venv/bin/python tools/class_overview.py --out downloads/preview/classes
    .venv/bin/python -m http.server 8891 --bind 127.0.0.1 --directory downloads/preview/classes
"""
import argparse
import csv
import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.track_cluster import CLASSES as SESSIONS  # noqa: E402  (the one list; first session = enroll)

# class -> [(session, role)]
CLASSES = {c: [(s, "test" if i else "enroll") for i, s in enumerate(ss)] for c, ss in SESSIONS.items()}
ESTIMATE = {"X": "≈ 45 (người dùng cho biết)", "Y": "", "Z": "", "W": ""}
MIN_CLIP_S = 20
FRACTIONS = (0.3, 0.7)
# fixed column order of the hub's "Lớp học" tab (frames.json): same angle, same column in every session
CAMERAS = [("F90136076", "CAM_02 (trước)"), ("F90136126", "CAM_03"), ("FK4135332", "CAM_05 (phải, thấp)"),
           ("F90136119", "CAM_06"), ("FY3407255", "CAM_07 (giữa)"), ("F90136073", "F90136073 (trái, thấp)")]


def session_of(video_path):
    """(session "YYYY-MM-DD_morning|afternoon", "HH:MM:SS") from a camera file name that starts with
    YYYYMMDDHHMMSS; before 12:00 is morning, from 17:00 evening (another class, listed in no class here), else
    afternoon. None when the name has no timestamp."""
    m = re.match(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", Path(video_path).name)
    if not m:
        return None
    y, mo, d, h, mi, s = m.groups()
    part = "morning" if int(h) < 12 else "afternoon" if int(h) < 17 else "evening"
    return f"{y}-{mo}-{d}_{part}", f"{h}:{mi}:{s}"


def clips_by_length(clips, min_s=MIN_CLIP_S):
    """Clips in the order to try for frames: longest first; clips under min_s only if there is no longer one."""
    ordered = sorted(clips, key=lambda c: -c["duration_s"])
    return [c for c in ordered if c["duration_s"] >= min_s] or ordered


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_clips(index_csv, overrides_csv):
    """{session: {serial: {"name": logical name or "", "clips": [...]}}} from the logs index."""
    rows = read_csv(index_csv)
    override = {(o["log_dir"], o["camera"]): o["camera_serial"] for o in read_csv(overrides_csv)}
    names = {r["camera_serial"]: r["camera_name"] for r in rows if r["camera_name"].startswith("CAM_")}
    out = {}
    for r in rows:
        hit = session_of(r["video_path"])
        if not hit:
            continue
        serial = override.get((Path(r["log_dir"]).name, r["camera"]), r["camera_serial"])
        cam = out.setdefault(hit[0], {}).setdefault(serial, {"name": names.get(serial, ""), "clips": []})
        cam["clips"].append({"clip": r["camera"], "time": hit[1], "duration_s": float(r["duration_s"]),
                             "video": r["video_path"]})
    return out


def label_stats(cls_dir):
    """IDs, clusters and tracks of one class: from labels.csv, or clusters.csv when nothing is labelled yet."""
    path = Path(cls_dir) / "labels.csv"
    if not path.exists():
        path = Path(cls_dir) / "clusters.csv"
    rows = read_csv(path) if path.exists() else []
    return {"ids": len({r["identity"] for r in rows if r.get("identity")}),
            "clusters": len({r["cluster"] for r in rows if r.get("cluster")}),
            "labelled": sum(1 for r in rows if r.get("identity")), "tracks": len(rows)}


def grab(video, at_s, dst):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{at_s:.2f}", "-i", str(video), "-frames:v", "1",
           "-vf", "scale=1600:-2", "-q:v", "3", str(dst)]
    dst.unlink(missing_ok=True)
    subprocess.run(cmd, capture_output=True)
    return dst.exists() and dst.stat().st_size > 0


def extract(session, serial, cam, out):
    """[(file name, clip, fraction)] from the longest clip that decodes. Frames already in out are reused."""
    names = [f"{session}_{serial}_{int(f * 100)}.jpg" for f in FRACTIONS]
    if all((out / n).is_file() for n in names):
        longest = clips_by_length(cam["clips"])[0]
        return [(n, longest, f) for n, f in zip(names, FRACTIONS)]
    for c in clips_by_length(cam["clips"]):
        shots = []
        for frac in FRACTIONS:
            name = f"{session}_{serial}_{int(frac * 100)}.jpg"
            if grab(ROOT / c["video"], c["duration_s"] * frac, out / name):
                shots.append((name, c, frac))
        if shots:
            return shots
    return []


def pick_view(scores, min_inliers=30, min_ratio=1.2):
    """Serial with the most matched points, or None when there are too few or the second camera is too close."""
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if not ranked or ranked[0][1] < min_inliers or (len(ranked) > 1 and ranked[0][1] < min_ratio * ranked[1][1]):
        return None
    return ranked[0][0]


def guess_cameras(clips, frames, out):
    """Clips with no camera serial (16/06): match one mid-clip frame of each against the other sessions' frames of
    every camera (SIFT + homography; the background is fixed). Returns {serial: {"name": "", "clips": [...]}}."""
    import cv2
    import numpy as np
    sift, matcher = cv2.SIFT_create(3000), cv2.BFMatcher()

    def feat(path):
        return sift.detectAndCompute(cv2.resize(cv2.imread(str(path), 0), (1280, 720)), None)

    def inliers(a, b):
        m = [x for x, y in matcher.knnMatch(a[1], b[1], 2) if x.distance < 0.75 * y.distance]
        if len(m) < 8:
            return 0
        _, mask = cv2.findHomography(np.float32([a[0][x.queryIdx].pt for x in m]),
                                     np.float32([b[0][x.trainIdx].pt for x in m]), cv2.RANSAC, 5)
        return 0 if mask is None else int(mask.sum())

    refs = {serial: [feat(out / cams[serial]["30"]) for cams in frames.values()
                     if serial in cams and not cams[serial]["guessed"]] for serial, _ in CAMERAS}
    found = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for c in clips:
            q = Path(tmp) / "q.jpg"
            if not grab(ROOT / c["video"], c["duration_s"] * 0.5, q):
                continue
            f = feat(q)
            # second best reference frame of each camera: one lucky match does not decide
            scores = {s: sorted((inliers(f, g) for g in v), reverse=True)[:2][-1] for s, v in refs.items() if v}
            serial = pick_view(scores)
            if serial:
                found.setdefault(serial, {"name": "", "clips": []})["clips"].append(c)
            else:
                print(f"camera not recognised: {c['clip']}")
    return found


def manifest_entry(shots, guessed=False):
    e = {str(int(frac * 100)): name for name, _, frac in shots}
    e["guessed"] = guessed
    return e


def render(sections):
    """sections: [{"cls", "stats", "sessions": [{"session", "role", "cams": [(serial, cam, shots)]}]}]."""
    e = html.escape
    parts = ["""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Toàn cảnh lớp X, Y, Z, W</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;padding:16px;max-width:1650px;background:#fafafa;color:#222}
nav button{font:inherit;font-weight:600;padding:8px 22px;margin-right:6px;cursor:pointer}
nav button[aria-selected=true]{background:#1f4e9c;color:#fff}
table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #bbb;padding:6px 10px;vertical-align:top;text-align:left}
input{font:inherit;width:20em}
.frames{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:10px}
figure{margin:0}img{width:100%;height:auto;aspect-ratio:16/9;object-fit:contain;background:#ddd}
figcaption{font-size:13px;color:#555}
</style><nav>"""]
    parts += [f'<button data-cls="{s["cls"]}">Lớp {s["cls"]}</button>' for s in sections]
    parts.append("</nav>")
    for s in sections:
        cls, st = s["cls"], s["stats"]
        parts.append(f'<section id="{cls}"><h1>Lớp {cls}</h1><table><tr><th>Số camera mỗi buổi</th>'
                     "<th>ID đã gán</th><th>Cụm</th><th>Track đã gán / tổng</th>"
                     "<th>Số học sinh ước lượng (người dùng điền)</th></tr><tr><td>")
        parts.append("<br>".join(f'{e(x["session"].replace("_", " "))} ({x["role"]}): {len(x["cams"])}'
                                 for x in s["sessions"]))
        parts.append(f'</td><td>{st["ids"]}</td><td>{st["clusters"]}</td><td>{st["labelled"]} / {st["tracks"]}</td>'
                     f'<td><input data-note="{cls}" value="{e(ESTIMATE.get(cls, ""))}" placeholder="chưa biết">'
                     "</td></tr></table>")
        for x in s["sessions"]:
            parts.append(f'<h2>{e(x["session"].replace("_", " "))} ({x["role"]})</h2>')
            for serial, cam, shots in x["cams"]:
                label = f'{serial} ({cam["name"] or "chưa rõ tên"})'
                total = sum(c["duration_s"] for c in cam["clips"]) / 60
                parts.append(f'<h3>{e(label)}: {len(cam["clips"])} clip, {total:.1f} phút</h3><div class="frames">')
                for name, c, frac in shots:
                    cap = f'{label}, clip {c["clip"]}, bắt đầu {c["time"]}, khung ở {int(frac * 100)}%'
                    parts.append(f'<figure><a href="{e(name)}" target="_blank"><img loading="lazy" src="{e(name)}" '
                                 f'alt="{e(cap)}"></a><figcaption>{e(cap)}</figcaption></figure>')
                if not shots:
                    parts.append("<p>Không trích được khung hình.</p>")
                parts.append("</div>")
        parts.append("</section>")
    parts.append("""<script>
const tabs=[...document.querySelectorAll('nav button')];
function show(c){tabs.forEach(b=>b.setAttribute('aria-selected',b.dataset.cls===c));
 document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==c);}
tabs.forEach(b=>b.onclick=()=>{history.replaceState(null,'','#'+b.dataset.cls);show(b.dataset.cls)});
const h=location.hash.slice(1);show(tabs.some(b=>b.dataset.cls===h)?h:tabs[0].dataset.cls);
document.querySelectorAll('input[data-note]').forEach(i=>{const k='classNote_'+i.dataset.note;
 const v=localStorage.getItem(k);if(v!==null)i.value=v;i.oninput=()=>localStorage.setItem(k,i.value)});
</script></html>""")
    return "".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="downloads/preview/classes")
    out = Path(ap.parse_args(argv).out).resolve()
    if not out.is_relative_to(ROOT / "downloads"):
        ap.error("--out must be under downloads/ (frames show real students)")
    out.mkdir(parents=True, exist_ok=True)
    clips = load_clips(ROOT / "downloads/logs/index.csv", ROOT / "docs/camera_overrides.csv")
    # every session: frames + frames.json (read by the review hub)
    known = [s for s, _ in CAMERAS]
    frames = {}
    for session, cams in sorted(clips.items()):
        frames[session] = {s: manifest_entry(extract(session, s, cams[s], out)) for s in known if s in cams}
    for session, cams in sorted(clips.items()):
        lost = [c for s, cam in cams.items() if s not in known for c in cam["clips"]]
        if not lost:
            continue
        done = out / f"{session}_guessed.json"
        if done.exists():
            frames[session].update(json.loads(done.read_text()))
            continue
        got = {s: manifest_entry(extract(session, s, cam, out), guessed=True)
               for s, cam in guess_cameras(lost, frames, out).items() if s not in frames[session]}
        done.write_text(json.dumps(got))
        frames[session].update(got)
    (out / "frames.json").write_text(json.dumps({"cameras": CAMERAS, "sessions": frames}), encoding="utf-8")
    for session, cams in frames.items():
        print(session, "frames:", sum(1 for e in cams.values() for k in e if k != "guessed"),
              "guessed:", ",".join(s for s, e in cams.items() if e["guessed"]) or "-")
    sections = []
    for cls, sessions in CLASSES.items():
        sec = {"cls": cls, "stats": label_stats(ROOT / "downloads/labels" / cls), "sessions": []}
        for session, role in sessions:
            cams = []
            for serial, cam in sorted(clips.get(session, {}).items(), key=lambda kv: (kv[1]["name"] or "~", kv[0])):
                shots = extract(session, serial, cam, out)
                cams.append((serial, cam, shots))
                total = sum(c["duration_s"] for c in cam["clips"]) / 60
                print(f"{cls} {session} {role} {serial} {cam['name'] or '?'}: {len(cam['clips'])} clips, "
                      f"{total:.1f} min, {len(shots)} frames from {shots[0][1]['clip'] if shots else '-'}")
            sec["sessions"].append({"session": session, "role": role, "cams": cams})
        print(cls, sec["stats"])
        sections.append(sec)
    (out / "index.html").write_text(render(sections), encoding="utf-8")
    print("written", out / "index.html")


if __name__ == "__main__":
    main()
