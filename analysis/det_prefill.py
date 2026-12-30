"""Model-assisted prefill of the detection set (docs/det_annotation_protocol.md, "Model-assisted mode").

SCRFD det_10g (insightface buffalo_l) only, never a YOLO model: those are the detectors under test.
Writes <data>/prefill/<frame_id>.json; existing files are kept unless --force (labels refer to them).
  .venv/bin/python -m analysis.det_prefill [--data downloads/det_annot] [--thresh 0.3]
--render also writes <data>/ai_review/img/<frame_id>.jpg with numbered boxes.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path.home() / ".insightface/models/buffalo_l/det_10g.onnx"
FLAGS = ("occluded", "profile", "too_small", "uncertain")
TILE, OVERLAP = 960, 192


def _starts(size, tile, overlap):
    if size <= tile:
        return [0]
    n = int(np.ceil((size - overlap) / (tile - overlap)))
    return [round(i * (size - tile) / (n - 1)) for i in range(n)]


def passes(w, h):
    """(x0, y0, x1, y1, scale) crops to run: whole frame at 1x and 0.5x plus 2x-upscaled tiles;
    frames narrower than 800 px are only upscaled (2x, 4x)."""
    if w < 800:
        return [(0, 0, w, h, 2.0), (0, 0, w, h, 4.0)]
    out = [(0, 0, w, h, 1.0), (0, 0, w, h, 0.5)]
    for y in _starts(h, TILE * 2 // 3, OVERLAP):
        for x in _starts(w, TILE, OVERLAP):
            out.append((x, y, min(w, x + TILE), min(h, y + TILE * 2 // 3), 2.0))
    return out


def nms(dets, iou=0.4, contain=0.8):
    """Greedy NMS on (N,5); also drops a box mostly inside a kept one of similar size (tile duplicates)."""
    keep = []
    for i in np.argsort(-dets[:, 4], kind="stable"):
        a = dets[i]
        area = (a[2] - a[0]) * (a[3] - a[1])
        for j in keep:
            b = dets[j]
            inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            other = (b[2] - b[0]) * (b[3] - b[1])
            small = min(area, other)
            if inter / (area + other - inter) > iou or (inter / small > contain and small > 0.4 * max(area, other)):
                break
        else:
            keep.append(i)
    return dets[keep]


def detect_frame(model, img):
    """(N,5) x1,y1,x2,y2,score in native pixels, merged over passes()."""
    h, w = img.shape[:2]
    all_ = []
    for x0, y0, x1, y1, s in passes(w, h):
        crop = img[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        nw, nh = int(round(cw * s)), int(round(ch * s))
        pw, ph = -(-nw // 32) * 32, -(-nh // 32) * 32
        pad = np.zeros((ph, pw, 3), np.uint8)
        pad[:nh, :nw] = cv2.resize(crop, (nw, nh)) if s != 1 else crop
        det, _ = model.detect(pad, input_size=(pw, ph))
        for bx1, by1, bx2, by2, sc in det:
            box = [bx1 / s + x0, by1 / s + y0, bx2 / s + x0, by2 / s + y0]
            # a face cut by an inner tile border is found whole by the neighbouring tile or full frame
            if (x0 > 0 and box[0] <= x0 + 2) or (y0 > 0 and box[1] <= y0 + 2) or (x1 < w and box[2] >= x1 - 2) or (y1 < h and box[3] >= y1 - 2):
                continue
            box = [max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])]
            if box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
                all_.append(box + [float(sc)])
    return nms(np.array(all_, float)) if all_ else np.zeros((0, 5))


def prefill_record(frame_id, img, dets, thresh):
    order = sorted(dets.tolist(), key=lambda d: (d[1] // 100, d[0]))  # reading order, so numbers are easy to find
    return {
        "frame_id": frame_id,
        "width": img.shape[1],
        "height": img.shape[0],
        "model": "scrfd det_10g (buffalo_l)",
        "thresh": thresh,
        "boxes": [
            {"id": f"p{i}", "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
             **{k: False for k in FLAGS}, "score": round(s, 3), "source": "scrfd"}
            for i, (x1, y1, x2, y2, s) in enumerate(order, 1)
        ],
    }


def render(img, rec, max_side=1600):
    """Copy of img scaled to max_side with the numbered prefill boxes."""
    s = max_side / max(img.shape[:2])
    out = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    for b in rec["boxes"]:
        x1, y1, x2, y2 = (int(round(b[k] * s)) for k in ("x1", "y1", "x2", "y2"))
        n = b["id"][1:]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 1)
        org = (x1, max(10, y1 - 2))
        cv2.putText(out, n, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, n, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def run(data, model, thresh, force=False, do_render=False):
    """Returns {frame_id: number of prefill boxes}."""
    data = Path(data)
    (data / "prefill").mkdir(parents=True, exist_ok=True)
    counts = {}
    for p in sorted((data / "frames").glob("*.jpg")):
        out = data / "prefill" / f"{p.stem}.json"
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"cannot read {p}")
        if out.exists() and not force:
            rec = json.loads(out.read_text())
        else:
            rec = prefill_record(p.stem, img, detect_frame(model, img), thresh)
            out.write_text(json.dumps(rec, indent=1))
        counts[p.stem] = len(rec["boxes"])
        if do_render:
            d = data / "ai_review" / "img"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / p.name), render(img, rec), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return counts


def load_model(thresh):
    import onnxruntime as ort
    from insightface.model_zoo import get_model

    ort.set_default_logger_severity(3)
    m = get_model(str(MODEL), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    m.prepare(ctx_id=0, det_thresh=thresh)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "downloads/det_annot"))
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    counts = run(a.data, load_model(a.thresh), a.thresh, a.force, a.render)
    n = list(counts.values())
    print(f"frames {len(n)}, boxes {sum(n)}, per frame min {min(n)} median {int(np.median(n))} max {max(n)}")


if __name__ == "__main__":
    main()
