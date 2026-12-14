"""Face-detection evaluation against blind annotations (see docs/det_annotation_protocol.md).

Labels: downloads/det_annot/labels/<annotator>/<frame_id>.json (tools/annotate). Predictions CSV:
frame_id,x1,y1,x2,y2,score. Only frames the annotator marked reviewed are scored.
Ignored ground truth: boxes flagged uncertain or too_small, or with height < min_h. A detection that
matches an ignored box (IoU >= iou) is neither TP nor FP; an ignored box is neither TP nor FN.
Matching: per frame, detections in decreasing score; each takes the unmatched regular box of
highest IoU >= iou (one-to-one); failing that it may match an ignored box; else it is a FP.
AP@iou: all-point interpolated, over all detections (any score) of the group.
Groups: all, camera, tod, size bin (GT height for recall, detection height for precision/FP),
viewpoint (profile vs frontal, recall only).
Run: python -m analysis.det_eval --labels downloads/det_annot/labels --annotator A --pred p.csv \
  --frames downloads/det_annot/frames.csv --out_dir out
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIZE_BINS = [10, 16, 24, 32, 48, np.inf]


BIN_NAMES = ["<%d" % SIZE_BINS[0]] + [
    ("%d-%d" % (a, b)) if np.isfinite(b) else "%d+" % a
    for a, b in zip(SIZE_BINS[:-1], SIZE_BINS[1:])
]


def size_bin(h):
    """Bin label of a box height in native pixels: '<10', '10-16', '16-24', '24-32', '32-48', '48+'."""
    return np.array(BIN_NAMES, dtype=object)[
        np.searchsorted(SIZE_BINS, np.asarray(h, float), side="right")
    ]


def iou_matrix(a, b):
    """IoU between (N,4) and (M,4) xyxy arrays."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def load_labels(labels_dir, annotator, frames_csv=None, min_h=10.0):
    """Returns (gt DataFrame, frames DataFrame) for the reviewed frames of one annotator."""
    rows, ids = [], []
    for p in sorted((Path(labels_dir) / annotator).glob("*.json")):
        lab = json.loads(p.read_text())
        if not lab.get("reviewed"):
            continue
        ids.append(lab["frame_id"])
        for b in lab["boxes"]:
            rows.append(
                {
                    "frame_id": lab["frame_id"],
                    **{k: b[k] for k in ("x1", "y1", "x2", "y2")},
                    **{
                        k: bool(b.get(k, False))
                        for k in ("occluded", "profile", "too_small", "uncertain")
                    },
                }
            )
    cols = ["frame_id", "x1", "y1", "x2", "y2", "occluded", "profile", "too_small", "uncertain"]
    gt = pd.DataFrame(rows, columns=cols)
    gt["h"] = gt.y2 - gt.y1
    gt["ignore"] = gt.uncertain | gt.too_small | (gt.h < min_h)
    frames = pd.DataFrame({"frame_id": ids})
    if frames_csv is not None:
        meta = pd.read_csv(frames_csv)[["frame_id", "camera", "tod"]]
        frames = frames.merge(meta, on="frame_id", how="left")
    for c in ("camera", "tod"):
        if c not in frames:
            frames[c] = "all"
    return gt, frames


def match_frame(gt_xyxy, gt_ignore, det_xyxy, det_score, iou=0.5):
    """Greedy matching in one frame.

    Returns (status, gt_idx): status per detection (input order) in {'tp','fp','ign'}, gt_idx
    the matched box index (-1 for fp).
    """
    order = np.argsort(-np.asarray(det_score), kind="stable")
    status = np.array(["fp"] * len(order), dtype=object)
    gidx = np.full(len(order), -1)
    if len(gt_xyxy) == 0 or len(order) == 0:
        return status, gidx
    m = iou_matrix(det_xyxy, gt_xyxy)
    gt_ignore = np.asarray(gt_ignore, bool)
    taken = np.zeros(len(gt_xyxy), bool)
    for d in order:
        reg = np.where(~gt_ignore & ~taken & (m[d] >= iou), m[d], -1)
        if reg.max() >= iou:
            j = int(reg.argmax())
            taken[j] = True
            status[d], gidx[d] = "tp", j
            continue
        ign = np.where(gt_ignore & (m[d] >= iou), m[d], -1)
        if ign.max() >= iou:
            status[d], gidx[d] = "ign", int(ign.argmax())
    return status, gidx


def match_all(gt, preds, frames, iou=0.5):
    """Matches every detection of every reviewed frame.

    Returns (gt table with 'hit_score' = score of the matching detection or NaN,
    preds table with 'status'). Detections on frames that are not reviewed are dropped.
    """
    gt = gt.reset_index(drop=True).copy()
    gt["hit_score"] = np.nan
    preds = preds[preds.frame_id.isin(frames.frame_id)].reset_index(drop=True).copy()
    preds["status"] = "fp"
    gt_by = {f: g for f, g in gt.groupby("frame_id")}
    for f, pg in preds.groupby("frame_id"):
        g = gt_by.get(f)
        if g is None:
            continue
        st, gi = match_frame(
            g[["x1", "y1", "x2", "y2"]].values,
            g.ignore.values,
            pg[["x1", "y1", "x2", "y2"]].values,
            pg.score.values,
            iou,
        )
        preds.loc[pg.index, "status"] = st
        for k in np.where(st == "tp")[0]:
            gt.loc[g.index[gi[k]], "hit_score"] = pg.score.values[k]
    return gt, preds


def average_precision(scores, is_tp, n_gt):
    """All-point interpolated AP from non-ignored detections; 0 if there is no ground truth."""
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    o = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.cumsum(np.asarray(is_tp, float)[o])
    fp = np.cumsum(1.0 - np.asarray(is_tp, float)[o])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    mrec, mpre = np.r_[0, rec, 1], np.r_[0, prec, 0]
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def wilson(k, n, z=1.96):
    """Wilson 95% interval for k/n (nan, nan if n == 0)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _row(name, value, g, p, n_frames, thr, ap=None):
    """One summary row from regular GT rows g and non-ignored detections p of a group."""
    n_gt = len(g)
    tp_gt = int((g.hit_score >= thr).sum()) if n_gt else 0
    p = p[p.score >= thr]
    n_tp, n_fp = int((p.status == "tp").sum()), int((p.status == "fp").sum())
    lo, hi = wilson(tp_gt, n_gt)
    return {
        "group": name,
        "value": value,
        "n_frames": n_frames,
        "n_gt": n_gt,
        "tp": tp_gt,
        "fn": n_gt - tp_gt,
        "recall": tp_gt / n_gt if n_gt else np.nan,
        "recall_lo": lo,
        "recall_hi": hi,
        "n_det": n_tp + n_fp,
        "fp": n_fp,
        "precision": n_tp / (n_tp + n_fp) if n_tp + n_fp else np.nan,
        "fp_per_frame": n_fp / n_frames if n_frames else np.nan,
        "ap50": ap,
    }


def evaluate(gt, preds, frames, score_thr=0.25, iou=0.5):
    """Returns a summary DataFrame (one row per group value) and the matched tables.

    Recall uses GT strata (camera, tod, GT size bin, viewpoint); precision and FP use detection
    strata (camera, tod, detection size bin). Rows for a size bin therefore combine recall of GT
    boxes in that bin with FP/precision of detections in that bin.
    """
    n_dropped = int((~preds.frame_id.isin(frames.frame_id)).sum())
    gt, preds = match_all(gt, preds, frames, iou)
    cam = frames.set_index("frame_id")
    for t in (gt, preds):
        t["camera"] = t.frame_id.map(cam.camera)
        t["tod"] = t.frame_id.map(cam.tod)
    reg = gt[~gt.ignore].copy()
    reg["size_bin"] = size_bin(reg.h)
    reg["viewpoint"] = np.where(reg.profile, "profile", "frontal")
    preds["h"] = preds.y2 - preds.y1
    preds["size_bin"] = size_bin(preds.h)
    det = preds[preds.status != "ign"]
    out = []

    def add(name, value, gmask, dmask, nfr):
        g, d = reg[gmask], det[dmask]
        ap = average_precision(d.score.values, (d.status == "tp").values, len(g))
        out.append(_row(name, value, g, d, nfr, score_thr, ap))

    nf = frames.frame_id.nunique()
    add("all", "all", np.ones(len(reg), bool), np.ones(len(det), bool), nf)
    for col in ("camera", "tod"):
        for v in sorted(frames[col].unique()):
            add(col, v, reg[col] == v, det[col] == v, int((frames[col] == v).sum()))
    for b in BIN_NAMES:
        add("size_bin", b, reg.size_bin == b, det.size_bin == b, nf)
    for v in ("frontal", "profile"):
        add("viewpoint", v, reg.viewpoint == v, np.zeros(len(det), bool), nf)
    n_ign = int(gt.ignore.sum())
    summary = pd.DataFrame(out)
    summary.attrs.update(
        n_ignored_gt=n_ign, n_frames=nf, n_preds_dropped=n_dropped, score_thr=score_thr, iou=iou
    )
    return summary, gt, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--frames", default=None, help="frames.csv (for camera / time-of-day strata)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--score_thr", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--min_h", type=float, default=10.0)
    a = ap.parse_args()
    gt, frames = load_labels(a.labels, a.annotator, a.frames, a.min_h)
    preds = pd.read_csv(a.pred)
    summary, gt_m, preds_m = evaluate(gt, preds, frames, a.score_thr, a.iou)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print(
        "ignored GT boxes:",
        summary.attrs["n_ignored_gt"],
        "frames:",
        summary.attrs["n_frames"],
        "detections on unreviewed frames dropped:",
        summary.attrs["n_preds_dropped"],
    )
    if a.out_dir:
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        summary.to_csv(Path(a.out_dir) / "det_summary.csv", index=False)
        preds_m.to_csv(Path(a.out_dir) / "det_matched_preds.csv", index=False)


if __name__ == "__main__":
    main()
