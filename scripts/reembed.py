"""Re-embeds the faces of existing extract.py logs with another embedder.

Detection and tracking are not re-run: each logged box is taken from the video (read once,
in order; frames without logged faces are only grab()-ed), aligned with core.aligner exactly as
extract.py does, embedded, L2-normalized and saved in the same row order as the log.

Output per log under <out_root>/<same relative dir as the log>/:
  <camera>.csv   copy of the original csv        <camera>.npy   new embeddings (float16)
  <camera>.json  original meta + embedder file, sha256, dims, source log
Resume-safe: a log whose output .json exists is skipped (the .json is written last).

  python scripts/reembed.py --index downloads/logs/index.csv --embedder C
  python scripts/reembed.py --log_dir downloads/logs/X --camera CAM_07__1 --video v.mov \
      --embedder models/embedders/H_sface/face_recognition_sface_2021dec.onnx
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EMBED_DIR = ROOT / "models" / "embedders"
SHORT = {
    "A": "buffalo_l",
    "B": "B_*",
    "C": "C_*",
    "D": "D_*",
    "E": "E_*",
    "F": "F_*",
    "G": "G_*",
    "H": "H_*",
    "I": "I_*",
    "Q": "QCFace_ir100",
}
BATCH = 32


def resolve_embedder(name):
    """Returns (model name or .onnx path, tag). Accepts A-I/Q, a folder name in
    models/embedders, a .onnx path, or an insightface pack name (buffalo_l)."""
    p = Path(name)
    if not p.exists() and (ROOT / name).exists():
        p = ROOT / name
    if p.suffix == ".onnx" and p.exists():
        return str(p), p.stem
    pat = SHORT.get(name, name)
    if pat == "buffalo_l" or (name not in SHORT and not list(EMBED_DIR.glob(pat))):
        return pat, pat  # insightface model-pack name, as core.embedder
    folder = sorted(EMBED_DIR.glob(pat))[0]
    onnx = sorted(folder.glob("*.onnx"), key=lambda f: ("rgb255" not in f.name, f.name))
    if not onnx:
        raise FileNotFoundError(f"no .onnx in {folder} (convert the checkpoint first)")
    return str(onnx[0]), folder.name


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class Embedder:
    """core.embedder.FaceEmbedder plus batch-1 graphs (SFace) and any output dimension."""

    def __init__(self, name, device="cpu"):
        from core.embedder import FaceEmbedder

        model, self.tag = resolve_embedder(name)
        self.device = device
        self.fe = FaceEmbedder(model, 0.0, "cuda" if device == "cuda" else "cpu")
        self.model = self.fe.model
        self.file = self.fe.model_file
        batch = self.model.session.get_inputs()[0].shape[0]
        self.fixed_one = isinstance(batch, int) and batch == 1
        self.dim = None
        self.seconds = 0.0
        self.count = 0

    def embed(self, faces_bgr):
        """Raw (unnormalized) embeddings of 112x112 BGR faces, one row per face."""
        if not faces_bgr:
            return np.empty((0, self.dim or 512), np.float32)
        t0 = time.time()
        if self.fixed_one:
            out = np.vstack([self.model.get_feat([f]) for f in faces_bgr])
        elif self.device == "cuda":  # fixed batch avoids repeated cuDNN algorithm search
            out = self.fe.extract_embeddings(faces_bgr)[0]
        else:
            out = np.vstack(
                [
                    self.model.get_feat(faces_bgr[i : i + BATCH])
                    for i in range(0, len(faces_bgr), BATCH)
                ]
            )
        self.seconds += time.time() - t0
        self.count += len(faces_bgr)
        self.dim = out.shape[1]
        return out


def read_boxes(video, boxes_by_frame, aligner):
    """Yields (row_indices, aligned_faces, aligned_flags) per logged frame, reading in order."""
    cap = cv2.VideoCapture(str(video))
    wanted = sorted(boxes_by_frame)
    pos = 0
    try:
        for frame_no in wanted:  # log frames are 1-based
            while pos < frame_no - 1:
                if not cap.grab():
                    raise RuntimeError(f"{video}: ended at frame {pos}, log needs {frame_no}")
                pos += 1
            if not cap.grab():
                raise RuntimeError(f"{video}: ended at frame {pos}, log needs {frame_no}")
            pos += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"{video}: cannot decode frame {frame_no}")
            rows, boxes = boxes_by_frame[frame_no]
            res = [aligner.align(frame, b) for b in boxes]
            yield rows, [r[0] for r in res], [int(r[1]) for r in res]
    finally:
        cap.release()


def reembed_log(log_dir, camera, video, embedder, out_dir, aligner, log=print):
    """Re-embeds one log with one embedder; returns the meta dict, or None if the output exists."""
    res = reembed_log_multi(log_dir, camera, video, [(embedder, out_dir)], aligner, log)
    return res[0]


def reembed_log_multi(log_dir, camera, video, targets, aligner, log=print):
    """Re-embeds one log with several embedders in one decode/align pass.

    targets: list of (embedder, out_dir). A target whose out_dir/<camera>.json exists is skipped
    (and the video is not read at all when every target is done). Returns one meta dict (or None
    if skipped) per target, in order. Each embedder writes its own files, .json last.
    """
    log_dir = Path(log_dir)
    todo = [i for i, (_, d) in enumerate(targets) if not (Path(d) / f"{camera}.json").exists()]
    results = [None] * len(targets)
    if not todo:
        return results
    faces = pd.read_csv(log_dir / f"{camera}.csv")
    orig = np.load(log_dir / f"{camera}.npy", mmap_mode="r")
    assert len(faces) == len(orig), f"{log_dir}/{camera}: csv {len(faces)} rows, npy {len(orig)}"
    n = len(faces)
    boxes_by_frame = {}
    for fr, grp in faces.groupby("frame", sort=True):
        boxes_by_frame[int(fr)] = (grp.index.to_numpy(), grp[["x1", "y1", "x2", "y2"]].to_numpy())
    start = time.time()
    embs = [targets[i][0] for i in todo]
    for e in embs:
        e.seconds, e.count = 0.0, 0
    outs = [None] * len(todo)
    filled = [np.zeros(n, bool) for _ in todo]
    pending_rows, pending_faces = [], []
    mismatch = 0
    aligned_log = faces["aligned"].to_numpy()

    def flush():
        if not pending_rows:
            return
        for k, e in enumerate(embs):
            raw = e.embed(pending_faces)
            norm = raw / np.linalg.norm(raw, axis=1, keepdims=True)
            if outs[k] is None:
                outs[k] = np.zeros((n, raw.shape[1]), np.float16)
            outs[k][pending_rows] = norm.astype(np.float16)
            filled[k][pending_rows] = True
        pending_rows.clear()
        pending_faces.clear()

    for rows, imgs, flags in read_boxes(video, boxes_by_frame, aligner):
        pending_rows.extend(rows.tolist())
        pending_faces.extend(imgs)
        mismatch += int(np.sum(np.asarray(flags) != aligned_log[rows]))
        if len(pending_rows) >= 2 * BATCH:
            flush()
    flush()
    src_meta = json.loads((log_dir / f"{camera}.json").read_text())
    for k, i in enumerate(todo):
        e, out_dir = targets[i]
        out_dir = Path(out_dir)
        out = outs[k]
        if n == 0:
            out = np.zeros((0, e.dim or 512), np.float16)
        assert filled[k].all() and len(out) == n, "row count mismatch"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"{camera}.npy", out)
        shutil.copyfile(log_dir / f"{camera}.csv", out_dir / f"{camera}.csv")
        meta = dict(src_meta)
        meta.update(
            {
                "embedder": e.tag,
                "embedder_file": e.file,
                "embedder_sha256": sha256(e.file),
                "dims": int(out.shape[1]),
                "faces": n,
                "source_log": str(log_dir / camera),
                "source_video": str(video),
                "reembed_device": e.device,
                "aligned_flag_mismatch": mismatch,
                "reembed_seconds": round(time.time() - start, 1),
                "embed_faces_per_s": round(e.count / max(e.seconds, 1e-9), 1),
            }
        )
        tmp = out_dir / f"{camera}.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.rename(out_dir / f"{camera}.json")
        log(
            f'{camera} [{e.tag}]: {n} faces, dim {out.shape[1]}, {meta["reembed_seconds"]} s, '
            f"aligned-flag mismatches {mismatch}"
        )
        results[i] = meta
    return results


def select_jobs(idx, sessions=None, class_label=None):
    """Index rows to re-embed: optional class_label and sessions (log directory names such as
    2025-07-10_morning). A session that matches no row is an error."""
    if class_label:
        idx = idx[idx["class_label"] == class_label]
    if sessions:
        name = idx["log_dir"].map(lambda p: Path(p).name)
        missing = sorted(set(sessions) - set(name))
        if missing:
            raise SystemExit(f"sessions not in the index: {missing}")
        idx = idx[name.isin(sessions)]
        order = {s: i for i, s in enumerate(sessions)}  # process in the order given
        idx = idx.iloc[np.argsort(idx["log_dir"].map(lambda p: order[Path(p).name]).to_numpy(), kind="stable")]
    return idx


def out_dir_for(out_root, log_dir, logs_root):
    try:
        rel = Path(log_dir).resolve().relative_to(Path(logs_root).resolve())
    except ValueError:
        rel = Path(Path(log_dir).name)
    return Path(out_root) / rel


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--index", default=None, help="downloads/logs/index.csv")
    ap.add_argument("--log_dir")
    ap.add_argument("--camera")
    ap.add_argument("--video")
    ap.add_argument("--logs_root", default="downloads/logs", help="base for the output layout")
    ap.add_argument("--embedder", required=True, help="A-I, Q, folder, .onnx path or pack name; a comma list (Q,E,D) shares one decode/align pass")
    ap.add_argument("--out_root", default=None, help="default downloads/logs_emb/<embedder_tag> (single embedder only)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--class_label", default=None, help="only index rows with this class_label")
    ap.add_argument("--sessions", nargs="+", default=None, help="only these log dirs, e.g. 2025-07-10_morning")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import onnxruntime

    onnxruntime.set_default_logger_severity(3)  # silence the shape warnings
    from core.aligner import FaceAligner

    names = [x for x in args.embedder.split(",") if x]
    if len(names) > 1 and args.out_root:
        raise SystemExit("--out_root works with one embedder only")
    embedders = [Embedder(x, args.device) for x in names]
    out_roots = [Path(args.out_root or ROOT / "downloads" / "logs_emb" / e.tag) for e in embedders]
    aligner = FaceAligner(enabled=True, device=args.device)
    if args.index:
        idx = pd.read_csv(args.index)
        idx = select_jobs(idx, args.sessions, args.class_label)
        jobs = list(zip(idx["log_dir"], idx["camera"], idx["video_path"]))
    else:
        jobs = [(args.log_dir, args.camera, args.video)]
    for i, (log_dir, camera, video) in enumerate(jobs[: args.limit]):
        targets = [(e, out_dir_for(r, log_dir, args.logs_root)) for e, r in zip(embedders, out_roots)]
        try:
            reembed_log_multi(log_dir, camera, video, targets, aligner)
        except Exception as e:  # keep going with the other clips
            print(f"[{i}] FAILED {log_dir}/{camera}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
