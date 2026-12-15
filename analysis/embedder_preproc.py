"""Which input preprocessing is right for an embedder? Genuine/impostor AUC per variant (CPU).

Samples N labelled crops for each of K IDs (evenly spaced over the ID's frames), aligns them with
core.aligner exactly as extract.py does, embeds them with every colour order / normalisation
variant of a converted ONNX (input = raw RGB 0-255, normalisation baked in, optional internal
RGB->BGR Gather, see models/embedders/SOURCES.md) and prints the pair AUC per variant. Run it with
CUDA_VISIBLE_DEVICES= so it never touches the GPU.

  CUDA_VISIBLE_DEVICES= .venv/bin/python analysis/embedder_preproc.py --offset 0
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LABELS = ROOT / "downloads/drive_videos_2/extracted/fusion_face_label_class_1"
EMB = ROOT / "models/embedders"
OUT = ROOT / "downloads/results/embedder_preproc"
# model id -> (onnx, repo-normalisation or None, order the network was trained on)
MODELS = {
    "Q": (EMB / "QCFace_ir100/qcface_ir100_rgb255.onnx", "rgb"),
    "E": (EMB / "E_adaface_ir101_webface12m/adaface_ir101_rgb255.onnx", "bgr"),
    "F": (EMB / "F_magface_ir100_ms1mv2/magface_ir100_rgb255.onnx", "bgr"),
}
QC_MEAN, QC_STD = np.array([0.5312, 0.4265, 0.3753]), np.array([0.2873, 0.2555, 0.2496])


def sample_faces(n_ids, per_id, offset):
    """Evenly spaced crops per ID (sorted by file name = frame order); returns paths, labels."""
    ids = sorted(
        (d for d in LABELS.iterdir() if d.is_dir()), key=lambda d: -len(list(d.glob("*.jpg")))
    )[:n_ids]
    paths, labels = [], []
    for d in sorted(ids):
        files = sorted(d.glob("*.jpg"))
        pick = (np.linspace(0, len(files) - 1, per_id * 2).astype(int))[offset::2]
        paths += [files[i] for i in pick]
        labels += [d.name] * len(pick)
    return paths, np.array(labels)


def align_faces(paths, aligned):
    from core.aligner import FaceAligner

    al = FaceAligner(enabled=aligned, device="cpu")
    faces, flags = [], []
    for p in paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        f, ok = al.align(img, (0, 0, w, h))
        faces.append(f)
        flags.append(ok)
    return np.stack(faces), np.array(flags)


class Baked:
    """ONNX with Sub/Mul (and optionally a channel Gather) baked in; feeds the network any z."""

    def __init__(self, path):
        m = onnx.load(str(path), load_external_data=False)
        init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
        sub, mul = [n for n in m.graph.node[:2]]
        self.sub = init[sub.input[1]].reshape(1, 3, 1, 1)
        self.mul = init[mul.input[1]].reshape(1, 3, 1, 1)
        self.flips = any(n.op_type == "Gather" for n in m.graph.node[:6])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def net(self, z):
        """Embeddings for a tensor z (N,3,H,W) as the network itself sees it."""
        w = z[:, ::-1] if self.flips else z  # undo the internal RGB->BGR flip
        x = (w / self.mul + self.sub).astype(np.float32)
        out = [self.sess.run(None, {"input": x[i : i + 16]})[0] for i in range(0, len(x), 16)]
        return np.vstack(out)


def net_input(faces_bgr, order, norm):
    """Tensor the network sees: channel order, then the normalisation scheme."""
    x = faces_bgr[..., ::-1] if order == "rgb" else faces_bgr
    x = x.transpose(0, 3, 1, 2).astype(np.float64)
    if norm == "repo":  # QCFace: ToTensor + Normalize(MEAN, STD), RGB
        return (x / 255 - QC_MEAN.reshape(1, 3, 1, 1)) / QC_STD.reshape(1, 3, 1, 1)
    if norm == "pm1":  # (x - 127.5) / 127.5, AdaFace and ArcFace
        return (x - 127.5) / 127.5
    return x / 255  # "01": MagFace


def unit(e):
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def pair_scores(emb, labels):
    s = unit(emb) @ unit(emb).T
    iu = np.triu_indices(len(labels), 1)
    same = (labels[:, None] == labels[None, :])[iu]
    return s[iu][same], s[iu][~same]


def auc(emb, labels):
    g, i = pair_scores(emb, labels)
    y = np.r_[np.ones(len(g)), np.zeros(len(i))]
    far = np.quantile(i, 0.99)
    return roc_auc_score(y, np.r_[g, i]), float((g > far).mean()), g.mean(), i.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids", type=int, default=16)
    ap.add_argument("--per_id", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0, help="0/1: two disjoint samples")
    ap.add_argument("--models", default="A,D,Q,E,F")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"o{args.offset}_{args.models.replace(',', '')}"
    paths, labels = sample_faces(args.ids, args.per_id, args.offset)
    faces, flags = align_faces(paths, True)
    raw, _ = align_faces(paths, False)
    print(f"{len(paths)} crops, {args.ids} IDs, aligned {flags.mean():.2f}", flush=True)
    rows = {}

    def add(name, emb):
        rows[name] = auc(emb, labels)
        print(f"{name:34s} AUC {rows[name][0]:.4f}  TAR@FAR1% {rows[name][1]:.3f}  "
              f"cos gen {rows[name][2]:.3f} imp {rows[name][3]:.3f}", flush=True)

    from insightface.model_zoo import get_model

    for m in args.models.split(","):
        if m in ("A", "D"):  # insightface ArcFaceONNX: BGR in, swapped to RGB, (x-127.5)/127.5
            path = (Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx") if m == "A" else (
                EMB / "D_arcface_r100_ms1mv3/ms1mv3_r100.onnx")
            net = get_model(str(path))
            net.prepare(ctx_id=-1)
            get = lambda f: np.vstack([net.get_feat(list(f[i : i + 16])) for i in range(0, len(f), 16)])
            add(f"{m} get_feat(BGR) [reembed path]", get(faces))
            add(f"{m} get_feat(RGB) [swapped]", get(faces[..., ::-1].copy()))
            add(f"{m} get_feat(BGR) unaligned", get(raw))
            f = faces[:, :, ::-1]
            add(f"{m} get_feat(BGR)+flip fused", unit(get(faces)) + unit(get(f.copy())))
        else:
            path, trained = MODELS[m]
            b = Baked(path)
            norms = {"Q": ["repo", "pm1", "01"], "E": ["pm1", "01"], "F": ["01", "pm1"]}[m]
            for order in (trained, "bgr" if trained == "rgb" else "rgb"):
                for norm in norms:
                    tagv = " [official]" if (order, norm) == (trained, norms[0]) else ""
                    add(f"{m} net {order} {norm}{tagv}", b.net(net_input(faces, order, norm)))
            order, norm = trained, norms[0]
            add(f"{m} official, unaligned resize", b.net(net_input(raw, order, norm)))
            fl = faces[:, :, ::-1].copy()
            add(f"{m} official + flip fused",
                unit(b.net(net_input(faces, order, norm))) + unit(b.net(net_input(fl, order, norm))))
            # the path scripts/reembed.py takes: insightface get_feat(BGR) on the converted onnx
            ins = get_model(str(path))
            ins.prepare(ctx_id=-1)
            via = np.vstack([ins.get_feat(list(faces[i : i + 16])) for i in range(0, len(faces), 16)])
            ref = b.net(net_input(faces, trained, norms[0]))
            cos = (unit(via) * unit(ref)).sum(1)
            print(f"{m} reembed path vs official net: mean cos {cos.mean():.6f}, min {cos.min():.6f},"
                  f" insightface mean/std {ins.input_mean}/{ins.input_std}", flush=True)
            rows[f"{m} reembed==official min cos"] = (float(cos.min()),)
    (OUT / f"auc_{tag}.json").write_text(json.dumps({k: list(map(float, v)) for k, v in rows.items()}, indent=1))


if __name__ == "__main__":
    main()
