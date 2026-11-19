import os
import time
from glob import glob
from typing import List, Tuple
import numpy as np
import cv2
import insightface
from insightface.utils import ensure_available

from core.aligner import FaceAligner

EMBED_BATCH = 32


class FaceEmbedder:
    def __init__(self, model: str = 'buffalo_l', norm_threshold: float = 0.0, device: str = 'cuda'):
        """model: an insightface model-pack name (buffalo_l uses w600k_r50) or a path to an
        ArcFace .onnx file (e.g. glint360k_r100.onnx)."""
        if not model.endswith('.onnx'):
            ensure_available('models', model)  # downloads the model pack on first use
        self.model = insightface.model_zoo.get_model(model)
        ctx_id = 0 if device == 'cuda' else -1
        self.model.prepare(ctx_id=ctx_id)
        self.model_file = self.model.model_file
        self.norm_threshold = norm_threshold

    def extract_embeddings(self, faces_bgr: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, float]:
        """Embeds 112x112 BGR faces (the colour order ArcFaceONNX.get_feat expects).

        Returns (embeddings, keep, fps). embeddings has one raw (not normalized) row per input
        face; keep marks the rows whose L2 norm reaches norm_threshold. Callers filter their own
        per-face data (track ids, labels) with the same mask so rows stay aligned.
        """
        start_time = time.time()
        # onnxruntime's CUDA provider re-runs its exhaustive cuDNN algorithm search every time the
        # batch size changes (~75 ms per call instead of ~10 ms), so every call is padded to one
        # fixed batch size with blank faces and the padding rows are dropped.
        chunks = []
        for i in range(0, len(faces_bgr), EMBED_BATCH):
            chunk = list(faces_bgr[i:i + EMBED_BATCH])
            padding = [np.zeros_like(chunk[0])] * (EMBED_BATCH - len(chunk))
            chunks.append(self.model.get_feat(chunk + padding)[:len(chunk)])
        embeddings = np.vstack(chunks) if chunks else np.empty((0, 512), np.float32)
        elapsed = time.time() - start_time
        fps_embed = 1.0 / (elapsed + 1e-6)

        keep = np.linalg.norm(embeddings, axis=1) >= self.norm_threshold
        return embeddings, keep, fps_embed

    def process_folder(self,
                       folder_path: str,
                       aligner: FaceAligner,
                       batch_size: int = 32,
                       ) -> Tuple[np.ndarray, List[str], int]:
        """Embeds a gallery laid out as folder_path/<label>/<face image>.

        Each image is treated as one face crop and goes through the same aligner as the
        queries. Returns (embeddings, labels, n_aligned) for the kept faces.
        """
        all_embeddings = []
        all_labels = []
        n_aligned = 0

        faces_batch = []
        labels_batch = []

        def flush():
            embs, keep, _ = self.extract_embeddings(faces_batch)
            all_embeddings.append(embs[keep])
            all_labels.extend(label for label, k in zip(labels_batch, keep) if k)

        for label in sorted(os.listdir(folder_path)):
            label_dir = os.path.join(folder_path, label)
            if not os.path.isdir(label_dir):
                continue

            for img_path in sorted(glob(os.path.join(label_dir, "*.*"))):
                img = cv2.imread(img_path)
                if img is None:
                    print(f"[!] Không đọc được ảnh: {img_path}")
                    continue

                h, w = img.shape[:2]
                face, aligned = aligner.align(img, (0, 0, w, h))
                n_aligned += aligned
                faces_batch.append(face)
                labels_batch.append(label)

                if len(faces_batch) == batch_size:
                    flush()
                    faces_batch, labels_batch = [], []

        if faces_batch:
            flush()

        if all_embeddings:
            stacked_embs = np.vstack(all_embeddings).astype("float32")
        else:
            stacked_embs = np.empty((0, 512), dtype="float32")

        return stacked_embs, all_labels, n_aligned
