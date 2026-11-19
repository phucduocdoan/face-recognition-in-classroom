"""Builds the FAISS enrollment index from gallery_dir/<label>/<face crop>.

Gallery faces go through the same aligner and embedder as the queries, so build one index
per (embedder, alignment) configuration.
"""
import argparse
import os

import torch

from core.aligner import FaceAligner
from core.database import FaceIndexDatabase
from core.embedder import FaceEmbedder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery_dir', required=True)
    parser.add_argument('--index_path', required=True)
    parser.add_argument('--label_path', required=True)
    parser.add_argument('--embedder', default='buffalo_l',
                        help='insightface model-pack name or path to an ArcFace .onnx file')
    parser.add_argument('--no_align', dest='align', action='store_false',
                        help='Resize the crop instead of 5-point alignment (ablation)')
    parser.add_argument('--norm_threshold', type=float, default=0.0,
                        help='Drop embeddings with a smaller L2 norm (0 keeps all)')
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    aligner = FaceAligner(enabled=args.align, device=device)
    embedder = FaceEmbedder(args.embedder, args.norm_threshold, device)
    embeddings, labels, n_aligned = embedder.process_folder(args.gallery_dir, aligner)

    for path in (args.index_path, args.label_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    db = FaceIndexDatabase(dim=embeddings.shape[1], use_cosine=True)
    db.add_batch(embeddings, labels)
    db.save(args.index_path, args.label_path, overwrite=True)
    print(f"model={embedder.model_file} faces={len(labels)} identities={len(set(labels))} "
          f"aligned={n_aligned}")


if __name__ == '__main__':
    main()
