"""Logs every face of a video for offline evaluation (no window, no decisions).

Detection and ByteTrack run on every frame, as in the system. On one frame in every
frame_skip_recognition, each face is aligned and embedded. Outputs in out_dir:
  <camera>.csv   one row per embedded face
  <camera>.npy   its L2-normalized embedding (float16), same row order
  <camera>.json  settings, model files and video properties
Decisions (tau, delta, rho, K, n_min, ...) are then replayed offline on these logs.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from core.aligner import FaceAligner
from core.detector import FaceDetector, box_arrays
from core.embedder import FaceEmbedder

COLUMNS = ['camera', 'frame', 'time_sec', 'track_id', 'x1', 'y1', 'x2', 'y2',
           'det_conf', 'aligned', 'norm']


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--video', required=True)
    parser.add_argument('--camera', default=None, help='Camera name (default: video file stem)')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--face_detector_model_path', required=True)
    parser.add_argument('--embedder', default='buffalo_l',
                        help='insightface model-pack name or path to an ArcFace .onnx file')
    parser.add_argument('--det_conf', type=float, default=0.25)
    parser.add_argument('--half', action='store_true', help='Run the detector in FP16')
    parser.add_argument('--frame_skip_recognition', type=int, default=5)
    parser.add_argument('--no_align', dest='align', action='store_false',
                        help='Resize the detector box instead of 5-point alignment (ablation)')
    parser.add_argument('--legacy', action='store_true',
                        help='Preprocessing of the first paper version: no alignment, RGB input')
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    camera = args.camera or Path(args.video).stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = FaceDetector(args.face_detector_model_path, device, args.det_conf, args.half)
    aligner = FaceAligner(enabled=args.align and not args.legacy, device=device)
    embedder = FaceEmbedder(args.embedder, 0.0, device)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    embeddings = []
    frame_count = 0
    start = time.time()

    with open(out_dir / f'{camera}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            boxes, _ = detector.detect(frame)
            if frame_count % args.frame_skip_recognition != 0:
                continue
            xyxy, track_ids, confs = box_arrays(boxes)
            if len(xyxy) == 0:
                continue

            aligned_faces = [aligner.align(frame, box) for box in xyxy]
            faces = [face for face, _ in aligned_faces]
            if args.legacy:
                faces = [cv2.cvtColor(face, cv2.COLOR_BGR2RGB) for face in faces]
            raw, _, _ = embedder.extract_embeddings(faces)
            norms = np.linalg.norm(raw, axis=1)
            embeddings.append((raw / norms[:, None]).astype(np.float16))

            for box, track_id, conf, (_, aligned), norm in zip(xyxy, track_ids, confs, aligned_faces, norms):
                writer.writerow([camera, frame_count, f'{frame_count / fps:.3f}', int(track_id),
                                 *(f'{v:.1f}' for v in box), f'{conf:.4f}', int(aligned),
                                 f'{norm:.3f}'])

            if frame_count % (args.frame_skip_recognition * 200) == 0:
                print(f'{camera}: frame {frame_count}/{n_frames} '
                      f'({frame_count / (time.time() - start):.1f} FPS)')
    cap.release()

    stacked = np.concatenate(embeddings) if embeddings else np.empty((0, 512), np.float16)
    np.save(out_dir / f'{camera}.npy', stacked)
    meta = {**vars(args), 'camera': camera, 'device': device, 'video_fps': fps,
            'frames': frame_count, 'faces': len(stacked), 'embedder_file': embedder.model_file,
            'seconds': round(time.time() - start, 1)}
    with open(out_dir / f'{camera}.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
