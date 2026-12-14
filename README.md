# Open-set student attendance from classroom video

Code for the paper "Open-Set Student Attendance from Classroom Video" (IJIES, under revision).
Pipeline: YOLOv10m-face detection and ByteTrack, 5-point alignment, ArcFace R50 embedding,
FAISS top-K search, an open-set decision (tau, delta, rho), and a confirmation rule that turns
accepted faces into an attendance list.

![Result](assets/image.png)

## Setup

Python 3.10+ and [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync --extra dev          # creates .venv (torch, insightface, faiss-cpu, ultralytics, ...)
.venv/bin/python -m pytest tests -q
```

Models:
- Detector: `yolo_face/yolov10m-face.pt` (checkpoint from github.com/akanametov/yolo-face,
  release 1.0.0, GPL-3.0; URLs, sha256 and citation in `yolo_face/SOURCES.md`). Weights are
  gitignored; the v8, v11 and v12 m-size checkpoints are listed there too.
- Embedder and landmark detector: insightface `buffalo_l` (w600k_r50 and det_10g), downloaded to
  `~/.insightface` on first use.

## Pipeline

1. **Detect and track**: YOLO-face on every frame, ByteTrack ids (`core/detector.py`).
2. **Align** (`core/aligner.py`): SCRFD finds 5 landmarks in a 30% margin crop and the face is
   warped to the ArcFace 112x112 template. Faces without landmarks are **skipped**, as in the
   paper (`--keep_unaligned` falls back to resizing the box; `--no_align` disables alignment).
3. **Embed** (`core/embedder.py`): ArcFace R50, 512-d, L2-normalized, on one frame in
   `--frame_skip_recognition` (default 5).
4. **Search** (`core/database.py`): FAISS `IndexFlatIP`, top-K neighbors (K = 200).
5. **Decide** (`core/decision.py`): the best identity c* is accepted if its cosine is at least
   tau, it beats the runner-up by at least delta, and it holds at least a share rho of the K
   neighbors. Otherwise the face is unknown. tau only is B0, plus delta is B1, plus rho is B2.
6. **Confirm** (`core/confirmation.py`, `core/recognizer.py`):
   - B0-B2, B4: present after n_min accepted faces at least min_gap seconds apart
     (n_min = 1, min_gap = 0 is B0-B2).
   - B3 (`--rule B3 --d_min S`): present after S seconds on screen; a track keeps the label of its
     latest accepted face, and overlapping coverage counts once.
7. **Attendance output** (`core/attendance_db.py`): SQLite plus CSV under `output/attendance/`,
   with wall-clock times and the video time (seconds from video start) of first and last sighting.

## Run online

```bash
.venv/bin/python main.py \
  --input_video_path video.mp4 --output_video_path result.mp4 \
  --face_detector_model_path yolo_face/yolov10m-face.pt \
  --face_index_path gallery.index --face_label_path gallery.pkl --id_to_name_path id2name.json \
  --preset paper_b2
```

Defaults are the paper's pre-calibration values (tau 0.6, delta 0.1, rho 0.8, K 200, n_min 3,
min_gap 2 s). `--preset paper_b0 ... paper_b4` loads the frozen operating points instead, e.g.
paper_b2 = tau 0.62, delta 0.20, rho 0.8, K 200, n_min 1, min_gap 0; options given explicitly
override the preset. `--legacy` reproduces the first paper version (see
`config/settings.py`). Build the enrollment index with
`build_gallery.py --gallery_dir <label>/<crops> --index_path ... --label_path ...`.

## Offline workflow

Evaluation runs on logs instead of video, so decision rules can be replayed without the GPU.

```bash
# 1. one log per video: detections, tracks, alignment flag, embeddings (GPU)
.venv/bin/python extract.py --video clip.mp4 --out_dir downloads/logs/<clip> \
  --face_detector_model_path yolo_face/yolov10m-face.pt
# 2. analyses on the logs (CPU)
.venv/bin/python -m analysis.replay  ...   # B0-B4 rules, grids, presets, session union over cameras
.venv/bin/python -m analysis.quality ...   # face size and quality per camera and time of day
.venv/bin/python -m analysis.pairs   ...   # label-free track-pair verification benchmark
```

Each module documents its options in its docstring (`python -m analysis.<name> --help`).
`scripts/clean_gallery.py` applies the paper's four gallery-cleaning steps as a manifest.
Data under `downloads/` is biometric and gitignored; never commit it.

## Layout

```
config/settings.py   RecognitionConfig, PRESETS, CLI options
core/                detector, aligner, embedder, database, decision, confirmation, recognizer,
                     attendance_db
analysis/            offline replay and evaluation on extract.py logs
extract.py           dump per-face logs of a video      build_gallery.py   build the FAISS index
main.py              online pipeline                    tests/             pytest suite
```
