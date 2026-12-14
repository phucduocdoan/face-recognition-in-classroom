# Blind face-detection annotation protocol

Purpose: independent ground truth for detector recall and false positives (reviewer R1.6). The
2025 paper's 105 hand-counted faces were pooled from the detectors' own boxes, so recall was an
upper bound. This set is drawn and labeled without any detector.

## Blindness requirement

- Frames are chosen by `scripts/sample_det_frames.py` (fixed seed, stratified by camera x time of
  day, sessions not used in the paper). No detector, tracker or embedder output is used.
- The annotator must never see detector or recognizer output on these frames (no YOLO/SCRFD
  boxes, no previews with overlays, no earlier logs). `tools/annotate` only shows raw frames.
- Do not run any detector on `downloads/det_annot/frames` before all labels are final and the
  label files are archived (copy + sha256). Detector predictions are scored only afterwards.
- Do not tune thresholds on this set. Fix the detector settings (conf 0.25, image size) first.
- Preferably two annotators label independently; report agreement (matched at IoU 0.5), and
  evaluate against each, or against the union of agreed boxes with disagreements as uncertain.
- Frame order is shuffled; annotate each frame once in one pass, do not revisit after looking at
  detector results.

## What to label (eligibility)

Label every visible human face that satisfies all of:

- at least one eye is visible (or, for a profile, the eye on the visible side), and
- the face box height is >= 10 px at native resolution (frames are 1920x1080, 2560x1440 or
  smaller; zoom in the tool, but judge size in native pixels, shown in the status bar).

Include faces of anyone in the frame (students, lecturer, people at the back, partially
cropped by the frame border if the eye is visible). Exclude faces on posters or screens,
reflections, and faces where nothing but hair, back of head or mask-covered nose/mouth and no eye
is visible.

Flags (per box, keys 1-4):

- `occluded` (1): part of the face hidden by hand, object or other person.
- `profile` (2): head turned so that only one eye is visible (side view, yaw > ~60 deg).
- `uncertain` (3): you are not sure it is a face or not sure it meets the rule. Use it
  instead of guessing; do not spend time arguing.
- `too_small` (4): looks like a face but too small or blurred to place a box reliably
  (about < 10 px, or a blob). Do not draw anything for clear non-faces.

Boxes flagged `uncertain` or `too_small`, and any box with height < 10 px, are
ignore regions in the evaluation.

## Box convention

Tight axis-aligned rectangle around the visible face: top at the forehead hairline (include the
forehead, not the hair volume), bottom at the chin, left/right at the ear-to-ear visible extent
(cheek edge if the ear is hidden). For profile faces, from the forehead to the chin and from the
back of the visible ear (or jaw edge) to the nose tip. Do not guess hidden parts of occluded
faces: box only the visible extent, plus the likely forehead-to-chin extent if the occluder
covers it (mark `occluded`). Boxes are stored in native pixel coordinates.

## Matching rule for evaluation

Implemented in `analysis/det_eval.py`.

- A detection matches a ground-truth box when IoU >= 0.5.
- One-to-one, greedy by score: within each frame, detections are taken in decreasing score; each
  takes the unmatched regular box with the highest IoU >= 0.5. Unmatched detections that overlap an
  ignore box (IoU >= 0.5) are ignored (neither TP nor FP); the rest are false positives.
- Ground-truth boxes with no detection are false negatives, except ignore boxes (neither).
- Operating point: the detector's deployed confidence (0.25 for YOLOv10m-face). AP@0.5 is
  computed over all scores (all-point interpolation).

## What to report

- Recall, precision, number of FP and FP per frame (with Wilson 95% intervals for recall) per
  camera (6 serials), per time of day, and per face-size bin (native box height: <10, 10-16,
  16-24, 24-32, 32-48, 48+; recall by ground-truth height, FP by detection height), plus
  recall for profile versus frontal faces. The 32 px bin edge links to the paper's <32 px claim.
- Headline recall/precision pooled over all frames and AP@0.5; number of frames, ground-truth
  faces, ignored boxes per camera; annotator agreement if two annotators.
- The frame count is small, so report intervals and state which cells have < 30 faces.
- Name the checkpoints by their source repository and the architecture separately
  (yolo-face weights from akanametov/yolo-face; see yolo_face/SOURCES.md), and record the
  inference settings.

## Tool

`python tools/annotate/server.py [--port 8898]`, open http://127.0.0.1:8898/, enter an
annotator name. Labels: `downloads/det_annot/labels/<annotator>/<frame_id>.json`. A frame counts as
reviewed when you press Enter/N (also for frames with no faces).
