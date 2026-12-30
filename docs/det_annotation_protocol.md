# Face-detection annotation protocol

The mode in use is **model-assisted** (next section). The blind text after it is the **original plan**;
its "Blindness requirement" no longer holds for the assisted annotator. Eligibility, box convention,
matching and reporting apply to both.

## Model-assisted mode (2026-12-30)

Decision (DECISIONS.md "Data access"): the 144 frames are not annotated blind. A model pre-draws boxes,
an AI reviews them and the user verifies every frame. The paper discloses this.

1. Prefill: `python -m analysis.det_prefill --render` runs SCRFD det_10g (insightface buffalo_l),
   threshold 0.3, on the whole frame at 1x and 0.5x and on 2x-upscaled tiles (small frames: 2x and 4x),
   merged by NMS, into `downloads/det_annot/prefill/`. No YOLO model is used: yolov8/10/11/12m-face are
   the detectors under test.
2. AI review: AI agents view every frame with numbered boxes (plus zoomed crops; school permission,
   DECISIONS "Data access", local viewing only) and write `ai_review/<frame>.json`: false boxes,
   suspected missed faces, suggested flags, verdict ok or check.
3. Verification: hub tab 3, annotator name ending in `_assisted` (`U1_assisted`). Prefill boxes load as
   editable boxes with the suggested flags; false suspects are marked "AI: sai?"; suspected misses are
   dashed "AI: thiếu?" boxes to accept or reject. "check" frames come first (this replaces the shuffled
   order). The user looks at the whole of every frame, "ok" ones included.
4. Each saved box records `origin`: prefill_kept, prefill_moved, ai_accepted or user_added.
5. Anchoring report: `python -m analysis.det_eval --labels downloads/det_annot/labels --annotator
   U1_assisted --out_dir <dir>`: boxes added, prefill boxes deleted, moved (IoU < 0.9), AI suggestions
   accepted and rejected, AI-false boxes deleted.

Bias to disclose: the ground truth is anchored on SCRFD and on the AI review. A face that both miss is
more likely to be missed by the user too, and a slightly loose box is likely to be kept. This favours
detectors that err like SCRFD (box shape in particular, which affects IoU) and tends to make recall an
upper bound. Excluding the YOLO models from the prefill limits, but does not remove, the bias towards the
detectors under test. There is one annotator, not independent; no agreement figure from a second blind
annotator exists unless one is added. The report in step 5 shows how much the user changed; a low edit
rate can mean a good prefill or an uncritical check, and the report cannot tell these apart.
Settings were fixed before review (0.3; not tuned against the detectors under test).

Purpose: independent ground truth for detector recall and false positives (reviewer R1.6). The
2025 paper's 105 hand-counted faces were pooled from the detectors' own boxes, so recall was an
upper bound. This set is drawn and labeled without any detector.

## Blindness requirement (original plan)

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

## Tool (blind mode)

`python tools/annotate/server.py [--port 8898]`, open http://127.0.0.1:8898/, enter an
annotator name. Labels: `downloads/det_annot/labels/<annotator>/<frame_id>.json`. A frame counts as
reviewed when you press Enter/N (also for frames with no faces).
