# Progress

Updated: 2026-12-14. Rules: CLAUDE.md. Decisions: DECISIONS.md. Paper/review notes: notes/paper_notes.md.

## Goal

Revise and extend the IJIES paper (strategy A, see DECISIONS.md) using all downloaded classroom video, not only 15/07 evening. Near-term: build label-free evaluations on the other sessions: (1) open-set negative benchmark, (3) per-camera quality stats, (2) track-pair verification benchmark; later (4) light positive test on 17/07 evening, plus the code gaps listed in notes/paper_notes.md §3 (gallery cleaning, B3 wiring, metrics/stats code).

## Data (facts, checked 2026-12-14)

- downloads/drive_videos/: 244 videos, 15.66 GiB, verified with `rclone check` (0 differences). Grouped_by_time/<CAM>/<date>/<HHMMSS_Total_..>/ holds 182 clips; Grouped/UNIDENTIFIED_CAMS holds 62 (16/06 has 29 unique clips + duplicates named "... 2.MP4").
- Camera map from on-screen overlay: F90136076=CAM_02 (front), F90136126=CAM_03, F90136119=CAM_06, FY3407255=CAM_07 (middle). F90136073 (left-low) and FK4135332 (CAM_05, right-low) unmapped to paper names.
- Sessions (clips): 10/07 morning 3, afternoon 11; 11/07 morning 41, afternoon 13; 15/07 morning 4, evening 18 (class_1, the paper); 16/07 morning 29, afternoon 16; 17/07 morning 5, afternoon 21, evening 9; 18/07 morning 4; 25/07 morning 8. All except 15/07 evening are other classes (no class_1 students assumed).
- Some 16/07 clips are 640x480 low bitrate (~1 MB/min) but decode fine.
- downloads/drive_videos_2/: class_1.json (39 roster IDs) and extracted/fusion_face_label_class_1/<id>/ (17 IDs).
- Frame previews: downloads/preview/index.html, served on http://127.0.0.1:8899 (python http.server).

## Now

- Extraction queue running in background (scripts/run_extract.py, 208 clips, ~12 h est. from 15:55 on 2026-12-14; class_1 15/07 evening first, then 16/06, then others). Monitor: `tail -f downloads/logs/run_extract.out`, downloads/logs/run_log.csv, downloads/logs/index.csv. Resume: rerun `.venv/bin/python scripts/run_extract.py` (skips clips with .json). Roll-call clips included (flag --skip_roll_call exists).
- Waiting on user: whether to add S7 = blind detection annotation (~120-150 frames stratified by camera x time from sessions not in the paper, boxes drawn without any YOLO output; answers R1.6).

## Next

1. Before replay: add offset_sec (clip start_time minus session start, seconds) and negative (class_label != class_1) columns to downloads/logs/index.csv for analysis.replay --mapping.
2. When S4-S5 report: run S2-S4 on the real logs; check 15/07 evening replay against the paper numbers before trusting other sessions.
2. Paper gallery = only crops from gallery clips/cameras (paper: 11,711 vectors before step 4 → 10,629 after, 193–965 per student; impossible from all 110,492 with a 1000 cap). Crop filenames (<id>_face_<n>_frame_<k>.jpg) carry no clip/camera → need from the user which crops/clips formed the gallery (or the original gallery folder). Until then the all-crops gallery from S5 is NOT the paper gallery; use it only for the negative benchmark and say so.
3. Freeze protocol (git tag) before running any new-session evaluation.

## Done (since last commit)

- S12 notes/baselines.md + models/embedders/ (~3.7 GB, sha256 in SOURCES.md): A–D + ArcFace R100 MS1MV2 run directly via --embedder; SFace needs batch-1 loop (128-d); AdaFace/MagFace/FaceNet need ONNX conversion (recipes in notes). QCFace IR100 (WACV 2026, arXiv 2510.15289) converted to models/embedders/QCFace_ir100/qcface_ir100_rgb255.onnx (ORT≈torch 4e-5); normalisation inferred, quick AUC on unaligned crops low (0.59 vs buffalo_l 0.72) → recheck with analysis/pairs.py on aligned data. Fadhilla 2026 (DOI 10.32520/stmsi.v15i9.6918) and Son 2020 (DOI 10.3390/sym12020307) pipelines summarised; rules-only replay feasible on our logs. .gitignore: added *.ckpt.

- S5: ORT CUDA works in the extract.py path without code changes (embedder + aligner on CUDAExecutionProvider). Gallery downloads/gallery/class_1_all/{index.faiss,labels.pkl}: 110,492 faces, 17 IDs, 90,012 aligned (81.5%) — NOT the paper gallery. scripts/run_extract.py written; timing: 5-min 1440p CAM_07 clip 257 s (~29 FPS, 21,251 faces).

- S8 scripts/clean_gallery.py + tests: 4 sequential steps per identity (dedup cos≥0.8 keep-first by sorted path; outlier cos-to-mean<0.2; farthest-point cap 1000; mislabel via medoids, min(0.3, p2)); deterministic, writes manifest/step counts/params with embeddings SHA1, optional symlink tree, never touches sources. Evidence: pytest → 87 passed; synthetic run at 110,492×512 in 55 s CPU. Ambiguities listed in its report (sequential stats on survivors, keep-first order, FPS start, single-pass medoids).

- S7 blind detection set: downloads/det_annot/frames/f000–f143.jpg (seed 20251214, stratified camera × time-of-day, excludes 15/07 evening and 16/06, no detector used) + frames.csv/README.md; tool `.venv/bin/python tools/annotate/server.py --port 8898` (127.0.0.1, labels → downloads/det_annot/labels/<annotator>/); docs/det_annotation_protocol.md; analysis/det_eval.py (IoU≥0.5 greedy, uncertain/too_small/<10px ignored). Evidence: pytest → 87 passed; server smoke-tested (serve, save/read label, path traversal rejected). Browser UI not exercised by a human yet. Two-annotator agreement not coded.

- S9 paper↔code fixes: recognizer skips unaligned faces (default on, --keep_unaligned to revert); PRESETS paper_b0..b4 moved to config/settings.py (replay imports them), --preset with explicit overrides; online B3 via --rule B3 --d_min (TrackTimeCounter); attendance_db adds first/last_seen_video_sec (migrated with ALTER TABLE); README rewritten. Evidence: `pytest tests test_attendance_db.py test_finalize.py` → 81 passed; main.py only checked by --help/arg parsing, not on a video.

- S10 analysis/stats.py + tests/test_stats.py: paired cluster bootstrap for recall/precision/F1 (roster vs identity-correct; identity-correct needs a track-level --audit CSV), FPIR on negative sessions, zero-event bounds per cluster, paired time-to-confirm, coverage curve. Inputs: replay CSV (camera==ALL rows) + truth CSV (session, identity, present[, cluster]). Evidence: pytest → 80 passed (synthetic). Caveat: with ~3 clusters percentile CIs are unreliable — check n_clusters.

- S11 notes/response_letter_draft.md: point-by-point skeleton for R1.1–R1.14, R2.1–R2.7 + table of 12 manuscript text edits; 34 [TODO] markers, no invented numbers. Open author items listed in the file (audit who/counts, independent attendance record, QCFace/Fadhilla runnable, ethics docs, frozen tag name, title, hardware of speed numbers: v1 used H100).

- S4 analysis/pairs.py + tests/test_pairs.py: genuine = same track ≥2 s apart; impostor = different sessions and different class (never class_1×class_1); TAR@FAR 1e-2/3/4 with resolvable flag, EER, ROC, strata by camera and face-size bin; contamination.csv (genuine cos < 0.2); --pairs_in re-scores same pair keys with another embedder root. Evidence: pytest → 46 passed (synthetic only). Index adapter: read_index().

- S2 analysis/replay.py + tests/test_replay.py: cached top-K search, rules B0–B4 (B0–B2 as param settings, B3 via confirm_by_track_time with bisection for time-to-confirm), session union over cameras via --mapping (log_dir, camera, session, offset_sec, negative), grids, presets paper_b0..b4 (paper_b2 = tau .62, delta .20, rho .8, K 200 from notes §1.7). Drops aligned==0 rows by default. Evidence: pytest → 41 passed (synthetic only).

- S3 analysis/quality.py + tests/test_quality.py: per (session,camera) and (time-of-day,camera) stats, face-size definitions in docstring (h_frac, sqrt_frac, h_1080…), share<32px tables to match the paper's 3.3/7.67/6.38%. CLI `python -m analysis.quality --logs_root R --index downloads/logs/index.csv --out_dir D`. Evidence: pytest → 32 passed (synthetic only). Needs index.csv with width/height and "morning/afternoon/evening" in session.

- S0 env: conda env facecls (py3.11) + uv 0.13.15; `uv sync --extra dev` → .venv (torch 2.5.1+cu121 CUDA ok, ultralytics 8.4.53, insightface 0.7.3, faiss 1.14.2, onnxruntime-gpu 1.26.0). buffalo_l fetched to ~/.insightface. Evidence: `.venv/bin/python -m pytest tests -q` → 27 passed. ORT CUDA needs `onnxruntime.preload_dlls()` (else libcudnn.so.9 not found) — checked with w600k_r50 session → CUDAExecutionProvider.
- S6 weights: yolo_face/yolov{8,10,11,12}m-face.pt from github.com/akanametov/yolo-face release 1.0.0 (GPL-3.0); sha256 + citation draft in yolo_face/SOURCES.md. Evidence: load + inference on 3 preview frames, all 4 detect 9-22 faces.
- analysis/logio.py: load_log, list_logs, write_fake_log, random_identities. Evidence: smoke test 200 rows round-trip, argmax matches truth.

- .gitignore: added yolo_face/*.pt and yolo_face/*.onnx. Evidence: `grep yolo .gitignore`.
- S1 manifest: scripts/build_manifest.py → downloads/manifest.csv (244 rows) + manifest_summary.md. Evidence: `python3 -I scripts/build_manifest.py` → 244 rows; 234 decodable. 10 files are 0 bytes (also 0 on Drive, rclone check matched sizes), all 10/07–11/07; 34 exact duplicates by sha1; Grouped and Grouped_by_time share no files. Filter on decodable==true and duplicate_of=="" before processing.

- Data download + verification, previews, notes/paper_notes.md. Evidence: `rclone check` → 244 matching, 0 differences.

## Unverified

- Some manifest "decodable" clips are truncated (e.g. a 10/07 FY3407255 clip: 284 s listed, ~76 s decodes) — logs for such clips will be short.

- That no class_1 student appears in other sessions (inferred from appearance).
- yolo-face BibTeX in SOURCES.md (author name guessed).
