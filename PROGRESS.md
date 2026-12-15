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

- Extraction queue running in background (scripts/run_extract.py, 208 clips, ~12 h est. from 15:55 on 2026-12-14; class_1 15/07 evening first, then 16/06, then others). Monitor: `tail -f downloads/logs/run_extract.out`, downloads/logs/run_log.csv, downloads/logs/index.csv. Resume: rerun `.venv/bin/python scripts/run_extract.py` (skips clips with .json). Roll-call clips included (flag --skip_roll_call exists). 2026-12-15: queue died at 08:11 after 170/208 (session ended, no error); resumed 10:46, ~3 h left.
- Waiting on user: the paper gallery crop/clip list.

## Next

1. Get the paper's gallery crop list from the user (paper: 11,711 vectors → 10,629 after cleaning; crop names carry no clip/camera), then rebuild with scripts/clean_gallery.py and rerun the 15/07 sanity replay (downloads/results/sanity_1507/mapping.csv).
2. When the queue finishes (~12 h from 2026-12-14 15:55): run replay on all negative sessions (FPIR, false attendance per session/camera), analysis.quality, analysis.pairs; collect into results tables.
3. Embedder baselines: after S13, re-embed on GPU (after the queue) and run analysis.pairs --pairs_in for A–D + QCFace.
4. Human: try tools/annotate on a few frames, then pick an annotator for the 144-frame blind set.
5. Freeze protocol (git tag) before any new-session evaluation.

## Done (since last commit)

- S13 scripts/reembed.py + tests/test_reembed.py: re-embeds logged boxes (sequential grab/retrieve, same aligner) into downloads/logs_emb/<tag>/ mirroring downloads/logs; embedders A–I, Q (QCFace); E/F/G converted to ONNX (*_rgb255.onnx, ORT vs torch ≤1.1e-5). Evidence: pytest → 93 passed; buffalo_l re-embed vs original on CAM_07__184848.927: median cos 1.0000, 88% > 0.999 (rest = 0.1-px box rounding). 5-s-clip AUCs 0.90–0.95 (too small to rank). GPU estimate ~1–2 h per embedder for all logs (unmeasured). AdaFace channel order still unverified.

- Sanity replay 15/07 evening, preset paper_b2, gallery class_1_all → downloads/results/sanity_1507/b2.csv (mapping.csv adds offset_sec from clip start, negative=False). Test clips: T07 CAM_07__200028 confirms 16 IDs (paper: 16 present), T06 CAM_06__192643 12 (12 present), T02 CAM_02__185944 6 (7 present). NOT a valid result: class_1_all holds crops from every evening clip, test clips included (leakage); it only shows the pipeline runs end to end.

## Unverified

- Some manifest "decodable" clips are truncated (e.g. a 10/07 FY3407255 clip: 284 s listed, ~76 s decodes) — logs for such clips will be short.

- That no class_1 student appears in other sessions (inferred from appearance).
- yolo-face BibTeX in SOURCES.md (author name guessed).
