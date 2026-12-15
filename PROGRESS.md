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

## Next

Scope (user, 2026-12-15): >1 month, full plan. Decisions in DECISIONS.md "Paper strategy".

1. The user checks downloads/results/gallery_source/inspect_id30_id18.jpg (gallery ID 30/6/37/18 vs the tracks accepted as 30/18) and says, per row, who it is. Findings so far: the tracks behind the ID 30 and ID 18 confirmations mostly have 0 labelled crops (crop labels cover ~41% of log rows), e.g. T07 track 4 (209 faces accepted as 30, 0 labelled) looks like gallery ID 30 to me; T07 tracks 2350/2927 are labelled ID 6 (97-100%) yet 125/102 faces were accepted as 30 (ID 6 vs 30 look alike); T06 track 588 has the timestamp overlay over the face. Likely label gaps plus some 6↔30 confusion; not settled until the user looks.
2. The user labels X/Y/Z on the review page: `.venv/bin/python tools/label_clusters/server.py --port 8897` → http://127.0.0.1:8897 (autosaves downloads/labels/<class>/labels.csv). After the queue ends rerun `analysis/track_cluster.py` for X/Y/Z (existing labels are kept); distance cut 0.5 is untuned.
3. When the queue ends: check whether 17/07 evening, 18/07 and 25/07 mornings recur in X/Y/Z (same recurrence check: good tracks, cos>0.55; script in scratchpad cropsrc/ss.py, move to analysis/).
4. Write docs/confirmatory_protocol.md (enroll on first session, calibration = frozen paper B2 point + grid on X's 2nd session, test on later sessions, same- vs unseen-camera, leave-camera-out) and git tag it BEFORE running any X/Y/Z replay.
5. Negative benchmark, analysis.quality, analysis.pairs on all logs; embedder re-embeds (A–I, QCFace) one GPU job at a time.
6. The user annotates the 144-frame detection set with tools/annotate (declared not independent).

## Done (since last commit)

- S15: analysis/track_cluster.py + tools/label_clusters/{server.py,index.html} + tests/test_track_cluster.py. Run on partial logs: X 1994 good tracks → 108 clusters (63 span ≥2 sessions), Y 2025 → 134 (49), Z 2544 → 110 (57). Page fixed for speed: 10 clusters/page with prev/next, lazy images, images cached (max-age 1 day); headless Chromium screenshot shows thumbnails load (X c000 = one person across 3 sessions).
- Fixed analysis/logio.list_logs: with_suffix broke on dotted camera names, so replay --logs, quality and pairs found 0 real logs; now 171. tests/test_logio.py; `pytest tests` → 116 passed.

- S14: scripts/reconstruct_gallery.py (stages gallery/tracks/check/all) + tests/test_reconstruct_gallery.py; analysis/replay.py --dump_accepted. Reproduces gallery_src07 byte-identical (10,513 vectors, 16 IDs). Track labels from crops (paper rule) → identity_correct_summary.csv: confirmed/present T07 16/16, T06 12 confirmed (11 present ones + ID 30 not present; 2 present missed), T02 5/6, calib 16 (ID 18 not present). No confirmation's first accepted face is on a track labelled as another ID. `pytest tests` → 115 passed.

- Paper gallery reconstructed without the lost list: each crop matched to its source clip by frame number + max cosine vs that clip's log (downloads/results/gallery_source/crop_source.csv; 86k of 110k crops at cos>0.7). Gallery = crops (cos>0.7) from the paper's 11 gallery clips (CAM07 184848..194510, CAM06 185410+191005, CAM03 185719; 44.5 min, matches Table 2), clean_gallery v src07: 11,784 before step 4 / 10,528 after (paper 11,711 / 10,629); ID 37 (15 kept, latecomer, not enrolled) dropped → gallery_src07.faiss 10,513 vectors, 16 IDs, per-ID 187..979 median ~676 (paper 193..965, median 672). Replay paper_b2 per split (mapping_split.csv): calib 16, T07 (200028+200529) 16, T06 12, T02 5; paper 16/11/5. Identity correctness not checked yet.

- S13 scripts/reembed.py + tests/test_reembed.py: re-embeds logged boxes (sequential grab/retrieve, same aligner) into downloads/logs_emb/<tag>/ mirroring downloads/logs; embedders A–I, Q (QCFace); E/F/G converted to ONNX (*_rgb255.onnx, ORT vs torch ≤1.1e-5). Evidence: pytest → 93 passed; buffalo_l re-embed vs original on CAM_07__184848.927: median cos 1.0000, 88% > 0.999 (rest = 0.1-px box rounding). 5-s-clip AUCs 0.90–0.95 (too small to rank). GPU estimate ~1–2 h per embedder for all logs (unmeasured). AdaFace channel order still unverified.

- Sanity replay 15/07 evening, preset paper_b2, gallery class_1_all → downloads/results/sanity_1507/b2.csv (mapping.csv adds offset_sec from clip start, negative=False). Test clips: T07 CAM_07__200028 confirms 16 IDs (paper: 16 present), T06 CAM_06__192643 12 (12 present), T02 CAM_02__185944 6 (7 present). NOT a valid result: class_1_all holds crops from every evening clip, test clips included (leakage); it only shows the pipeline runs end to end.

## Unverified

- Some manifest "decodable" clips are truncated (e.g. a 10/07 FY3407255 clip: 284 s listed, ~76 s decodes) — logs for such clips will be short.

- That no class_1 student appears in other sessions (inferred from appearance).
- yolo-face BibTeX in SOURCES.md (author name guessed).
