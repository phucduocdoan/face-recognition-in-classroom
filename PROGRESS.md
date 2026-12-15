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

- OVERNIGHT RUN (user, 2026-12-15 12:10): implement the confirmatory protocol TODOs, rerun clustering/recurrence after the queue, negative benchmark + quality + pairs, embedder re-embeds; commit locally per batch, no push. Backlog: docs/backlog.md. Brief: docs/overnight_brief.md. Batch A committed (f7bb2ed, c61ffa2). E1 (R1.9 runner-up + temporal-rule sensitivity, exploratory) and E2 (R1.2 gallery×calibration matrix) running. Batch B running (14:10): B4 GPU re-embeds QCFace, E, D restricted to 15/07 evening + X/Y/Z sessions (full corpus was ~7 h/model), then pairs + cluster agreement.

- Extraction queue DONE 2026-12-15 14:22: 208/208 clips processed (203 ok, rest skipped as undecodable/empty), 208 rows in downloads/logs/index.csv.

- Agents running (2026-12-15): S17 Fadhilla track-confirm baseline in analysis/replay; S18 QCFace preprocessing check (CPU).
- Waiting on user: everything is on the review hub http://127.0.0.1:8890 (questions tab + labelling tab); old page 8897 still works (needed for the confirmatory test); a glance at the 7 negative false-attendance sheets downloads/results/negative/fa_sheet_*.jpg (are they class_1 students? my read: no); (a) names per row in downloads/results/gallery_source/inspect_id30_id18.jpg; (b) 17/07 evening sheets http://127.0.0.1:8896/ (python http.server on downloads/results/xsession_1707): ID 18 (21 tracks, cos up to 0.78) and ID 33 (cos 0.82) look like the same students to me; 44/377 good tracks ≥0.55. If confirmed, 17/07 evening is a partial-overlap session, not a clean negative.

## Next

Scope (user, 2026-12-15): >1 month, full plan. Decisions in DECISIONS.md "Paper strategy".

1. The user checks downloads/results/gallery_source/inspect_id30_id18.jpg (gallery ID 30/6/37/18 vs the tracks accepted as 30/18) and says, per row, who it is. Findings so far: the tracks behind the ID 30 and ID 18 confirmations mostly have 0 labelled crops (crop labels cover ~41% of log rows), e.g. T07 track 4 (209 faces accepted as 30, 0 labelled) looks like gallery ID 30 to me; T07 tracks 2350/2927 are labelled ID 6 (97-100%) yet 125/102 faces were accepted as 30 (ID 6 vs 30 look alike); T06 track 588 has the timestamp overlay over the face. Likely label gaps plus some 6↔30 confusion; not settled until the user looks.
2. The user labels X/Y/Z on the review page: `.venv/bin/python tools/label_clusters/server.py --port 8897` → http://127.0.0.1:8897 (autosaves downloads/labels/<class>/labels.csv). After the queue ends rerun `analysis/track_cluster.py` for X/Y/Z (existing labels are kept); distance cut 0.5 is untuned.
3. When the queue ends: check whether 17/07 evening, 18/07 and 25/07 mornings recur in X/Y/Z (same recurrence check: good tracks, cos>0.55; script in scratchpad cropsrc/ss.py, move to analysis/).
4. Write docs/confirmatory_protocol.md (enroll on first session, calibration = frozen paper B2 point + grid on X's 2nd session, test on later sessions, same- vs unseen-camera, leave-camera-out) and git tag it BEFORE running any X/Y/Z replay.
5. Negative benchmark, analysis.quality, analysis.pairs on all logs; embedder re-embeds (A–I, QCFace) one GPU job at a time.
6. The user annotates the 144-frame detection set with tools/annotate (declared not independent).

## Done (since last commit)

- U1 review hub http://127.0.0.1:8890 (tools/review_hub, scripts/make_review_questions.py → downloads/review/questions.json, 59 questions; answers → downloads/review/answers.json; labelling tab writes downloads/labels/<class>/labels.csv). Headless screenshots of both tabs show images. Fixed blank-status labels being ignored (tests/test_label_status.py). `pytest tests` → 183 passed.

- Label page fix (committed 68dcf2d): /api/state globbed the ~10k-file crop folder once per track (~130 s, page showed no images); now one listdir per request: X/Y/Z state in 0.08-0.09 s; headless Chromium screenshot shows thumbnails. Server restarted on 127.0.0.1:8897.

- B3 (downloads/results/negative/README.md): clean negative benchmark, 12 sessions, 3.45M faces, class_1 gallery_src07: B0 0 FA; B1 1 FA; B2=B3=B4 10 accepted faces, 6 false attendances in 4/12 sessions (FPIR 2.9e-6); FAD 11 accepted, 0 FA. 17/07 evening reported apart: B2 3,469 accepted faces, 4 IDs confirmed (returning students likely). Quality: CAM_02 39% faces <32 px, CAM_07 1.7%. Pairs (aligned, ArcFace): TAR@FAR 1e-2/1e-3/1e-4 = 0.756/0.503/0.244, EER 0.100; pair lists in downloads/results/negative/pairs_arcface*/. B2's 6 FA contradict the paper's 0 on other-class clips. F2 sheets (downloads/results/negative/fa_sheet_*.jpg): to me all look like different people (occluded/head-down, 33-64 px, scores 0.623-0.661 just above tau, often no runner-up in top-200) → real false attendances from single-face confirmation; IDs 20 and 34 attract most.

- B2 (full logs): recurrence (downloads/results/recurrence/) assigns no extra session: 17/07 evening best class_1 0.34, 18/07 morning best Z 0.33, 25/07 morning best class_1 0.28 → protocol §2 and CLASSES unchanged. Re-clustered (enroll ≥10 faces, test ≥5): X 2272 tracks/143 clusters (74 multi-session), Y 3264/201 (53), Z 2986/136 (59). No labels.csv existed yet; old clusters.csv backed up in scratchpad bk/.

(committed bb886e1)

- S16: docs/confirmatory_protocol.md draft (18 sections, 10 open questions in §18, 11 TODO scripts incl. student-cluster bootstrap in analysis/stats.py) + tests/test_confirmatory_protocol.py (doc vs code consistency); `pytest tests` → 125 passed. Not frozen: needs user answers + TODO scripts first.
- S17: FAD rule (Fadhilla et al. 2026, Sistemasi 15(9), doi 10.32520/stmsi.v15i9.6918) in analysis/replay.py (--rule FAD --hits --sample_interval --fad_prototypes), notes/fadhilla_method.md, 5 tests; `pytest tests` → 121 passed. Synthetic only. Open for user: FAD tau (rec. 0.62), interval 5 s + 0 sensitivity, hits 3 (+2), prototypes vs full gallery (both), our tracker as approximation.

## Unverified

- Some manifest "decodable" clips are truncated (e.g. a 10/07 FY3407255 clip: 284 s listed, ~76 s decodes) — logs for such clips will be short.

- That no class_1 student appears in other sessions: recurrence check (good tracks, cos>0.55) gives ≤27% vs 71–92% for real recurring classes; 17/07 evening, 18/07, 25/07 not checked yet.
- yolo-face BibTeX in SOURCES.md (author name guessed).
