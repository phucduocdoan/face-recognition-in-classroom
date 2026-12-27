# Progress

Updated: 2026-12-16. Rules: CLAUDE.md. Decisions: DECISIONS.md. Paper/review notes: notes/paper_notes.md.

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

- Protocol FROZEN 2026-12-16 (tag confirmatory-protocol-v1, local). Primary conf_b4_n3_vn, no gate, frozen B2 next to it, row for < 25 vectors. Deviations in protocol section 15: D1 class W added (2026-12-23), D2 actual labelling procedure + pair benchmark on test sessions (2026-12-24).
- Classes (user-confirmed from face recurrence downloads/results/recurrence/session_matrix.txt + whole-class frames): X 10/07 m → 15/07, 17/07 m; Y 10/07 a → 17/07 a; Z 11/07 a → 16/07 a; W 11/07 m → 18/07, 25/07 m. Not used: 16/06 a (paper demo, 8 people), 16/07 m (single session), 17/07 evening (other class). Answers in downloads/labels/class_confirm.csv.
- WAITING ON USER: merge IDs into persons on hub tab 2 "Nhóm đề xuất" (tags rất chắc / bình thường / đáng ngờ; start with Z). IDs now X 85, Y 172, Z 142, W 243; proposals at thr .45 → persons X 60, Y 70, Z 61, W 71 (X has ~45 students per session; per-session ID counts X 69/56/68 mean splits also within sessions). The machine never merges labels (user, 2026-12-24). Clusters < 3 tracks stay unlabelled (X 52, Y 82, Z 51, W 48 clusters).
- WAITING ON USER (2026-12-27): hub tab 2 "Ghép buổi" (new, uncommitted: tools/review_hub/*, analysis/link_candidates.py, tests; 71 hub tests pass, lane reported full suite 330 pass). Only 16 X test IDs lack an enrolment (10/07) track; AI draft in downloads/labels/X/ai_trial/link_suggestions.csv: 3 medium links (X58→X02, X70→X37, X77→X27), 1 low, 1 NONE, 11 UNSURE. X58→X02 was answered "different" earlier by the user (said_no). Excess persons in X come mostly from 10/07 itself (69 IDs), handled in "Nhóm đề xuất". Quality filtering by norm does not help (downloads/results/quality_merge_X/README.md; 240/2236 clash pairs > .45, so no auto-merge).
- AdaFace hints: downloads/results/cluster_agree_{X,Y,Z,W}/ (W: ARI 0.912, 13 possible mixes, w_ids.csv).
- Hub: .venv/bin/python tools/review_hub/server.py → 127.0.0.1:8890 (dies with the session; restart). Overview frames: .venv/bin/python -m http.server 8891 --bind 127.0.0.1 --directory downloads/preview/classes. auto_label.py must run with the hub stopped (file lock + undo reset).
- Re-embeds Q,E,D complete for class_1 evening, X, Y, Z, W sessions. Baseline thresholds: docs/baseline_thresholds.md (frozen ArcFace point fails 4-5/32 checks; state in paper).
- Exploratory: pairs_v2 (downloads/results/pairs_v2/README.md): TAR@1e-3 A 16.5 [15.0,18.2], Q 5.7, E 8.2, D 16.0; per-camera strata fixed; intervals resample tracks (optimistic).

## Next

0. Waiting on the advisor: IJIES deadline, and whether risk-controlled attendance goes into this revision or a second paper (notes/followup_literature.md "Novelty plan"). Either way, pre-declare it as protocol deviation D3 before the labels-locked tag.

1. User finishes merging (Z, Y, X, W). Main agent then checks per-session ID counts vs whole-class frames and the AdaFace hints, asks only about conflicts.
2. Lock: run_confirmatory.py --write_locks docs/confirmatory_locks.sha1, commit, tag confirmatory-labels-locked (4 labels.csv). Never replay X/Y/Z/W before both tags.
3. One command: .venv/bin/python scripts/make_paper_tables.py --run --emb Q=downloads/logs_emb/QCFace_ir100 --emb E=downloads/logs_emb/E_adaface_ir101_webface12m --emb D=downloads/logs_emb/D_arcface_r100_ms1mv3 (thresholds from downloads/results/baseline_calib_ungated). Adjudicated numbers (12.3) are manual.
4. Fill notes/response_letter_draft.md and notes/new_results_for_paper.md (private) with the results; ethics (R2.7) and other author items listed there.
5. Optional: detection annotation (hub tab 3); nice-to-haves in docs/backlog.md (2026-12-24 run).

## Done (since last commit)

- (committed in the overnight commit; see git log)

## Unverified

- Real-data UI of "Nhóm đề xuất" tags checked by JSON only (no screenshots: privacy); layout checked on synthetic data.
