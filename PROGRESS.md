# Progress

Updated: 2026-12-29. Rules: CLAUDE.md. Decisions: DECISIONS.md. Paper/review notes: notes/paper_notes.md.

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

- Protocol FROZEN 2026-12-16 (tag confirmatory-protocol-v1, local). Primary conf_b4_n3_vn, no gate, frozen B2 next to it. Deviations in protocol section 15: D1 class W added, D2 labelling procedure, D3 AI-assisted merges + profile-only IDs (2026-12-29).
- Classes (user-confirmed): X 10/07 m → 15/07, 17/07 m; Y 10/07 a → 17/07 a; Z 11/07 a → 16/07 a; W 11/07 m → 18/07, 25/07 m. Not used: 16/06 a (demo), 16/07 m, 17/07 evening.
- AI labelling pass done 2026-12-29 (DECISIONS "AI labelling"): IDs X 85→82, Y 172→130, Z 142→84, W 222→149. Logs downloads/labels/<c>/ai_labelling_log.csv; backups *.before_ai_2026-12-29.csv. Unsure items left apart (X 26, Y 78, Z 29, W 102).
- Audit done 2026-12-30 (analysis/ai_audit_score.py): agreement 23/32 = 0.72 [0.55, 0.84]; AI positives 15/16, negatives 8/16. Overturned decisions applied (IDs X 81, Y 129, Z 81, W 149). User chose (a): lock over-split labels + alt label set (T11), recorded in D3 and DECISIONS.
- Labels LOCKED 2026-12-30: docs/confirmatory_locks.sha1 (364 files incl. 4 labels.csv + 4 labels_alt), tag confirmatory-labels-locked. Final IDs X 81, Y 129, Z 81, W 149 (after the Y16/Z14 clash splits Y and Z are one higher; see the labels). Remaining clustering clashes reported in D3, not fixed.
- Hub: .venv/bin/python tools/review_hub/server.py → 127.0.0.1:8890 (dies with the session). Overview: .venv/bin/python -m http.server 8891 --bind 127.0.0.1 --directory downloads/preview/classes.
- Profile-only flag: analysis/face_pose.py; 15 IDs flagged (X 1, Y 1, Z 2, W 11); hub hides them by default.
- test_e2e_four_classes failed once in a full run, passed alone (possibly flaky, cause unknown).
- Exploratory: pairs_v2 TAR@1e-3 A 16.5, Q 5.7, E 8.2, D 16.0; quality filtering by norm does not help merges (downloads/results/quality_merge_X/README.md).

## Next

- RUNNING: the slow table run was stopped (A on X done in downloads/confirmatory). Commit 8897022 adds a replay stats cache (12 min → about 30 s per warm call; GPU and thread limits rejected because they change FAISS bits). Verifying: run_confirmatory --classes X --out_root downloads/confirmatory_verifyX (log downloads/logs_verifyX.out); compare every CSV with downloads/confirmatory/X. If identical: mv downloads/confirmatory downloads/confirmatory_partial_2026-12-30, rerun make_paper_tables (command in step 3 plus --alt_labels downloads/labels_alt), TMPDIR on /mnt/ssd (/ has 150 MB free), and record the code change as a protocol deviation. Model-assisted detection annotation built (uncommitted; lane: full suite 342 passed): analysis/det_prefill.py, downloads/det_annot/{prefill,ai_review}/ (3895 SCRFD boxes; AI: 422 false, 53 missed, 143/144 frames "check"), hub tab 3 annotator U1_assisted with prefill and origin tracking, det_eval anchoring report, protocol doc section "Model-assisted mode". WAITING ON USER to verify 144 frames in tab 3.

0. Advisor (2026-12-30): the deadline is still far off. Open: whether risk-controlled attendance goes into this revision (now post-lock, so exploratory) or a second paper. Earlier note: IJIES deadline, and whether risk-controlled attendance goes into this revision or a second paper (notes/followup_literature.md "Novelty plan"). If it goes in, pre-declare it as a further deviation before the labels-locked tag.
1. Run the tables: make_paper_tables.py --run --emb Q=... --emb E=... --emb D=... --alt_labels downloads/labels_alt (see step 3 for the emb paths). Labels must not change any more.
2. Lock: run_confirmatory.py --write_locks docs/confirmatory_locks.sha1, commit, tag confirmatory-labels-locked (4 labels.csv). Never replay X/Y/Z/W before both tags.
3. One command: .venv/bin/python scripts/make_paper_tables.py --run --emb Q=downloads/logs_emb/QCFace_ir100 --emb E=downloads/logs_emb/E_adaface_ir101_webface12m --emb D=downloads/logs_emb/D_arcface_r100_ms1mv3. Adjudicated numbers (12.3) are manual.
4. Fill notes/response_letter_draft.md and notes/new_results_for_paper.md (private); ethics (R2.7) must now also cover the AI viewing of faces.
5. Optional: detection annotation (hub tab 3); nice-to-haves in docs/backlog.md.

## Done (since last commit)

- (committed in the overnight commit; see git log)

## Unverified

- Real-data UI of "Nhóm đề xuất" tags checked by JSON only (no screenshots: privacy); layout checked on synthetic data.
