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

- DONE 2026-12-30 22:47: full confirmatory run (A downloads/confirmatory, alt, Q, E, D). Tables downloads/confirmatory/paper_tables (T1-T11, README). Disk was full: user approved deleting */*_src/embeddings.npy (reproducible) of A, Q, E. Results summarised in notes/new_results_for_paper.md section 1; response letter [PENDING] spots filled (2 left: the legend line and the pairs bootstrap, not X/Y/Z/W). Headline: primary recall_id 0.809 [0.756, 0.861], precision 0.754, 68 false attendances; beats B2 on recall (+0.113), NOT better than FAD hits 3 (precision +0.120 for FAD, F1 diff n.s.); leave-camera-out -0.097 recall; alt labels recall 0.683, precision 0.837.

0. Advisor (2026-12-30): the deadline is still far off. Open: whether risk-controlled attendance goes into this revision (now post-lock, so exploratory) or a second paper. Earlier note: IJIES deadline, and whether risk-controlled attendance goes into this revision or a second paper (notes/followup_literature.md "Novelty plan"). If it goes in, pre-declare it as a further deviation before the labels-locked tag.
0c. 2026-12-31: pushed paper-v4 (6fe167f..eaf90ff). User: annotators = faculty students (DECISIONS "Annotators"); wording rewritten in the 4 gitignored drafts (backups *.before_annotators_2026-12-31.md, now gitignored); new [TODO: authors] for annotator count, second rater, independence (letter l.123), confidentiality; check letter l.26 "conflicts decided by the lecturer". Question sheet for authors (31 questions, VN): notes/drafts/cau_hoi_tac_gia.md. v1-quoted letter numbers all match the v1 docx (backup notes/response_letter_draft.before_v1check_2026-12-31.md); 309-test count removed; wording fixed at l.24, 72, 111, 131. Done 2026-12-31 (uncommitted, 374 tests pass): FAD on alt labels downloads/results/fad_alt/ (pooled .630/.930/.751, 16 FA; FAD-primary recall -0.053 [-0.105,-0.003], exploratory); D3 with/without profile-only downloads/results/d3_profile_only/ (only W/pooled primary change by 1 FA; none of the 15 profile-only IDs is present in any test session, only 3 enrolled -> D3 wording "present but unrecognisable" needs a fix); D2 downloads/results/d2_ids_vs_persons/ (persons column [TODO]; X "≈45" from the user vs 46/54 enrolled IDs present -> over-split); PENDING in notes/new_results_for_paper.md filled. Code: analysis/{sensitivity_fad_d3,d2_ids_vs_persons}.py + tests. Waiting on user: answers to question groups 1-3 (notes/drafts/cau_hoi_tac_gia.md), persons per class, removing assets/image.png. PaperOrchestra skill review: notes/drafts/paper_orchestra_skill.md. User wants to port Google's PaperOrchestra workflow to Claude Code skills (UI later); user chose 1a-4a: new local repo /mnt/ssd/ding/paper-orchestra-cc (own CLAUDE/PROGRESS/DECISIONS); phase 1 spec running there. notes/followup_literature.md citations fixed (uncommitted; Watchlist first author Kasım, 5 titles, Lee 2026 JDS, Best-Rowden TPAMI 2018 40(1), Aalto thesis Kreutzman 2021); open: Watchlist "threshold set on test data" claim unverified in full text. Number audit of the letter (paper-orchestra-cc 227f7cf, report out/ijies-2026-12-31/round2/numbers_report.md): 0 conflicts; 92 numbers not in result files (v1-paper figures, AI-audit 0.72, 144 frames...). Letter fixes found by adjudicators, APPLIED 2026-12-31 (backup notes/response_letter_draft.before_numfix_2026-12-31.md; vote rule per core/decision.py:62-69, 1 neighbour passes only at n=1; downloads/results/vote_floor/README.md:75 has the same wrong wording, not edited): l.131 B1 T06 "9/10, 9/12, F1 0.818" are v1 values, rebuild gives 9/11, 0.783; l.158 "1 to 5 vectors passes with one neighbour" wrong under count/min(K,n)>=0.8 (only n=1), check code; R2.7 "sample of 40, agreement 0.72" = 23/32; "intervals differ by about 0.01" is up to 0.02.
0b. OVERNIGHT RUN 2 DONE (2026-12-31 ~02:30): response-letter TODOs filled from exploratory pilot analyses (downloads/results/{pilot_funnel,pilot_rules,pilot_gallery,pilot_more_embedders,face_size,literature,speed}/README.md; merge log downloads/results/merge/{README,polish}.md, backups there). Code f1b70fa + d26bb64, full suite 371 passed. Self-made decisions: docs/backlog.md "overnight run 2". Remaining [TODO]s in the letter are authors-only or lost data (list in downloads/results/merge/README.md). Check: the letter now says "an author" confirmed identities and reviewed labels.
1. Lanes done 2026-12-30: A draft notes/drafts/paper_sections_v4.md; B downloads/results/camera_precision/README.md (T4 low precision = label coverage 22.6-84.2% by camera, not camera quality; 0 sure wrong ids on F90136076); D notes/drafts/ethics_R2_7.md + letter TODOs (left list in the D report: pilot analyses, consent docs, speed benchmark, literature). OPEN for the user: AI viewing sent face crops to a hosted model, against the CLAUDE.md rule "never send to outside services" and recorded only for class X (2026-12-25) - confirm the school permission covers all four classes and the 144 detection frames, and fix the rule; assets/image.png (public, 2026-02) may show students. WAITING ON USER: verify 144 detection frames (hub tab 3, U1_assisted), then det_eval and detector scoring.
2. Check before any camera claim: F90136076 precision 0.23 (T4) is probably labels (per-camera truth), not the camera.
5. Optional: detection annotation (hub tab 3); nice-to-haves in docs/backlog.md.

## Done (since last commit)

- (committed in the overnight commit; see git log)

## Unverified

- Real-data UI of "Nhóm đề xuất" tags checked by JSON only (no screenshots: privacy); layout checked on synthetic data.
