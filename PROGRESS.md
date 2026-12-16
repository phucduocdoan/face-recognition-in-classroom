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

- Protocol FROZEN 2026-12-16: git tag confirmatory-protocol-v1 (local, not pushed). Primary rule conf_b4_n3_vn, no gallery gate, paper B2 next to it, row for students with < 25 vectors. Any later change is a deviation (protocol section 15). Evidence: pytest tests → 263 passed; class_1 checks in downloads/results/vote_final/README.md (pilot 49/36/3 of 51; 12 negatives: only the real ID 34; 17/07 evening falsely confirms ID 30, the known cost of no gate).
- Baseline thresholds recalibrated on the ungated gallery (docs/baseline_thresholds.md): B2 points Q .76/.38/.8, E .76/.36/.8, D .62/.40/.8; B0 tau .90/.82/.82. The frozen ArcFace points also fail checks there (B2 4-5 of 32, B0 8-9); kept by the no-recalibration rule, must be stated in the paper.
- WAITING ON USER: label class X on the hub, tab 2 (13:24: 1 of 143 clusters saved). Then the main agent compares with downloads/results/cluster_agree_X/README.md (possible mixes s015, s020, s004, s070, s075; best same-person pairs s007+s080, s037+s075, s015+s066) and asks only about conflicts; then Y and Z.
- 346 MB of our old scratch files in /tmp/claude-1008/s/356033156116: move to /mnt/ssd when the running jobs end.
- B4: one-pass re-embed Q,E,D running (log downloads/logs_emb_multi.out). Target is 97 logs per model (the earlier "58" was wrong). Died 21:32 with the session, restarted 2026-12-16 00:31: 15/07 evening and X done. Died again about 04:12 with the session at 54/97 (E, D), restarted 2026-12-16 09:45 (machine load now 2, not 30). Resume after a session restart: `.venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder Q,E,D --device cuda --sessions 2025-07-15_evening 2025-07-10_morning 2025-07-15_morning 2025-07-17_morning 2025-07-10_afternoon 2025-07-17_afternoon 2025-07-11_afternoon 2025-07-16_afternoon`. Then: analysis.pairs on the same pairs, AdaFace track_cluster to a separate --out, cluster_agree.
- Review hub: `.venv/bin/python tools/review_hub/server.py` → http://127.0.0.1:8890. It dies with the session; restart it. Tabs: questions, face labelling (biggest cluster first), detection boxes (144 frames, annotator A). Screenshots downloads/preview/hub_p3/shots/. Questions answered by the user (58 of 59). No X/Y/Z labels.csv saved yet.
- 2026-12-16 12:12: Y fully embedded; AdaFace check of Y done (downloads/results/cluster_agree_Y/README.md): 201 vs 200 clusters, ARI 0.957, 8 possible mixes. Z embedding running (2 of 13+16 clips per model). X labels: 1 of 143 clusters saved (X01, 74 tracks), so no label check yet.

## Next

1. When Z is embedded (check downloads/logs_emb/*/2025-07-11_afternoon and 2025-07-16_afternoon: 13 and 16 clips): analysis.track_cluster --class Z --emb_root downloads/logs_emb/E_adaface_ir101_webface12m --out downloads/labels_E --crops 0, then analysis.cluster_agree to downloads/results/cluster_agree_Z; analysis.pairs on the same pairs for each model.
2. After X, Y and Z are all labelled and checked: run_confirmatory.py --write_locks docs/confirmatory_locks.sha1, commit, tag confirmatory-labels-locked, then run scripts/run_confirmatory.py, then the baselines. Never replay X/Y/Z against a gallery before both tags.
3. The user annotates the 144-frame detection set (declared not independent) in hub tab 3.
4. Update notes/response_letter_draft.md and notes/new_results_for_paper.md (private) with the final rule and the new baseline thresholds.
