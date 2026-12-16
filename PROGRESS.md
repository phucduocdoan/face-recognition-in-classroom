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

- OVERNIGHT RUN (user, 2026-12-15): work autonomously, commit locally per batch, never push. Self-made decisions: docs/backlog.md. Brief for agents: docs/overnight_brief.md.
- M1 done (downloads/results/gallery_source/README_merge.md): merging ID 37 into 30 leaves B2/B3/B4 unchanged but breaks B0/B1/FAD hits=3 on the 12 clean negatives (sessions with false attendance 0/1/0 → 12/12/9). Cause: 125 crops of other IDs (tops of heads, head-down, covered faces) that the old ID-37 medoid used to remove. No ID-37 crop survives cleaning in src07m; the 15 ID-37 vectors are a hub only in the control gallery src07r.
- Q1 done (downloads/results/gallery_gate/README.md, tables.md): optional gallery gate = SCRFD landmarks found + plausible fit (scripts/face_pose.py, clean_gallery --pose_csv, off by default; threshold fixed before replay). src07m → gated main src07mg, false attendances on clean negatives: B0 81→0, B1 29→0, B2 6→11, B4 n_min=2 2→3, B4 n_min=3 1→1, FAD hits=3 20→0. Pilot confirmed/identity-correct/missed (51 present), gated: B2 and B4 49/36/3, FAD hits=3 41/36/10. 17/07 evening: no false ID with the main gate.
- OVERNIGHT 2 (2026-12-16): P1 protocol/runner/probes, P2 baseline thresholds, P3 hub, P4 letter draft (private) done. Tests rerun by the main agent: 218 passed with `pytest tests --basetemp=downloads/tmp_pytest/run` (the default /tmp fails with OSError: disk / is full, 92 MB left). Opus review of 6379dd6 done: P1/P2 tables recomputed independently and correct; 7 confirmed findings: (1) B2/B3/B4 can never confirm a student with < 160 gallery vectors (rho .8 x K 200); (2) baselines silently skip missing clips; (3) 7 of 10 X enroll clips have no camera id, so "unseen camera" is unproven; (4) no tag/lock guard, output dirs reusable; (5) FAD per-face rates use all faces as denominator at 5 s sampling; (6) audit_summary double counts session + camera; (7) probe tables drop zero rows, no pooled row. R1 done and committed: 2,4,5,6,7 fixed, baselines reuse embedder A manifests (--ref_root), docs/camera_overrides.csv; `pytest tests --basetemp=downloads/tmp_pytest/run` → 235 passed; Opus re-check of 42d3c02: numbers correct; guard bypasses (renamed sessions, unlisted inputs) and 2 baseline-run bugs (embedder comparison with different labels, wrong gate in run_info) → fixed and committed (lock files written with `run_confirmatory.py --write_locks FILE`, protocol section 15); full suite 246 passed. R2 done: (1) may hit up to 30% of X/Y/Z students (52/176 clusters, upper bound); vote = count / min(K, candidate vectors) fixes it with no extra false attendance on class_1. R3 done and committed: option vote_norm candidate (presets conf_b4_n3_vn, conf_b2_vn, secondary, default off), equal to vf.py on the pilot and two thinned galleries, full suite 260 passed. If it becomes primary: make it first in run_confirmatory RULES and also run it for the baselines (they skip it now). (3) settled by the main agent from frames (downloads/preview/camid/): the 7 clips are CAM_02 x2, CAM_07, CAM_05, F90136073, CAM_03, CAM_06, so X enrolls on all six cameras and no unseen-camera group exists; leave-camera-out is the only R2.6 evidence (R1 adds docs/camera_overrides.csv). X is fully embedded: AdaFace cluster check of X done (downloads/results/cluster_agree_X/README.md): 143 vs 138 clusters on the same 2,272 tracks, ARI 0.939; 5 ArcFace clusters may mix people (s015, s020, s004, s070, s075; s070 strongest), 16 pairs may be one person (best: s007+s080, s037+s075, s015+s066). The hub does not show cluster ids, so after the user labels X, compare labels.csv with these hints and ask only about the conflicts. Same check for Y and Z when their embeddings exist.
- Baselines (docs/baseline_thresholds.md): B2 points Q .80/.38/.6, E .74/.36/.8, D .68/.40/.8; B0 tau .90/.82/.82. The frozen ArcFace B2 point fails 4-6 of the 32 checks with current labels (IDs 31/17); kept by the no-recalibration rule.
- WAITING ON USER: main rule and gate. Recommendation: B4 n_min=3 with the normalised vote (count / min(K, candidate vectors)) as primary, frozen paper B2 reported next to it, NO gate. On real frames the gate's landmark-failure part is already implied by aligned=1 (4 of 827 removed faces); what remains is a yaw/height filter never evaluated. The draft and run_confirmatory.py still have the gate ON by default; if the user agrees, flip the default (or --no_pose_gate) and edit protocol sections 1a, 9, Q11.
- B4: one-pass re-embed Q,E,D running (log downloads/logs_emb_multi.out). Target is 97 logs per model (the earlier "58" was wrong). Died 21:32 with the session, restarted 2026-12-16 00:31: 15/07 evening and X done. Died again about 04:12 with the session at 54/97 (E, D), restarted 2026-12-16 09:45 (machine load now 2, not 30). Resume after a session restart: `.venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder Q,E,D --device cuda --sessions 2025-07-15_evening 2025-07-10_morning 2025-07-15_morning 2025-07-17_morning 2025-07-10_afternoon 2025-07-17_afternoon 2025-07-11_afternoon 2025-07-16_afternoon`. Then: analysis.pairs on the same pairs, AdaFace track_cluster to a separate --out, cluster_agree.
- Review hub: `.venv/bin/python tools/review_hub/server.py` → http://127.0.0.1:8890. It dies with the session; restart it. Tabs: questions, face labelling (biggest cluster first), detection boxes (144 frames, annotator A). Screenshots downloads/preview/hub_p3/shots/. Questions answered by the user (58 of 59). No X/Y/Z labels.csv saved yet.
- Waiting on user: X/Y/Z labelling on the hub; the gate and the main rule (above).

## Next

Scope (user, 2026-12-15): >1 month, full plan. Decisions in DECISIONS.md "Paper strategy".

1. After the user picks the gate and the main rule: write both into docs/confirmatory_protocol.md (and the X/Y/Z gallery build) BEFORE the tag. R1.9: at K=200 the runner-up is absent for 91% of accepted pilot faces (src07), so the margin test is nearly vacuous with 16 IDs.
3. Finish docs/confirmatory_protocol.md, then git tag it BEFORE any X/Y/Z replay.
4. After the X/Y/Z labels are done: lock them (sha1) and run scripts/run_confirmatory.py.
5. The user annotates the 144-frame detection set (declared not independent) in hub tab 3.

## Done (since last commit)

- Nothing yet.

## Unverified

- Some manifest "decodable" clips are truncated (e.g. a 10/07 FY3407255 clip: 284 s listed, ~76 s decodes) — logs for such clips will be short.

- Other sessions are not fully free of class_1 students: 18 and 33 attend 17/07 evening and 34 was seen on 11/07 morning (user). Full-log recurrence with class_1 is at most 0.34 (downloads/results/recurrence/), so a few more unnoticed students are possible.
- yolo-face BibTeX in SOURCES.md (author name guessed).
