# Progress

Updated: 2026-12-15. Rules: CLAUDE.md. Decisions: DECISIONS.md. Paper/review notes: notes/paper_notes.md.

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
- M1 done (downloads/results/gallery_source/README_merge.md): merging ID 37 into 30 leaves B2/B3/B4 unchanged but breaks B0/B1/FAD on the 12 clean negatives (sessions with false attendance 0/1/0 → 12/12/9). Cause, seen on the crops: the 15 ID-37 crops are tops of heads / head-down / hand-covered faces and match any head-down face; their old medoid also removed 125 similar crops of other IDs. Size and sharpness do not separate them, so the gate must be pose-based.
- Q1 (agent running): gallery pose gate on src07m, then negatives + pilot for all rules with and without the gate (includes the E1 rerun on src07m). Output downloads/results/gallery_gate/.
- B4: one-pass re-embed Q,E,D running (log downloads/logs_emb_multi.out). 18:49: Q 58, E 12, D 12 logs. Resume after a session restart: `.venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder Q,E,D --device cuda --sessions 2025-07-15_evening 2025-07-10_morning 2025-07-15_morning 2025-07-17_morning 2025-07-10_afternoon 2025-07-17_afternoon 2025-07-11_afternoon 2025-07-16_afternoon`. Then: analysis.pairs on the same pairs, AdaFace track_cluster to a separate --out, cluster_agree.
- Review hub: `.venv/bin/python tools/review_hub/server.py` → http://127.0.0.1:8890. It dies with the session; restart it. Questions answered by the user (58 of 59). No X/Y/Z labels.csv saved yet.
- Waiting on user: X/Y/Z labelling on the hub; whether to adopt the gallery pose gate (show Q1 results); the main rule (see Next 1).

## Next

Scope (user, 2026-12-15): >1 month, full plan. Decisions in DECISIONS.md "Paper strategy".

1. When Q1 finishes: show the user B2 vs B4 n_min 2/3 vs FAD (and B2 + quality gate if approved) on pilot + negatives, and let them choose the main rule BEFORE the protocol tag. Preliminary (src07): clean-negative false attendances B2 6, B4 n_min=2 2, n_min=3 1, FAD hits=3 0; pilot confirmations over 4 splits (50 present): B2 49, B4 n_min=2/3 49, FAD hits=3 40. R1.9: at K=200 the runner-up is absent for 91% of accepted pilot faces (margin test nearly vacuous with 16 IDs); taking the runner-up from the whole gallery leaves negative FA at 6.
2. Calibrate baseline thresholds on the 15/07 pilot (docs/baseline_thresholds.md) once the Q/E/D embeddings exist.
3. Finish docs/confirmatory_protocol.md, then git tag it BEFORE any X/Y/Z replay.
4. After the X/Y/Z labels are done: lock them (sha1) and run scripts/run_confirmatory.py.
5. The user annotates the 144-frame detection set (declared not independent); move it into the review hub.

## Done (since last commit)

- Nothing yet.

## Unverified

- Some manifest "decodable" clips are truncated (e.g. a 10/07 FY3407255 clip: 284 s listed, ~76 s decodes) — logs for such clips will be short.

- That no class_1 student appears in other sessions: recurrence check (good tracks, cos>0.55) gives ≤27% vs 71–92% for real recurring classes; 17/07 evening, 18/07, 25/07 not checked yet.
- yolo-face BibTeX in SOURCES.md (author name guessed).
