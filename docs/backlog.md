# Backlog: decisions made without the user

One entry per decision: what, why, source, how to undo. Newest first.

## 2026-12-16 overnight run 2

- NEEDS APPROVAL: protocol draft uses the gallery pose gate (main values) and B4 n_min=3, gap 0 as the primary rule, with B2 and FAD hits=3 next to it. Why: on the class_1 pilot it keeps B2's confirmations (49) with fewer false attendances on other classes (1 vs 11); the user was asked and had not answered. Chosen after seeing pilot and negatives, stated in the draft. Undo: revert the protocol commit before the tag; B2 stays implemented and reported.

## 2026-12-15 overnight run

- Gallery pose gate (clean_gallery --pose_csv) added as step 0, off by default; main values score 0.30, |yaw| 1.0, height 0.45-2.5, fixed from montages before any replay. Not adopted yet: user decides. Undo: do not pass --pose_csv.
- scripts/reembed.py embeds several models in one decode pass (Q,E,D) instead of three runs: the machine is CPU-bound and three passes were estimated at up to 33 h. Undo: pass one --embedder at a time.
- Re-embeds (Q, E, D) restricted to the sessions the analyses need (15/07 evening + X/Y/Z sessions): full corpus was ~7 h per model (~21 h total), 4x the estimate. Pair benchmark for other embedders then uses only pairs inside those sessions. Undo: rerun scripts/reembed.py without --sessions (resume keeps done logs).
- Note: lane B4 ran a pattern kill (pgrep -f "while pgrep" | xargs kill) that killed three of its own old wait shells; it was told to kill by exact PID only from now on.
- Audit verdict when no class has half the faces: plurality, ties to the worse class (wrong > unresolved > correct); protocol §8 says so. Undo: change verdict() in analysis/audit_confirmations.py and §8 before the tag.
- Join rule uses "other classes ≤ 0.30" (protocol text) not "< 0.30". Undo: analysis/recurrence.py constant.
- FAD sampling: fixed instants every 5 s on the clip clock, nearest logged frame within ~0.1 s, chosen before unaligned faces are dropped (faithful to the paper). FAD confirmation traced only to the hits on the track that reached --hits. Undo: sampled_mask in analysis/replay.py.
- Baseline mode (--emb_root) runs only B0, B2 and FAD, and needs explicit thresholds (docs/baseline_thresholds.md, lines like "tau: 0.31") and its own --out_root; FAD uses the B0 tau there. Undo: scripts/run_confirmatory.py.
- Leave-camera-out (T5) runs B2 only, with its own replay_lco.csv / audit_lco. Undo: scripts/run_confirmatory.py.
- stats --cluster_by identity requires class-prefixed IDs (X01..) so classes cannot merge.
- Cluster cross-check embedder for labelling (protocol Q3): E (AdaFace), as S16 proposed; it is the strongest non-ArcFace model we have. Undo: pass another --emb_root to analysis/track_cluster.py.
- Recurrence thresholds for adding 17/07 evening, 18/07, 25/07 mornings to a class (protocol Q6): join if ≥0.60 of good tracks match one class and <0.30 match any other, as S16 proposed. Undo: change the constants in analysis/recurrence.py before the protocol tag.
