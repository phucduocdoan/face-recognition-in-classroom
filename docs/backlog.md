# Backlog: decisions made without the user

One entry per decision: what, why, source, how to undo. Newest first.

## 2026-12-16 overnight run 2

- NEEDS THE USER (Opus review, finding 1): vote >= 0.8 of K=200 means a student with fewer than 160 gallery vectors can never be confirmed by B2/B3/B4. Measured (downloads/results/vote_floor/README.md): 52 of 176 clusters seen in a test session (30%) have < 160 vectors (upper bound, clusters are not people). Variant (b), vote = count / min(K, vectors of the candidate), is identical to the current rule on the real class_1 gallery; with students thinned to 25-150 vectors the current rule confirms 0/51 and (b) with B4 n_min=3 25-46/51, with no extra false attendance. Main agent recommendation: B4 n_min=3 with (b) as primary, the frozen paper B2 reported unchanged next to it (the lane agent preferred (b) as sensitivity only). Being implemented as an option, default off.
- Baseline galleries reuse the kept-face manifest of embedder A (same faces for every model, as in the threshold calibration) instead of re-cleaning per model. Undo: restore per-embedder cleaning in run_confirmatory.py and recalibrate.
- run_confirmatory.py refuses X/Y/Z without both tags, a clean tree and matching sha1 locks. Undo: remove the guard.
- RECOMMENDATION CHANGED on the gate (needs approval): drop it, keep B4 n_min=3. Reason: confirmatory galleries already require aligned=1, which implies the part of the gate that was evaluated; the remaining yaw/height filter removes about 9% of faces and was never evaluated. The code default is still gate ON until the user decides.
- Baseline thresholds (docs/baseline_thresholds.md): calibrated on the pilot calib clips only, with 16 absent + 16 leave-one-out checks; an accepted face on an unlabelled track is not counted as a failure (37% of calib faces are unlabelled; the strict version made even the frozen ArcFace point infeasible); ties → most conservative point. Undo: --variant other16, or downloads/results/baseline_calib/superseded_strict_absent/.
- FAD for every embedder uses that embedder's B2 tau (same as the decided 0.62 for ArcFace), not the B0 tau. Undo: one parameter in run_confirmatory.
- FINDING, needs the user: with the current labels the frozen paper B2 point (0.62/0.20/0.8) fails these calibration checks (4-6 failures, mainly look-alike IDs 31/17); the same procedure would pick a stricter point. Frozen values NOT changed (user decision: no recalibration).
- NEEDS APPROVAL: protocol draft uses the gallery pose gate (main values) and B4 n_min=3, gap 0 as the primary rule, with B2 and FAD hits=3 next to it. Why: on the class_1 pilot it keeps B2's confirmations (49) with fewer false attendances on other classes (1 vs 11); the user was asked and had not answered. Chosen after seeing pilot and negatives, stated in the draft. Caveat for the gate: on the 12 clean negatives it does not help B4 n_min=3 (without gate the only case is ID 34 on 11/07 morning, whom the user says is really there, so 0 real errors; with gate 1 real error, another person). It does help B0/B1/FAD, and on 17/07 evening (B4 n_min=3 falsely confirms ID 30 without it, nobody with it). Single cases, not significant. Undo: revert the protocol commit before the tag; B2 stays implemented and reported.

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
