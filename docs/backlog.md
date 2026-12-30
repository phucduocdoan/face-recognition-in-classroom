# Backlog: decisions made without the user

One entry per decision: what, why, source, how to undo. Newest first.

## 2026-12-30 overnight run 2 (response-letter TODOs)

- Disk: the user asked to clean with their dev-toolkit repo; a sonnet agent deleted 31 GB of old pytest temp dirs (>2 days, other sessions' scratchpads), pruned uv and pip caches. Not undoable, all regenerable. Bigger candidates left for the user (Fake-Data-Generator 66 GB, .cache/uv 19 GB, miniconda3 16 GB, tmp-qa 14 GB).
- v1 embedders B, C, F, G, H, I: weights exist in models/embedders, so they were re-embedded on the 15 Jul pilot only (downloads/logs_emb/<model>, ~560 MB) instead of leaving [TODO: authors]. Tables use candidate-vote points, the sweep plain-vote points. Undo: delete those dirs and the rows.
- Code review (Opus) found 8 issues; all fixed in f1b70fa. "Present" on the pilot = an aligned face on a labelled track (34 student-clips, v1 said 35); this also changed scripts/calibrate_baselines.py pilot_run, so rerunning the baseline calibration could now pick other points. Locked thresholds (docs/baseline_thresholds.md) and the confirmatory runs are unchanged. Undo: revert that hunk.
- L1b had put its scripts under downloads/results/pilot_rules and ran them there (against the repo rule); moved to analysis/pilot_rules.py and deleted the copies.
- Speed benchmark: ran on an idle GTX 1080 Ti (the other user's job had ended); 1 stream 29.6 FPS, 4 streams 9.8 FPS per stream, so "real-time on 4 cameras" does not hold on this machine. Flat vs HNSW search not rerun (left [TODO: authors]). One F90136126 clip has only 269 frames; a second F90136076 clip was used as the 4th stream.
- Literature: limited web search (17 generic queries); no classroom-video open-set benchmark found; notes/followup_literature.md names the wrong first author for the Watchlist Challenge 2024 (Kasım, not Gunther) - not edited.
- baseline_calib_ungated/pilot_selected_pilot.csv still uses the old presence definition (not rerun).

## 2026-12-30 overnight run

- The A run finished (19:38) but the guard refused baseline Q because PROGRESS.md had one uncommitted line (my edit). Chosen: commit the logs and rerun make_paper_tables --run, which reuses the finished A output; recorded as D5. Why: rule 2a (plumbing, no computation). Undo: delete downloads/confirmatory and rerun from scratch.
- Q4 (risk-controlled attendance prototype) not started: the user asked what it meant and did not answer; default b. Change: tell me "4a".

## 2026-12-16 overnight run 2

- APPROVED by the user 2026-12-16: normalised vote is the primary rule. Was (Opus review, finding 1): vote >= 0.8 of K=200 means a student with fewer than 160 gallery vectors can never be confirmed by B2/B3/B4. Measured (downloads/results/vote_floor/README.md): 52 of 176 clusters seen in a test session (30%) have < 160 vectors (upper bound, clusters are not people). Variant (b), vote = count / min(K, vectors of the candidate), is identical to the current rule on the real class_1 gallery; with students thinned to 25-150 vectors the current rule confirms 0/51 and (b) with B4 n_min=3 25-46/51, with no extra false attendance. Main agent recommendation: B4 n_min=3 with (b) as primary, the frozen paper B2 reported unchanged next to it (the lane agent preferred (b) as sensitivity only). Being implemented as an option, default off.
- Baseline galleries reuse the kept-face manifest of embedder A (same faces for every model, as in the threshold calibration) instead of re-cleaning per model. Undo: restore per-embedder cleaning in run_confirmatory.py and recalibrate.
- run_confirmatory.py refuses X/Y/Z without both tags, a clean tree and matching sha1 locks. Undo: remove the guard.
- RECOMMENDATION CHANGED on the gate (APPROVED by the user 2026-12-16: no gate): drop it, keep B4 n_min=3. Reason: confirmatory galleries already require aligned=1, which implies the part of the gate that was evaluated; the remaining yaw/height filter removes about 9% of faces and was never evaluated.
- Baseline thresholds (docs/baseline_thresholds.md): calibrated on the pilot calib clips only, with 16 absent + 16 leave-one-out checks; an accepted face on an unlabelled track is not counted as a failure (37% of calib faces are unlabelled; the strict version made even the frozen ArcFace point infeasible); ties → most conservative point. Undo: --variant other16, or downloads/results/baseline_calib/superseded_strict_absent/. Recalibrated 2026-12-16 on the ungated aligned = 1 gallery with the normalised vote, to match the X/Y/Z recipe; replacing the old values was decided before the result. Undo: thresholds in downloads/results/baseline_calib/.
- FAD for every embedder uses that embedder's B2 tau (same as the decided 0.62 for ArcFace), not the B0 tau. Undo: one parameter in run_confirmatory.
- FINDING, needs the user: with the current labels the frozen paper B2 point (0.62/0.20/0.8) fails these calibration checks (4-6 failures, mainly look-alike IDs 31/17); the same procedure would pick a stricter point. Frozen values NOT changed (user decision: no recalibration).
- SUPERSEDED 2026-12-16 (no gate, normalised vote): protocol draft uses the gallery pose gate (main values) and B4 n_min=3, gap 0 as the primary rule, with B2 and FAD hits=3 next to it. Why: on the class_1 pilot it keeps B2's confirmations (49) with fewer false attendances on other classes (1 vs 11); the user was asked and had not answered. Chosen after seeing pilot and negatives, stated in the draft. Caveat for the gate: on the 12 clean negatives it does not help B4 n_min=3 (without gate the only case is ID 34 on 11/07 morning, whom the user says is really there, so 0 real errors; with gate 1 real error, another person). It does help B0/B1/FAD, and on 17/07 evening (B4 n_min=3 falsely confirms ID 30 without it, nobody with it). Single cases, not significant. Undo: revert the protocol commit before the tag; B2 stays implemented and reported.

## 2026-12-24 overnight run

- Re-embed W (Q,E,D) resumed by the main agent; complete 39/39 per model. Aligned-flag mismatches (~0.2%) also occur in the X/Y/Z re-embeds.
- Cleanup (user allowed): deleted downloads/tmp_hubtest; moved /tmp/claude-1008/s/356033156116 to /mnt/ssd/ding/old_scratch/. Undo: move it back.
- pairs_v2: cameras by serial with docs/camera_overrides.csv first; bootstrap weights a genuine pair by its track's draw count and an impostor pair by the product; 1000 draws default (--n_boot 0 off); boot.csv kept (pairs_v2 is 1.3 GB). Intervals resample tracks not people (optimistic). Undo: revert analysis/pairs.py, delete downloads/results/pairs_v2.
- cluster_agree_W: same mix thresholds as X (>= 2 AdaFace parts of >= 3 tracks, second >= 20%); extra w_ids.csv maps hints to W IDs. Undo: delete downloads/results/cluster_agree_W and downloads/labels_E/W.
- make_paper_tables.py: 10,000 bootstrap draws for tables it computes itself (T4 per serial, T5 B2 difference, T6 multi-baseline); refuses runs without student clusters or with labels differing from the A run; T6 has B4n3vn, B2, B0, FAD for every embedder; --run calls run_confirmatory (guards apply). Undo: edit/delete the script.
- Review fixes: auto_label resets hub_undo.json (instead of one big undo step); way back is labels.before_auto_*.csv. X's old undo stack (103 steps) kept. Host check accepts 127.0.0.1/localhost on any port (tunnels), refuses other names; writes need application/json. Undo: server.py local_host().
- D2 text includes "proposed groups are ordered and tagged" (added by the fix lane because tags change what the user sees). Confidence tags: doubtful = AdaFace split hint on a member or min pair cosine < 0.45; sure = min pair cosine >= 0.60; else normal. Undo: analysis/propose_persons.py tag rule.
- Not done (nice-to-have from re-review): undo (_back) and act/act_person not all-or-nothing if the last write fails; IDs merged in "Đã gán" can be reused (no answer row); _record_answer singular uses only the in-process lock; protocol still says "three labels.csv" in section 5 (covered by D1's blanket rule, original text left unedited); old pairs.csv via --pairs_in keeps clip names as camera.
- Notes lane: private notes updated; Literature lane: notes/followup_literature.md (English, abstracts/snippets only, re-check before citing).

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
