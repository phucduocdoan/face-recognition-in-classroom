# Confirmatory protocol: cross-session test on classes X, Y, Z

Status: DRAFT. To be frozen with the git tag `confirmatory-protocol-v1` before any X/Y/Z replay result is computed. After the tag, any change is a deviation (section 15), never an edit of the earlier text.

Source of the decisions: DECISIONS.md, "Paper strategy" (2026-12-15). Review points answered: R1.1, R2.1 (new frozen evaluation), R2.2 (clustered statistics), R2.4 (baselines), R2.5 (what "present" means), R2.6 (same camera vs unseen camera), R1.10 (label bias), R1.7 (two outcomes).

All numbers below are written down before any result exists. If something is not written here, it is decided by the rule in section 15, not by looking at results.

## 1. Question and claim

Question: does the frozen paper operating point (B2: tau 0.62, delta 0.20, rho 0.8, K 200) take attendance correctly in a later session of the same class, with a gallery built from a first session only and no recalibration?

The test is descriptive. There is no pass/fail threshold and no hypothesis test. Every number in sections 11 and 12 is reported, including bad ones.

The 15/07 evening session (class_1, the paper) is the pilot. It is exploratory and is not part of this test.

## 2. Classes, sessions and roles

Classes were found by track recurrence (good tracks, cosine > 0.55; 71-92% recurrence for X, Y, Z; class_1 recurs nowhere, max 27%). Session names are the log directories under downloads/logs/.

| Class | Enroll session (gallery only) | Test sessions |
|---|---|---|
| X | 2025-07-10_morning | 2025-07-15_morning, 2025-07-17_morning |
| Y | 2025-07-10_afternoon | 2025-07-17_afternoon |
| Z | 2025-07-11_afternoon | 2025-07-16_afternoon |

Rules:

- An enroll session is never scored. A test session is never used for the gallery, for thresholds or for any choice.
- Extra sessions: 2025-07-17_evening, 2025-07-18_morning, 2025-07-25_morning. Each is added to a class as a test session only if the recurrence check (section 3) assigns it, and only before the freeze tag. After the tag the list above is fixed. A session that is not assigned is not used in the confirmatory test.
- Roll-call clips (index.csv roll_call = true, "_diem_danh") are not used, neither for enrolling nor for testing (DECISIONS.md, Data).
- All other clips of a session are used, from all cameras, including clips that decode only partly (the log is whatever the extraction wrote) and clips from cameras with no serial (UNIDENTIFIED). Clips with a missing .csv/.npy/.json are listed in the lock file and skipped.
- Camera inventory (index.csv, 2026-12-15, extraction still running, so it may grow). Serials F90136076 = CAM_02, F90136126 = CAM_03, F90136119 = CAM_06, FY3407255 = CAM_07, FK4135332 = CAM_05, F90136073 = unnamed.

| Session | Clips | Camera serials (clips) |
|---|---|---|
| X 2025-07-10_morning (enroll) | 10 | UNIDENTIFIED 7, FY3407255 1, FK4135332 1, F90136119 1 |
| X 2025-07-15_morning | 4 | FY3407255, F90136119, FK4135332, F90136073 (1 each) |
| X 2025-07-17_morning | 5 | FY3407255, F90136119, FK4135332, F90136126, F90136076 (1 each) |
| Y 2025-07-10_afternoon (enroll) | 10 | FY3407255 2, FK4135332 2, F90136073 2, F90136076 2, F90136126 1, F90136119 1 |
| Y 2025-07-17_afternoon | 21 | FY3407255 5, F90136076 4, F90136119 3, FK4135332 3, F90136073 3, F90136126 3 |
| Z 2025-07-11_afternoon (enroll) | 13 | F90136073 4, F90136119 3, FY3407255 2, FK4135332 2, F90136126 1, F90136076 1 |
| Z 2025-07-16_afternoon | 16 | FK4135332 4, F90136119 3, F90136073 3, FY3407255 2, F90136076 2, F90136126 2 |

Table 1 of the paper reports the final counts (clips, minutes, faces, tracks, labelled tracks, students) from the frozen inputs (section 15).

## 3. Recurrence check for the extra sessions

Run once, after the extraction queue ends and before the freeze tag. Command (analysis/recurrence.py, moved from the scratchpad script cropsrc/ss.py):

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.recurrence --logs downloads/logs --sessions 2025-07-17_evening 2025-07-18_morning 2025-07-25_morning --classes X Y Z class_1 --min_cos 0.55

Definitions: a good track is one of analysis/track_cluster.py good_tracks (aligned, box width >= 40 px, norm > 20, >= 10 faces). Recurrence of session S with class c = share of S's good tracks whose best cosine (track mean embedding) to a good track of c's enroll session is > 0.55.

Assignment rule (fixed here): S joins class c if recurrence(S, c) >= 0.60 and recurrence(S, c') <= 0.30 for every other class c' (class_1 included; 0.30 is just above the 27% maximum seen for non-recurring pairs). Otherwise S is not assigned. The result table is saved in docs/confirmatory_recurrence.md (counts only) and the sessions of section 2 are edited before the tag.

## 4. Data fixed before the test

- Logs: downloads/logs/<session>/<clip>.csv/.npy/.json written by extract.py (detector, aligner, buffalo_l ArcFace "A", frame_skip_recognition and det_conf as stored in each .json). Faces without 5 landmarks (aligned = 0) are dropped in replay, as in the paper (no --keep_unaligned).
- The sha1 of every log file, of index.csv, of labels.csv and of each gallery file is recorded in docs/confirmatory_locks.sha1 (section 15). The git commit of extract.py/core at extraction time is recorded in the same file.
- Computation is on CPU only (CUDA_VISIBLE_DEVICES=).

## 5. Labelling

Goal: one anonymous identity per person, per class, across the enroll and test sessions of that class.

Procedure:

1. Cluster good tracks of all sessions of the class (enroll and test together), average linkage on cosine distance, cut 0.5 (untuned; it only sets the labelling workload):

       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class X
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class Y
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class Z

   Defaults: --logs downloads/logs, --threshold 0.5, --min_width 40, --min_norm 20, --min_faces 10 (enroll session), --min_faces_test 5 (test sessions; user decision Q2, 2026-12-15), --crops 4, sessions = the preset in analysis/track_cluster.py CLASSES. If section 2 gains sessions, CLASSES is edited in the same commit as the tag. Re-running keeps existing labels.
2. Cross-check with a second embedder (TODO). The ArcFace clusters are the decision model's own, so they may hide ArcFace's look-alike errors (R1.10). Re-embed the good tracks of X/Y/Z with embedder E (AdaFace IR-101, models/embedders/E_adaface_ir101_webface12m; chosen because it is the best non-ArcFace model of paper Table 4, open question Q3), cluster again with the same cut and list the tracks whose cluster partner differs between A and E for priority review:

       CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder E --sessions <X/Y/Z sessions>
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class X --emb_root downloads/logs_emb/E --out downloads/labels_E
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.cluster_agree --a downloads/labels --b downloads/labels_E --classes X Y Z

3. Review on the local page (127.0.0.1 only):

       .venv/bin/python tools/label_clusters/server.py --port 8897

   Open http://127.0.0.1:8897. The annotator assigns an ID (X01..., Y01..., Z01..., never a name), merges clusters, moves tracks, and sets status: empty (student of this class), not_student (lecturer, passer-by, poster, non-face) or unsure. Labels autosave to downloads/labels/<class>/labels.csv (columns log_dir, camera, track_id, cluster, identity, status).
4. Same ID for the same person in every session of the class. People who appear only in a test session get new IDs (non-enrolled people). A track that changes person (ID switch) or cannot be decided is set to unsure.
5. Annotator: the user only. The annotator is not independent (one person, saw machine clusters, no second rater). The paper states this and that the labels are machine-suggested then human-reviewed (R1.10). The annotator reviews labels without ever seeing a recognizer decision, a gallery match or a replay output for X/Y/Z.
6. Lock: when labelling is done, compute sha1sum of the three labels.csv, write them in docs/confirmatory_locks.sha1, commit and tag `confirmatory-labels-locked`. No label edit afterwards. The first replay of any X/Y/Z log against any gallery happens after this tag.

Coverage rule: only good tracks are clustered and labelled: >= 10 usable faces in the enroll session, >= 5 in a test session (user decision Q2, 2026-12-15). Other tracks stay unlabelled and are handled in section 8 (unresolved).

Consequence for the P2 breakdown (section 12.1): an enrolled student who is seen only on unlabelled tracks in a session counts as absent in the truth. A correct recognition of that student is then counted as known-absent false attendance, and the audit marks the confirmation unresolved (its faces are on unlabelled tracks). The two counts are reported side by side, so the reader sees how many of the known-absent cases are of this kind.

## 6. Track identity rule

- A track is keyed by (log_dir = session, camera = clip name, track_id). Track ids are per clip; a track never spans clips.
- A track has at most one identity: the identity column of its labels.csv row (empty status). Tracks with status not_student or unsure have no identity.
- Unlabelled tracks (not in labels.csv) have no identity.
- Every face of a track inherits the track identity. Faces are never the unit of labelling.

## 7. Who is present, absent, non-enrolled

Defined per test session S of class c, from the locked labels only:

- Enrolled: an identity with at least one vector in the final (cleaned) gallery of c.
- Present in S: an enrolled identity with at least one labelled track (empty status) in a clip of S. This is presence in camera view, not roll-call presence (R2.5; there is no independent roster for X/Y/Z). The paper says so.
- Absent in S: an enrolled identity with no labelled track in S. These students may in fact be in the room but unseen; they count as absent.
- Non-enrolled: an identity (or person) with a labelled track in S and no vector in the gallery (new IDs of section 5.4), plus not_student tracks and unlabelled tracks. Their faces must not produce a confirmation.
- Per camera (serial), "present on camera k" means at least one labelled track in a clip of S from camera k. Per-camera tables use this definition. Clips with no serial belong to the session level only.
- Truth file: one row per (session string, identity of the class roster of enrolled identities) with present = 1/0 (format of analysis/stats.py --truth). Built by scripts/make_confirmatory_inputs.py.

## 8. Correct and false confirmations (audit)

analysis/replay.py gives confirmations per identity. Which track caused a confirmation is found by the audit (analysis/audit_confirmations.py, input: the --dump_accepted table of replay, labels.csv, output: audit.csv for analysis/stats.py --audit).

- A confirmation of identity i in session S under rule R (and under the exact variant: tau, delta, rho, top_k, n_min, min_gap, d_min, hits, sample_interval, fad_prototypes, preset, class, gallery; the audit rows carry these columns and analysis.stats matches on them, so one variant's wrong set is never applied to another) is traced to the accepted faces of label i that count toward it. Only accepted faces are traced; labels carried along a track (B3) are not faces and are not counted.
  - B0, B1, B2: the first accepted face.
  - B3, B4: all accepted faces of label i up to the confirmation time.
  - FAD: only the `hits` accepted faces of the one (camera, track_id) whose count of label i reached `hits` at the confirmation time; accepted faces of i on other tracks or cameras are not traced.
  - An identity with accepted faces but no confirmation under the rule is not a confirmation and is not audited.
- Each traced face takes the class of its track: correct (track labelled i), wrong (track labelled another identity, or not_student), unresolved (unsure, no identity, or unlabelled). The verdict of the confirmation is the class with the most traced faces (plurality, so "at least half" is the rule only when one class has half or more); ties go to the worse class (order wrong, unresolved, correct). This is what analysis/audit_confirmations.py does.
- Strict reading (the primary one): unresolved counts as wrong. The number of unresolved confirmations is always printed next to the result, so the reader can see the range.
- Wrong-identity confirmation of a present student is an error in identity-correct recall (R1.7) and is reported as such.
- The audit uses only locked labels. A later look at the crops behind a confirmation is an adjudication (section 12.3), reported separately.

## 9. Gallery construction

One gallery per class, built from the enroll session only. No frame of a test session, of another class or of class_1 enters it.

Content: every face of every labelled track of the enroll session (empty status, non-empty identity), from all cameras including UNIDENTIFIED clips. Face filter, the same as the good-track filter: aligned = 1, box width >= 40 px, norm > 20. Embeddings are the log embeddings of buffalo_l (same pipeline as the queries). Pseudo-paths are <identity>/<camera>__<track_id>__<row:06d>, so the sorted order is by identity, clip, track and row (the order that step 1 of the cleaning uses).

Cleaning: scripts/clean_gallery.py with the current defaults, never changed for the test: dup_thr 0.8, outlier_thr 0.2, max_per_id 1000, mislabel_abs 0.3, mislabel_pct 2.0 (steps: dedup, outlier, cap by farthest-point sampling, mislabel by medoid). No randomness.

Commands, for class X (Y and Z the same with the class letter and enroll session changed):

    # 1. scripts/build_track_gallery.py: faces of the labelled enroll tracks -> embeddings + list
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/build_track_gallery.py --class X --labels downloads/labels/X/labels.csv --logs downloads/logs --enroll_session 2025-07-10_morning --index downloads/logs/index.csv --out_dir downloads/confirmatory/X/gallery_src
    # 2. cleaning (exists)
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/clean_gallery.py --gallery_dir downloads/confirmatory/X/gallery_src --embeddings downloads/confirmatory/X/gallery_src/embeddings.npy --list downloads/confirmatory/X/gallery_src/list.txt --out_dir downloads/confirmatory/X/gallery_full --version v1 --dup_thr 0.8 --outlier_thr 0.2 --max_per_id 1000 --mislabel_abs 0.3 --mislabel_pct 2.0
    # 3. kept rows of manifest_v1.csv -> FAISS inner-product index (analysis.replay.Gallery.from_arrays) + labels.pkl
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/build_track_gallery.py --class X --from_manifest downloads/confirmatory/X/gallery_full/manifest_v1.csv --out_dir downloads/confirmatory/X/gallery_full

Outputs: downloads/confirmatory/X/gallery_full/index.faiss and labels.pkl. Step counts and per-identity counts (step_counts_v1.csv, step_counts_per_id_v1.csv) are kept and reported (vectors per enrolled student).

The gallery is built after the labels-locked tag and before the first replay. It is not rebuilt after seeing results, whatever the result.

## 10. Decision rule and presets

Primary: preset paper_b2 of config/settings.py PRESETS: rule B2, tau 0.62, delta 0.20, rho 0.8, top_k 200, with the online defaults n_min 1 and min_gap 0 (confirm on the first accepted face). No recalibration, no grid on X/Y/Z for any reported primary or secondary number.

Secondary, all from config/settings.py PRESETS with their own frozen parameters:

| Preset | Rule | tau | delta | rho | K | Other |
|---|---|---|---|---|---|---|
| paper_b0 | B0 | 0.74 | 0 | 0 | 200 | |
| paper_b1 | B1 | 0.70 | 0.16 | 0 | 200 | |
| paper_b2 | B2 | 0.62 | 0.20 | 0.8 | 200 | primary |
| paper_b3 | B3 | 0.62 | 0.20 | 0.8 | 200 | d_min 1.0 s |
| paper_b4 | B4 | 0.62 | 0.20 | 0.8 | 200 | n_min 1, min_gap 0 (equals B2 by construction; reported as a check) |

Confirmation is per session over the union of cameras (log time + offset_sec), as in analysis/replay.py. Clip start times give offset_sec relative to the earliest clip of the session; time to confirm is seconds of video time from that start (clips are not contiguous, so it is a lower bound on lecture time). Decision code is not changed after the tag; the tag records the commit.

Exploratory only (never primary): recalibration on the second session of X (grid of the paper: tau 0.30-0.80, delta 0-0.20 step 0.02, rho 0-1.0 step 0.2, d_min 1-..., objective of the paper: no false attendance in the calibration checks, then highest recall, then shortest median time). Reported only as exploratory.

## 11. Replay commands

Inputs are built by scripts/make_confirmatory_inputs.py from labels.csv, index.csv and the section 2 table: mapping.csv (log_dir, camera, session, offset_sec; each clip appears once under the session string "<class>|<session>" and once under "<class>|<session>|<serial>" so that replay writes an ALL row per camera), truth.csv (session, identity, present, cluster), and the camera table (seen/unseen, section 13).

Per class and per preset (example X, B2; presets paper_b0..paper_b4 the same):

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.replay --mapping downloads/confirmatory/X/mapping.csv --index downloads/confirmatory/X/gallery_full/index.faiss --labels downloads/confirmatory/X/gallery_full/labels.pkl --preset paper_b2 --dump_accepted downloads/confirmatory/X/accepted_b2_full.csv --out downloads/confirmatory/X/replay_b2_full.csv

All classes, presets and galleries are run by scripts/run_confirmatory.py (it only calls the commands of this document and concatenates the replay CSVs with extra columns class and gallery).

Statistics:

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.stats --replay downloads/confirmatory/replay_all.csv --truth downloads/confirmatory/truth_all.csv --audit downloads/confirmatory/audit_all.csv --rule B2:rule=B2,gallery=full --rule B0:rule=B0,gallery=full --rule B1:rule=B1,gallery=full --rule B3:rule=B3,gallery=full --rule B4:rule=B4,gallery=full --n_boot 10000 --seed 20260101 --cluster_by identity --out_dir downloads/confirmatory/stats_pooled

(The first --rule is the reference of the paired differences.) The per class x session tables are the same call on the rows of one (class, session) (done by run_confirmatory.py, which slices replay, truth and audit by the session column).

Resampling unit: the student (class letter + identity, e.g. X07; a student appears in all sessions of his or her class), not the session, track, face or frame. analysis/stats.py currently resamples whole sessions (cluster = session by default). The analysis is run with --cluster_by identity of analysis/stats.py. Draws: 10000, 95% percentile interval, seed 20260101, fixed in this document. The Clopper-Pearson columns are never reported as evidence.

## 12. Endpoints

### 12.1 Primary (per class x session, and pooled over all test sessions)

- P1: identity-correct recall = correctly confirmed present students / present students (analysis/stats.py recall_id; a present student confirmed by someone else's track counts as a miss; unresolved counts as a miss).
- P2: false attendance count = confirmed identities that are not present (known-absent enrolled students) + wrong-identity confirmations of present students (stats fp_id). Reported as a count with the breakdown known_absent / wrong_identity / unresolved (zero_event_report), and, when the count is 0, the cluster-level upper bound of stats.py (with the number of students at risk, not the number of faces).

Both at the B2 point, all cameras of the session together (union). Primary unit of the paper statement: pooled estimate with the student-cluster interval; the per class x session numbers are descriptive.

### 12.2 Secondary

- Roster completion (recall_roster, precision_roster, f1_roster) and identity-correct precision and F1.
- Time to confirm: median and coverage curve (stats ttc, coverage.png), paired between rules on students correct under both.
- Non-enrolled probes: share of non-enrolled people (tracks with non-enrolled identity, not_student) that cause at least one accepted face and at least one confirmation (TODO analysis/probes.py).
- Per-face TPIR, Wrong, FRIR, FPIR on labelled tracks, as paper Table 5 (same TODO script; faces pooled only for description, intervals by student).
- B0, B1, B3, B4 against B2: paired differences (stats diffs), same students and draws.
- Per camera (serial) tables with the per-camera truth.
- Gallery: vectors per student before/after each cleaning step.
- Unresolved count per rule.

### 12.3 Adjudication (reported separately)

After the numbers of 12.1 are written to disk, the user may look at the crops behind each false confirmation and mark it genuine error, label gap or unclear. This is not blind and not independent. It is reported as a second line next to the strict numbers and never replaces them.

## 13. Same camera vs unseen camera, leave-camera-out (R2.6)

Definitions, per test clip of serial k in session S of class c:

- Seen camera: the enroll session of c has at least one labelled track on serial k (so k contributes to the gallery). Same physical camera, a different day. It is not known whether the camera was moved between days (open question Q5).
- Unseen camera: serial k has no labelled track in the enroll session of c (per section 2 today: X on 2025-07-15_morning F90136073; X on 2025-07-17_morning F90136126 and F90136076; Y and Z have none, all their serials are seen). Clips with no serial are excluded from this split.

Primary comparison of this design: P1 and P2 per seen/unseen group (descriptive; the groups have different cameras, so the contrast is confounded with pose, lighting and distance).

Controlled version, leave-camera-out: for each seen camera k of a test session, the replay on the clips of k is run twice, against the full gallery and against the gallery rebuilt without the enroll tracks of k (same cleaning commands, version v1, out_dir gallery_lco_<serial>; build_track_gallery.py --exclude_serial). Students whose enroll tracks were all on k are removed from that run's roster and truth (listed). The paired difference (full minus leave-out) on the same test clips and students isolates the effect of having the camera in the gallery from session, lighting and student mix. Truth files: one per gallery (the present set depends on who is enrolled in it).

Replay commands as in section 11, with --mapping restricted to the clips of serial k and --index/--labels of the leave-out gallery; stats with --rule B2:rule=B2,gallery=full and --rule B2_lco:rule=B2,gallery=lco_<serial> pooled over serials (stats diffs).

## 14. Baselines (R2.4)

Same clips, same gallery source (labelled enroll tracks, same cleaning), same truth and audit, same endpoints and statistics. Their thresholds are not tuned on X/Y/Z. scripts/run_confirmatory.py --emb_root refuses to run unless the thresholds are given explicitly (--tau --delta --rho, or docs/baseline_thresholds.md) and a separate --out_root is given: embedder A thresholds are never reused for another embedder, and only B0, B2 and FAD run (FAD with the B0 tau).

- Top-1 cosine: the B0 preset (tau 0.74), embedder A. No separate run.
- QCFace embedding: embedder Q (models/embedders/QCFace_ir100). Re-embed the faces of the X/Y/Z logs with scripts/reembed.py (detector and tracks unchanged: same boxes, same alignment as the logs) and the gallery tracks with the same embedder, clean with the same defaults, then run B0 and B2 structures. Preprocessing follows the QCFace check in progress (agent S18; to be copied here before the tag, Q4). Thresholds tau, delta, rho are those chosen on the class_1 pilot calibration clip with the objective of the paper (no false attendance in the calibration checks, then highest recall, then shortest median time) and the paper grid, with K 200. They are written in docs/baseline_thresholds.md (TODO) before the tag.
- Fadhilla et al. track confirmation: implemented in analysis/replay.py (agent S17, in progress, rule name to be fixed before the tag), with its parameters taken from the original paper without tuning, on embedder A. If the original has no number for a parameter it is calibrated on the pilot with the same objective as above (written in docs/baseline_thresholds.md). Secondary run with embedder I (Son et al. ArcFace, models/embedders/I_son_arcface_r100_ms1mv2).

Commands (QCFace):

    .venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder Q --device cpu --sessions <X/Y/Z sessions>
    then section 9 with an extra --emb_root downloads/logs_emb/QCFace_ir100 (option --emb_root of build_track_gallery.py) and section 11 with --logs of that root (preset replaced by the frozen baseline thresholds from docs/baseline_thresholds.md via --tau --delta --rho --top_k 200).

## 15. Order of work, locks, deviations

1. Extraction queue ends. Recurrence check (section 3). Edit sections 2 and 3 and analysis/track_cluster.py CLASSES.
2. All TODO code in this document is written, tested on synthetic fixtures and on the class_1 pilot logs only, and committed. Dry runs on X/Y/Z logs are limited to clustering, quality statistics and the recurrence check (none uses a gallery).
3. Commit this document. Tag `confirmatory-protocol-v1`.
4. Labelling, then labels lock tag `confirmatory-labels-locked` (section 5.6). If the user finishes labelling before step 3, steps 3 and 6 can be done in one commit, but no replay before both tags.
5. Record sha1 of logs, index.csv, labels, galleries in docs/confirmatory_locks.sha1 (command: sha1sum $(find downloads/logs/<sessions> downloads/labels/X downloads/labels/Y downloads/labels/Z -type f -name '*.csv' -o -name '*.npy' -o -name '*.json' | sort) > docs/confirmatory_locks.sha1, plus the gallery files after step 6). Hashes are not biometric data and may be committed; the files stay under downloads/.
6. Build galleries (section 9), run replay and statistics (sections 11, 13, 14) once, with the frozen code. Tag `confirmatory-results-v1`.
7. Deviations: a bug found after the tag is fixed in a new commit, the full run is repeated, and both runs, the diff and the reason are listed in a "Deviations" section appended to this document and in the paper. No change motivated by a result is allowed. Anything not written here is exploratory and labelled so in the paper.

## 16. What is exploratory

- The 15/07 evening class_1 pilot and its reconstructed gallery (gallery_src07).
- Recalibration of the operating point on X's second session and any grid on X/Y/Z.
- K sensitivity, other embedders (A-I), B3/B4 settings other than the presets, alignment and quality filters other than the defaults.
- Adjudicated numbers (12.3), per-quality-bin analyses, cluster threshold sensitivity.
- Any session that joined a class after the freeze tag.

## 17. Tables and figures, and what produces them

| Output | Content | Produced by |
|---|---|---|
| T1 design | sessions, clips, minutes, cameras, tracks, labelled tracks, students enrolled / present / absent / non-enrolled | scripts/make_confirmatory_inputs.py summary.csv |
| T2 primary | P1, P2 per class x session + pooled, B2, student-cluster CI | analysis.stats metrics.csv, zero_events.csv (run_confirmatory.py slices by session) |
| T3 rules | B0..B4 pooled, paired differences vs B2 | analysis.stats metrics.csv, diffs.csv |
| T4 camera | seen vs unseen camera; per camera | analysis.stats on per-camera session strings; camera table |
| T5 leave-camera-out | full vs leave-out gallery, paired | analysis.stats diffs.csv (gallery column) |
| T6 baselines | B2, B0 (top-1), QCFace, Fadhilla | analysis.stats on the concatenated replay |
| T7 secondary | roster completion, time to confirm, probes, per-face rates | analysis.stats ttc.csv, coverage.csv; analysis/probes.py (TODO) |
| T8 audit | correct / wrong / unresolved confirmations | analysis/audit_confirmations.py |
| Fig coverage | share of present students correctly confirmed by time | analysis.stats coverage.png |
| T9 gallery | vectors per step and per student | scripts/clean_gallery.py step_counts_*.csv |

Everything is run by scripts/run_confirmatory.py, which prints each command it runs and writes the git commit and tags it ran under to downloads/confirmatory/run_info.json.

## 18. Open questions (not settled by this draft)

- Q1: raw counts of absent/present students per session are unknown until labelling ends. If a class has fewer than about 8 enrolled students, the intervals will be too wide to say much. Decide then what to report; do not drop a class.
- Q2: DECIDED (user, 2026-12-15): test-session tracks with >= 5 faces are clustered and labelled; the enroll session keeps 10.
- Q3: the second embedder for the label cross-check (E AdaFace proposed; H SFace or G FaceNet are alternatives). DECISIONS.md says only "one non-ArcFace model".
- Q4: QCFace preprocessing (S18 result) and the Fadhilla parameters (S17) are not in this draft.
- Q5: whether cameras were moved between days. "Same camera" then means same serial, not same pose. A look at two preview frames per serial and day could settle it; not done.
- Q6: the recurrence assignment thresholds 0.60 / 0.30 in section 3 are my proposal, not a decision of the user.
- Q7: baseline thresholds are calibrated on the class_1 pilot clip, which is another class, another embedder-gallery and another room setup. Alternative: calibrate baselines on X's second session (it would then be exploratory for X). Decision needed from the user.
- Q8: there is no independent roster for X/Y/Z, so attendance means presence in camera view (R2.5). If the user has a real roll for these classes, add a roster-level endpoint before the tag.
- Q9: the 7 UNIDENTIFIED clips of X's enroll session have no camera serial, so they cannot be assigned seen/unseen and leave-camera-out cannot exclude them. They stay in the gallery in all variants.
- Q10: the stats.py extension (student clusters) and the per-student bootstrap with students who recur across test sessions assume that students are independent of each other within a class; friends sitting together and the same seat across sessions are not modelled.
