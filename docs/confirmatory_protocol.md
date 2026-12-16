# Confirmatory protocol: cross-session test on classes X, Y, Z

Status: DRAFT. To be frozen with the git tag `confirmatory-protocol-v1` before any X/Y/Z replay result is computed. After the tag, any change is a deviation (section 15), never an edit of the earlier text.

PENDING USER APPROVAL: two choices in this draft are provisional and not yet approved by the user: (a) the gallery pose gate (section 9) and (b) the primary rule B4 with n_min 3 (section 10). Section 1a says how they were chosen. If the user decides otherwise, sections 1, 1a, 9, 10, 11, 12, 13, 14 and 17 are edited before the tag and nothing else changes. There is no tag yet.

Source of the decisions: DECISIONS.md, "Paper strategy" (2026-12-15). Review points answered: R1.1, R2.1 (new frozen evaluation), R2.2 (clustered statistics), R2.4 (baselines), R2.5 (what "present" means), R2.6 (same camera vs unseen camera), R1.10 (label bias), R1.7 (two outcomes).

All numbers below are written down before any result exists. If something is not written here, it is decided by the rule in section 15, not by looking at results.

## 1. Question and claim

Question: does the primary rule (PENDING USER APPROVAL: B4 with tau 0.62, delta 0.20, rho 0.8, K 200, n_min 3, min_gap 0, preset conf_b4_n3) on a pose-gated gallery (PENDING USER APPROVAL, section 9) take attendance correctly in a later session of the same class, with a gallery built from a first session only and no recalibration? The paper rule B2 (the same tau, delta, rho, K, confirming on the first accepted face) and the Fadhilla et al. rule with hits 3 are reported next to it in every table; B0, B1, B3 and B4 with n_min 1 are secondary, as are the two normalised-vote variants of section 10 (conf_b4_n3_vn, conf_b2_vn).

The test is descriptive. There is no pass/fail threshold and no hypothesis test. Every number in sections 11 and 12 is reported, including bad ones.

The 15/07 evening session (class_1, the paper) is the pilot. It is exploratory and is not part of this test.

## 1a. How the primary rule and the gate were chosen (PENDING USER APPROVAL)

Plain statement, to be repeated in the paper. Both choices were made after seeing results on class_1, not before:

- The class_1 pilot (15/07 evening, 51 present students over the calibration clip and T07, T06, T02) and
- the class_1-gallery negatives: the class_1 gallery replayed against 12 other sessions (3,446,672 faces) in which no class_1 student should be confirmed. These 12 sessions include the X, Y and Z sessions of section 2 (10/07 morning and afternoon, 11/07 afternoon, 15/07 morning, 16/07 afternoon, 17/07 morning and afternoon), used there only as non-matching probes against the class_1 gallery.

No result of an X, Y or Z session against an X, Y or Z gallery has been computed, and none is computed before both tags (section 15). The X/Y/Z labels do not exist yet.

What was seen (downloads/results/gallery_gate/README.md; false attendance = identities confirmed in the 12 negative sessions; ungated gallery -> gated gallery, same crops):

| Rule | false attendances, 12 negatives, ungated | gated | pilot: confirmed / identity-correct / missed, 51 present, gated |
|---|---|---|---|
| B0 | 81 | 0 | 38 / 27 / 13 |
| B1 | 29 | 0 | 46 / 36 / 6 |
| B2 (paper rule) | 6 | 11 | 49 / 36 / 3 |
| B4 n_min 3, gap 0 | 1 | 1 | 49 / 36 / 3 |
| FAD hits 3 | 20 | 0 | 41 / 36 / 10 |

Reasoning, as it happened: the gate removes the hub crops (tops of heads, covered faces) that made B0, B1 and FAD confirm strangers (81, 29, 20 false attendances to 0). It does not help B2: with the gate B2 gets worse (6 to 11), because freed gallery slots let a few other crops of one identity become a new hub, and a single accepted face is enough for B2 to confirm. Asking for three accepted faces (B4 n_min 3) kept the pilot result of B2 and had 1 false attendance in both galleries, but not the same one. Without the gate the single case is ID 34 on 11/07 morning, who the user says really is there, so 0 real errors; with the gate the single case is a real error. The gate also decides 17/07 evening: without it B4 n_min 3 falsely confirms ID 30 (only IDs 18 and 33 attend), with it no false ID. So the gate helps B0, B1, FAD and 17/07 evening, and for B4 n_min 3 on the 12 negatives it is neutral to slightly worse (0 against 1 real error). These are single cases and not significant. So the gate and n_min 3 were picked as the pair that does well on this data. That makes the pair tuned to class_1 data and to the other classes' faces as strangers; the X/Y/Z test is confirmatory for these two choices only in the sense that no X/Y/Z own-gallery result was seen. The gate values (score 0.30, |yaw| 1.0, height 0.45 to 2.5) were fixed from crop montages before any replay, with a loose and a strict variant fixed at the same time; all three were replayed and the middle one was the one named "main" beforehand. The counts are single digits and are not significant.

Alternatives that stay reported (not primary): B2 on the gated gallery, B2 on the ungated gallery (sensitivity run, section 16), FAD hits 3, B0, B1, B3.

## 2. Classes, sessions and roles

Classes were found by track recurrence (good tracks, cosine > 0.55; 71-92% recurrence for X, Y, Z; class_1 recurs nowhere: at most 0.34 with any session, see section 3). Session names are the log directories under downloads/logs/.

| Class | Enroll session (gallery only) | Test sessions |
|---|---|---|
| X | 2025-07-10_morning | 2025-07-15_morning, 2025-07-17_morning |
| Y | 2025-07-10_afternoon | 2025-07-17_afternoon |
| Z | 2025-07-11_afternoon | 2025-07-16_afternoon |

Rules:

- An enroll session is never scored. A test session is never used for the gallery, for thresholds or for any choice.
- Extra sessions: 2025-07-17_evening, 2025-07-18_morning, 2025-07-25_morning. The recurrence check (section 3) is done and assigned none of them to a class, so they are not used in the confirmatory test. The list above is fixed (changes only before the tag).
- Roll-call clips (index.csv roll_call = true, "_diem_danh") are not used, neither for enrolling nor for testing (DECISIONS.md, Data).
- All other clips of a session are used, from all cameras, including clips that decode only partly (the log is whatever the extraction wrote) and clips whose serial index.csv does not know (UNIDENTIFIED; none remain in the X, Y and Z sessions of the table below once docs/camera_overrides.csv is applied). Clips with a missing .csv/.npy/.json are listed in the lock file and skipped.
- Camera inventory (index.csv plus docs/camera_overrides.csv, 2026-12-16). Serials F90136076 = CAM_02, F90136126 = CAM_03, F90136119 = CAM_06, FY3407255 = CAM_07, FK4135332 = CAM_05, F90136073 = unnamed. The 7 clips of the X enroll session that index.csv lists as UNIDENTIFIED got their serial from the frames (on-screen label where visible, otherwise the view and the timestamp format; one line per clip with the basis in docs/camera_overrides.csv, a tracked file; scripts/build_track_gallery.py clip_table applies it on top of index.csv, which is not rewritten, and the leave-camera-out exclusion, make_confirmatory_inputs.py and run_confirmatory.py all go through it). Result: the X enroll session has clips from all six cameras. No unidentified clips remain in the X, Y and Z sessions of this table.

| Session | Clips | Camera serials (clips) |
|---|---|---|
| X 2025-07-10_morning (enroll) | 10 | F90136076 2, FY3407255 2, FK4135332 2, F90136119 2, F90136073 1, F90136126 1 (7 of these from camera_overrides.csv) |
| X 2025-07-15_morning | 4 | FY3407255, F90136119, FK4135332, F90136073 (1 each) |
| X 2025-07-17_morning | 5 | FY3407255, F90136119, FK4135332, F90136126, F90136076 (1 each) |
| Y 2025-07-10_afternoon (enroll) | 10 | FY3407255 2, FK4135332 2, F90136073 2, F90136076 2, F90136126 1, F90136119 1 |
| Y 2025-07-17_afternoon | 21 | FY3407255 5, F90136076 4, F90136119 3, FK4135332 3, F90136073 3, F90136126 3 |
| Z 2025-07-11_afternoon (enroll) | 13 | F90136073 4, F90136119 3, FY3407255 2, FK4135332 2, F90136126 1, F90136076 1 |
| Z 2025-07-16_afternoon | 16 | FK4135332 4, F90136119 3, F90136073 3, FY3407255 2, F90136076 2, F90136126 2 |

Table 1 of the paper reports the final counts (clips, minutes, faces, tracks, labelled tracks, students) from the frozen inputs (section 15).

## 3. Recurrence check for the extra sessions

DONE (output downloads/results/recurrence/recurrence_assignment.csv and recurrence_matrix.csv; code analysis/recurrence.py). Result: the four test sessions of section 2 recur with their class (15/07 morning 0.84 with X, 17/07 morning 0.92 with X, 17/07 afternoon 0.79 with Y, 16/07 afternoon 0.92 with Z; every other class at most 0.30). None of the extra sessions joins a class: 17/07 evening 0.34 (class_1; the user says only IDs 18 and 33 attend it), 18/07 morning 0.33 (Z), 25/07 morning 0.28 (class_1), all below 0.60. No session joins, so section 2 is unchanged. The command that was run:

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.recurrence --logs downloads/logs --sessions 2025-07-17_evening 2025-07-18_morning 2025-07-25_morning --classes X Y Z class_1 --min_cos 0.55

Definitions (as run): a good track is one of analysis/track_cluster.py good_tracks (aligned, box width >= 40 px, norm > 20, >= 10 faces). Recurrence of session S with class c = share of S's good tracks whose best cosine (track mean embedding) to a good track of c's enroll session is > 0.55.

Assignment rule (fixed here): S joins class c if recurrence(S, c) >= 0.60 and recurrence(S, c') <= 0.30 for every other class c' (class_1 included). The rule is fixed as written. Reason for 0.30, corrected: it was set from the first partial look (maximum 27%); the full-log values (section 3) go up to 0.34 for non-matching pairs (17/07 evening with class_1, where the user confirms IDs 18 and 33 attend; 18/07 morning 0.33 with Z; 25/07 morning 0.28 with class_1), so 0.30 is not a clean separator for those sessions, and none of them is assigned to a class. Otherwise S is not assigned. The result table is kept in downloads/results/recurrence/ (counts only).

## 4. Data fixed before the test

- Logs: downloads/logs/<session>/<clip>.csv/.npy/.json written by extract.py (detector, aligner, buffalo_l ArcFace "A", frame_skip_recognition and det_conf as stored in each .json). Faces without 5 landmarks (aligned = 0) are dropped in replay, as in the paper (no --keep_unaligned).
- The sha1 of every log file, of index.csv, of docs/camera_overrides.csv, of labels.csv and of each gallery file is recorded in docs/confirmatory_locks.sha1 (section 15). The git commit of extract.py/core at extraction time is recorded in the same file.
- Computation is on CPU only (CUDA_VISIBLE_DEVICES=).
- The source videos named in index.csv (video_path) are read for the gate landmarks; their sha1 is recorded with the logs.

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

Content: every face of every labelled track of the enroll session (empty status, non-empty identity), from all cameras including UNIDENTIFIED clips. Face filter, the same as the good-track filter: aligned = 1, box width >= 40 px, norm > 20. Pose gate (PENDING USER APPROVAL, section 1a): after that filter, a face enters the cleaning only if SCRFD finds landmarks in its source video frame with score >= 0.30, |yaw| <= 1.0 and 0.45 <= height <= 2.5 (scripts/face_pose.py: yaw = nose offset along the eye axis / eye distance; height = eye-to-mouth distance / eye distance; GATE_MAIN). It is step 0 of scripts/clean_gallery.py (--pose_csv), applied to gallery faces only, never to probe faces. The enroll tracks have no crop images, so build_track_gallery.py --landmarks runs the repo aligner's SCRFD on the source frame exactly as extract.py does (core.aligner crop_with_margin around the logged box, margin 0.3, max_num 1) and writes landmarks.csv; leave-camera-out galleries reuse that table.

What the gate still removes after aligned = 1 (class_1, 15/07 evening, measured 2026-12-16 on three gallery clips, 3000 random faces each that pass the filter; downloads/results/gallery_gate_frames/): 827 of 9000 (9.2%; 4.6, 9.2 and 13.8% per clip; 20.5% on one test clip, CAM_02). Only 4 of the 827 are missing landmarks; 823 fail on geometry (|yaw| > 1: 415, height > 2.5: 778, height < 0.45: 35, overlapping). Recomputed detection agrees with the logs: of 14,330 sampled aligned = 1 faces, 11 (0.08%) had no landmarks now; of 1,150 aligned = 0 faces, 10 (0.9%) found some now (CPU against GPU numerics). So the landmark-failure part of the gate, which was what separated the hub crops in the crop-based class_1 gallery (14% of its crops had no landmarks in the tight crops), is already implied by aligned = 1 for a track gallery. What is left is a geometry-only gate that removes about 9% (4.6 to 13.8% on the gallery clips), whose effect on hubs and on recognition was not tested: the class_1 gate results of section 1a were obtained with crop-based landmarks, not with this variant. Recommendation to the user: the simplest honest option is no gate (aligned = 1 is the gate), primary rule B4 n_min 3 unchanged (it had 1 false attendance without the gate against 6 for B2). The gate stays in this draft only because the user's provisional choice was to include it; run_confirmatory.py runs it by default and --no_pose_gate (own --out_root) gives the other variant. Embeddings are the log embeddings of buffalo_l (same pipeline as the queries). Pseudo-paths are <identity>/<camera>__<track_id>__<row:06d>, so the sorted order is by identity, clip, track and row (the order that step 1 of the cleaning uses).

Cleaning: scripts/clean_gallery.py with the current defaults, never changed for the test: dup_thr 0.8, outlier_thr 0.2, max_per_id 1000, mislabel_abs 0.3, mislabel_pct 2.0 (steps: dedup, outlier, cap by farthest-point sampling, mislabel by medoid). No randomness.

Commands, for class X (Y and Z the same with the class letter and enroll session changed):

    # 1. scripts/build_track_gallery.py: faces of the labelled enroll tracks -> embeddings + list (+ landmarks.csv for the gate)
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/build_track_gallery.py --landmarks --class X --labels downloads/labels/X/labels.csv --logs downloads/logs --enroll_session 2025-07-10_morning --index downloads/logs/index.csv --out_dir downloads/confirmatory/X/gallery_src
    # 2. cleaning (exists)
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/clean_gallery.py --gallery_dir downloads/confirmatory/X/gallery_src --embeddings downloads/confirmatory/X/gallery_src/embeddings.npy --list downloads/confirmatory/X/gallery_src/list.txt --out_dir downloads/confirmatory/X/gallery_full --version v1 --dup_thr 0.8 --outlier_thr 0.2 --max_per_id 1000 --mislabel_abs 0.3 --mislabel_pct 2.0 --pose_csv downloads/confirmatory/X/gallery_src/landmarks.csv --pose_min_score 0.3 --pose_max_yaw 1 --pose_min_height 0.45 --pose_max_height 2.5
    # 3. kept rows of manifest_v1.csv -> FAISS inner-product index (analysis.replay.Gallery.from_arrays) + labels.pkl
    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/build_track_gallery.py --class X --from_manifest downloads/confirmatory/X/gallery_full/manifest_v1.csv --out_dir downloads/confirmatory/X/gallery_full

Outputs: downloads/confirmatory/X/gallery_full/index.faiss and labels.pkl. Step counts and per-identity counts (step_counts_v1.csv, step_counts_per_id_v1.csv) are kept and reported (vectors per enrolled student).

The gallery is built after the labels-locked tag and before the first replay. It is not rebuilt after seeing results, whatever the result.

Known property, the 160-vector floor (Opus review of 6379dd6, finding 1; stated here, nothing in the rules is changed for it): the face-level decision of B2, B3 and B4 asks that at least rho = 0.8 of the K = 200 nearest gallery vectors carry the candidate's label. A student with fewer than rho x K = 160 vectors in the final gallery can therefore never pass the vote, however good the faces are, so B2, B3, B4 and the primary rule can never confirm him or her (B0, B1 and FAD do not use the vote). Galleries with few vectors per student exist when a student has few usable enroll faces or loses them to the cleaning. run_confirmatory.py writes floor_table.csv (class, gallery, identity, vectors, floor, rho, top_k) with every enrolled student below rho x K vectors, for the full gallery and each leave-camera-out gallery (and, in a baseline run, for the baseline's own rho and K). The table is reported next to Table 1; students in it are expected misses of the vote rules, a limit of the design and not of the faces. Whether the floor should change is studied elsewhere (exploratory, pilot only); the primary rule is not changed for it. A pre-declared secondary run with the vote normalised by the candidate's vector count (section 10, presets conf_b4_n3_vn and conf_b2_vn) shows what the students in floor_table.csv would have done without the floor.

## 10. Decision rule and presets

Primary (PENDING USER APPROVAL, section 1a): preset conf_b4_n3 of config/settings.py PRESETS: rule B4, tau 0.62, delta 0.20, rho 0.8, top_k 200, n_min 3, min_gap 0 (a student is confirmed by 3 accepted faces, no minimum gap between them; the B2 decision per face, so the face-level acceptance is the paper's). No recalibration, no grid on X/Y/Z for any reported primary or secondary number.

Reported next to the primary rule in every table (the "headline set", run_confirmatory.py --set primary): the paper rule B2 (preset paper_b2, confirm on the first accepted face) and the Fadhilla et al. rule with hits 3 and sample interval 5 s (section 14).

Secondary, all from config/settings.py PRESETS with their own frozen parameters:

| Preset | Rule | tau | delta | rho | K | Other |
|---|---|---|---|---|---|---|
| paper_b0 | B0 | 0.74 | 0 | 0 | 200 | |
| paper_b1 | B1 | 0.70 | 0.16 | 0 | 200 | |
| paper_b2 | B2 | 0.62 | 0.20 | 0.8 | 200 | the paper rule, reported next to the primary |
| paper_b3 | B3 | 0.62 | 0.20 | 0.8 | 200 | d_min 1.0 s |
| paper_b4 | B4 | 0.62 | 0.20 | 0.8 | 200 | n_min 1, min_gap 0 (equals B2 by construction; reported as a check) |
| conf_b4_n3 | B4 | 0.62 | 0.20 | 0.8 | 200 | n_min 3, min_gap 0: PRIMARY, pending user approval |
| conf_b4_n3_vn | B4 | 0.62 | 0.20 | 0.8 | 200 | n_min 3, min_gap 0, vote_norm candidate: pre-declared SECONDARY (below) |
| conf_b2_vn | B2 | 0.62 | 0.20 | 0.8 | 200 | vote_norm candidate: pre-declared SECONDARY (below) |

The face-level decision (tau, delta, rho, K) is the same in B2, paper_b4 and conf_b4_n3; only the number of accepted faces that confirm differs, so the three share the same accepted faces and the per-face rates of section 12.2 are identical for them. The Fadhilla rule (FAD) is run with hits 3 and 2, sample interval 5 s and 0 s, with and without prototypes; hits 3 / 5 s / no prototypes is the one next to the primary.

The 160-vector floor of section 9 applies to B2, B3, B4 and conf_b4_n3 (rho 0.8, K 200 are not changed). It does not apply to the two vote_norm variants below.

Pre-declared secondary: normalised vote (presets conf_b4_n3_vn and conf_b2_vn, replay column vote_norm = candidate). Declared here before the tag, as a sensitivity run of the floor of section 9; it is not tuned on X, Y or Z and its parameters are not chosen from any X/Y/Z number. The face-level decision is the same as in conf_b4_n3 / paper_b2 (tau 0.62, delta 0.20, K 200, rho 0.8, the same top-K neighbours, the same margin test); only the denominator of the vote changes: vote = count of the candidate among the K neighbours / min(K, number of gallery vectors of the candidate identity) (vote_norm k, the default and the rule of every other preset, is count / K). For a candidate with at least K = 200 vectors both are identical, so the two variants differ only on faces whose candidate has fewer than K vectors, and by construction a candidate with fewer than rho x K = 160 vectors is no longer unreachable. Implemented in core/decision.py decide(vote_norm, label_counts) and analysis/replay.py (offline only; the online recognizer refuses vote_norm other than k).
- Exposure (why it is declared): in the exploratory lane R2 (downloads/results/vote_floor/README.md, gallery sizes only, no recognition result on X, Y or Z), 52 of the 176 ArcFace clusters of X, Y and Z that also occur in a test session (30 percent; X 18 of 64, Y 17 of 53, Z 17 of 59) have fewer than 160 vectors after the cleaning (no pose gate in that count). This is an upper bound for people: clusters are not people, the cluster cut splits one person into several clusters, and many small clusters are fragments of a student who also has a large cluster. The count that is reported is the floor_table.csv of the actual galleries (section 9).
- Evidence so far (class_1 pilot, exploratory, 16 students, every student has at least 187 vectors): identical to the current rule (B2 49 confirmed, 48 present, 36 identity-correct, 1 not present, 3 missed; B4 n_min 3 the same with 1 false attendance in the 12 clean negative sessions); in a stress test that thinned the gallery of one student to 25 to 150 vectors it recovered 40 to 47 of 51 present student-sessions of that student where the current rule recovered none, and it added no false attendance in 106 scenarios. These numbers come from class_1 and from synthetic thinning, not from X, Y, Z.
- Known weak spot, not tested: a candidate with very few vectors (1 to 5) reaches vote 1.0 with a single neighbour, so the vote test is vacuous for such a student. No minimum gallery size was chosen or tuned; none is applied in this variant.
- Status and decision: reported as a SECONDARY run next to the primary, in its own rows (preset, vote_norm = candidate), never pooled or mixed with B4n3 / B2 (replay, accepted, audit, probes and statistics all carry the vote_norm column; analysis/stats.py takes a --rule spec without vote_norm as vote_norm = k). It may become the primary rule if the user decides so before the tag confirmatory-protocol-v1; after the tag it is not changed or promoted, whatever X, Y and Z show. Until then the primary stays conf_b4_n3 (vote_norm k).

Confirmation is per session over the union of cameras (log time + offset_sec), as in analysis/replay.py. Clip start times give offset_sec relative to the earliest clip of the session; time to confirm is seconds of video time from that start (clips are not contiguous, so it is a lower bound on lecture time). Decision code is not changed after the tag; the tag records the commit.

Exploratory only (never primary): the same rules on the ungated gallery (--no_pose_gate), and recalibration on the second session of X (grid of the paper: tau 0.30-0.80, delta 0-0.20 step 0.02, rho 0-1.0 step 0.2, d_min 1-..., objective of the paper: no false attendance in the calibration checks, then highest recall, then shortest median time). Reported only as exploratory.

## 11. Replay commands

Inputs are built by scripts/make_confirmatory_inputs.py from labels.csv, index.csv and the section 2 table: mapping.csv (log_dir, camera, session, offset_sec; each clip appears once under the session string "<class>|<session>" and once under "<class>|<session>|<serial>" so that replay writes an ALL row per camera), truth.csv (session, identity, present, cluster), and the camera table (seen/unseen, section 13).

Per class and per preset (example X, primary conf_b4_n3; presets paper_b0..paper_b4 the same):

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.replay --mapping downloads/confirmatory/X/mapping.csv --index downloads/confirmatory/X/gallery_full/index.faiss --labels downloads/confirmatory/X/gallery_full/labels.pkl --preset conf_b4_n3 --dump_accepted downloads/confirmatory/X/accepted_b4n3_full.csv --out downloads/confirmatory/X/replay_b4n3_full.csv

Guards (scripts/run_confirmatory.py, before anything is written; they stop honest mistakes, not a determined attacker). A class counts as X, Y or Z when its session names (directory part and trailing slashes ignored) are those of section 2, or its log folder under --logs or --emb_root resolves (symlinks included) to a real X/Y/Z session folder, or a clip .csv there has the sha1 of a real X/Y/Z log (so renaming sessions in --classes_json does not escape the guard). For such a class the runner refuses to start unless: the tags `confirmatory-protocol-v1` and `confirmatory-labels-locked` both exist and are ancestors of HEAD; all tracked files are committed; the sessions and their roles (first = enroll) equal analysis/track_cluster.py CLASSES exactly; and docs/confirmatory_locks.sha1 matches and lists every input actually read (each log file of the sessions, index.csv, docs/camera_overrides.csv, which must exist, and the labels.csv of each class). A baseline run (--emb_root) also needs docs/confirmatory_locks_baselines.sha1 to match and list every embedder file of those sessions, and --emb_root must not be the --logs folder. For a known embedder folder (QCFace_ir100, E_..., D_...) explicit command-line thresholds must equal docs/baseline_thresholds.md or the per-model file thresholds_<Q|E|D>.txt; the source is recorded in run_info.json (thresholds, thresholds_source). Synthetic worlds and class_1 (other sessions, other content) are not guarded. The output folder must be empty or new (existing results are never overwritten or mixed); --no_pose_gate and --emb_root need an --out_root other than downloads/confirmatory, compared after resolving the path. --tau, --delta, --rho, --top_k, --tau_b0 and --thresholds_file are refused without --emb_root. run_info.json records the commit, which of the two tags are ancestors of HEAD (by ancestry, not by pointing at HEAD), the sha1 of the lock file, the sha1 of each labels.csv, the embedder root, the reference root, the thresholds and their source, and the list of tracked files that differ from the tag `confirmatory-protocol-v1` (files_changed_since_protocol_tag; null when the tag does not exist). A baseline run copies pose_gate (and the commit as ref_commit) from the run_info.json of its reference run, stops if that file is missing, and stops if the labels_sha1 of the reference run differ from its own; the paired embedder comparison also stops when the truth (sessions, roster, present) of the two runs differs.

All classes, presets and galleries are run by scripts/run_confirmatory.py (it only calls the commands of this document and concatenates the replay CSVs with extra columns class and gallery). The preset conf_b4_n3 is run first and is the reference of the paired differences (rule name B4n3 in the tables; B4 is paper_b4 with n_min 1). `--set primary` runs only the headline set (conf_b4_n3, paper_b2, FAD hits 3 / 5 s); the default runs everything. Both sets also run the two secondary normalised-vote presets conf_b4_n3_vn and conf_b2_vn (section 10), as the last replays, so the order and the reference of everything else are unchanged; a baseline-embedder run (--emb_root) does not run them.

Statistics:

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.stats --replay downloads/confirmatory/replay_all.csv --truth downloads/confirmatory/truth_all.csv --audit downloads/confirmatory/audit_all.csv --rule B4n3:rule=B4,n_min=3,gallery=full --rule B2:rule=B2,gallery=full --rule B0:rule=B0,gallery=full --rule B1:rule=B1,gallery=full --rule B3:rule=B3,gallery=full --rule B4:rule=B4,n_min=1,gallery=full --rule FAD_h3_s5:rule=FAD,hits=3,sample_interval=5,fad_prototypes=0,gallery=full [more FAD variants] --rule B4n3vn:rule=B4,n_min=3,vote_norm=candidate,gallery=full --rule B2vn:rule=B2,vote_norm=candidate,gallery=full --n_boot 10000 --seed 20260101 --cluster_by identity --out_dir downloads/confirmatory/stats_pooled

(The first --rule is the reference of the paired differences.) The per class x session tables are the same call on the rows of one (class, session) (done by run_confirmatory.py, which slices replay, truth and audit by the session column).

Resampling unit: the student (class letter + identity, e.g. X07; a student appears in all sessions of his or her class), not the session, track, face or frame. analysis/stats.py resamples whole sessions by default; the analysis is run with --cluster_by identity (class-prefixed IDs, so classes cannot merge). Draws: 10000, 95% percentile interval, seed 20260101, fixed in this document. The Clopper-Pearson columns are never reported as evidence.

## 12. Endpoints

### 12.1 Primary (per class x session, and pooled over all test sessions)

- P1: identity-correct recall = correctly confirmed present students / present students (analysis/stats.py recall_id; a present student confirmed by someone else's track counts as a miss; unresolved counts as a miss).
- P2: false attendance count = confirmed identities that are not present (known-absent enrolled students) + wrong-identity confirmations of present students (stats fp_id). Reported as a count with the breakdown known_absent / wrong_identity / unresolved (zero_event_report), and, when the count is 0, the cluster-level upper bound of stats.py (with the number of students at risk, not the number of faces).

audit_summary.csv (analysis/audit_confirmations.py --truth) gives the counts per variant and per level, in three blocks (column block: per class and session; per class pooled over its sessions; pooled over classes, class ALL), never adding the session level and the per-camera level (a confirmation is counted once in each, so adding them would count it twice): confirmations, correct, wrong, unresolved, and the unresolved and wrong confirmations split by whether the confirmed student was present or absent in that session string (unresolved_present, unresolved_absent, wrong_present, wrong_absent). A present student whose confirmation is unresolved is the case of section 5 (the faces are on unlabelled tracks); an absent one is a known-absent false attendance that may be a correct recognition.

Both at the primary rule (conf_b4_n3, on the gated gallery; PENDING USER APPROVAL), all cameras of the session together (union). The same two endpoints are given for B2 and for FAD hits 3 next to them in the same table. Primary unit of the paper statement: pooled estimate with the student-cluster interval; the per class x session numbers are descriptive.

### 12.2 Secondary

- Roster completion (recall_roster, precision_roster, f1_roster) and identity-correct precision and F1.
- Time to confirm: median and coverage curve (stats ttc, coverage.png), paired between rules on students correct under both.
- Non-enrolled probes (analysis/probes.py, nonenrolled_probes.csv): unit = a non-enrolled identity (all its tracks) or one not_student track. share_accepted = units with at least one accepted face / units; share_confirmed = units with at least one face traced to a confirmation (traced as in section 8) / units. Interval: units resampled. Unsure and unlabelled tracks are not units.
- Per-face TPIR, Wrong, FRIR, FPIR on labelled tracks, as paper Table 5 (analysis/probes.py, face_rates.csv): faces = aligned faces of labelled test tracks; enrolled person = track of a gallery identity, non-enrolled = other identity or not_student. TPIR = accepted with the right identity / faces of enrolled people; Wrong = accepted with another identity / the same; FRIR = 1 - TPIR - Wrong; FPIR = accepted (any identity) / faces of non-enrolled people. Faces are pooled for the estimate only; intervals resample students (enrolled identities for TPIR, Wrong, FRIR; non-enrolled units for FPIR). Same seed and draws as section 11. For a FAD variant with a sample interval above 0 only the faces of the frames that variant samples (the same frames as analysis/replay.py sampled_mask) are the denominator (faces and units); with 0 s every face is. A variant that accepted no face at all stays in both tables with its zero rates. Each table has one block per variant and class and one block per variant pooled over the classes (class column ALL; students and units are class-prefixed, so they cannot merge).
- B2, B0, B1, B3, B4 (n_min 1) and FAD against the primary rule: paired differences (stats diffs, the first --rule is the reference), same students and draws.
- The normalised-vote variants B4n3vn and B2vn (section 10, rule specs with vote_norm=candidate) in the same tables, against the primary rule (paired differences), and their per-face rates and probes in analysis/probes.py (own variant rows).
- Per camera (serial) tables with the per-camera truth.
- Gallery: vectors per student before/after each cleaning step.
- Unresolved count per rule.

### 12.3 Adjudication (reported separately)

After the numbers of 12.1 are written to disk, the user may look at the crops behind each false confirmation and mark it genuine error, label gap or unclear. This is not blind and not independent. It is reported as a second line next to the strict numbers and never replaces them.

## 13. Same camera vs unseen camera, leave-camera-out (R2.6)

Definitions, per test clip of serial k in session S of class c:

- Seen camera: the enroll session of c has at least one labelled track on serial k (so k contributes to the gallery). Same physical camera, a different day. Frames of 10/07, 15/07 and 17/07 show the same camera positions with small view changes (checked 2026-12-16), so "same camera" means the same position on a different day (Q5, settled).
- Unseen camera: serial k has no labelled track in the enroll session of c. With docs/camera_overrides.csv (section 2) the X enroll session has clips from all six cameras, and so do the Y and Z enroll sessions, so no unseen group is expected in X, Y or Z; the code still computes seen from the locked labels (a serial whose enroll clips have no labelled track would be unseen) and the seen/unseen tables are reported only if such a group appears. Clips with no serial are excluded from this split.

Consequence for R2.6: there is no natural unseen-camera group, so the seen/unseen contrast is not evidence. Leave-camera-out (below), valid for X, Y and Z, is the only R2.6 evidence: it removes a camera from the gallery and replays that camera's test clips, with the same session, lighting and students in both runs.

Controlled version, leave-camera-out: for each seen camera k of a test session, the replay on the clips of k is run twice, against the full gallery and against the gallery rebuilt without the enroll tracks of k (same cleaning commands including the gate, version v1, out_dir gallery_lco_<serial>; build_track_gallery.py --exclude_serial). Students whose enroll tracks were all on k are removed from that run's roster and truth (listed). Which clips belong to camera k is decided with docs/camera_overrides.csv applied (section 2), so the 7 formerly unidentified X enroll clips are excluded with their camera. The paired difference (full minus leave-out) on the same test clips and students isolates the effect of having the camera in the gallery from session, lighting and student mix. Truth files: one per gallery (the present set depends on who is enrolled in it).

Replay commands as in section 11, with --mapping restricted to the clips of serial k and --index/--labels of the leave-out gallery, for the primary preset conf_b4_n3 and for paper_b2; stats with --rule B4n3:rule=B4,n_min=3,gallery=full, --rule B4n3_lco:rule=B4,n_min=3,gallery=lco, and the same two for B2, pooled over serials (stats diffs). The leave-out galleries are gated like the full one (the landmark table of the full source is reused: same faces, same values).

## 14. Baselines (R2.4)

Same clips, same gallery faces (the labelled enroll tracks, with embedder A's cleaning decisions: see below), same truth and audit, same endpoints and statistics. Their thresholds are not tuned on X/Y/Z. scripts/run_confirmatory.py --emb_root refuses to run unless the thresholds are given explicitly (--tau --delta --rho, or docs/baseline_thresholds.md) and a separate --out_root is given: embedder A thresholds are never reused for another embedder, and only B4n3 (conf_b4_n3 with the baseline tau, delta, rho and K; n_min stays 3), B0, B2 and FAD run. B2, B4 n_min 3 and FAD use the B2 point of the baseline embedder (FAD uses its tau: the frozen ArcFace FAD tau 0.62 is the B2 tau, decided for all embedders); B0 has its own tau (--tau_b0), never the B2 tau. The baseline gallery is not cleaned again with the baseline embedder: it reuses embedder A's kept-face manifest (manifest_v1.csv of the A run, given by --ref_root, alias --landmarks_root; for leave-camera-out the manifest of the same leave-out gallery). The faces are exactly A's kept faces (gate and cleaning included), only the vectors are the baseline embedder's (build_track_gallery.py --from_manifest --same_faces, which stops unless the manifest and the source list name the same faces). This is how docs/baseline_thresholds.md was calibrated (the baseline thresholds were chosen on the gated ArcFace gallery's kept crops), so a threshold is used on the kind of gallery it was calibrated on; dedup, outlier and mislabel decisions that ArcFace made are carried to the other embedders. Same faces for every model also makes the embedder comparison a comparison of embeddings only. Every clip usable in the extraction logs must be usable in the embedder root (csv, npy and json); if one is missing the run stops and lists it (it is never skipped silently). A thresholds file given with --thresholds_file must contain a line "embedder: <name of the --emb_root folder>" and is refused otherwise. Paired comparison between embedders: when the A run's replay_all.csv, audit_all.csv and truth_all.csv are in --ref_root, the baseline run concatenates the two replay tables (column embedder) and runs analysis.stats once on B4n3 and B2 of both, so the first rule (B4n3 of A) is the reference of the paired differences (stats_embedders/, same students and draws).

- Top-1 cosine: the B0 preset (tau 0.74), embedder A. No separate run.
- The primary rule on the baseline embedder: the same preset conf_b4_n3 structure (B4, n_min 3, gap 0) with the baseline thresholds, so the embedder comparison is made with the same rule as the primary result; B2 and B0 with the same thresholds next to it.
- QCFace embedding: embedder Q (models/embedders/QCFace_ir100). Re-embed the faces of the X/Y/Z logs with scripts/reembed.py (detector and tracks unchanged: same boxes, same alignment as the logs; the gallery tracks are in the same logs), build the gallery from embedder A's manifest as above, then run the B4n3, B0 and B2 structures. Preprocessing follows the QCFace check in progress (agent S18; to be copied here before the tag, Q4). Thresholds tau, delta, rho (B2 point) and tau_b0 (B0) are those chosen on the class_1 pilot calibration clips with the objective of the paper (no false attendance in the calibration checks, then highest recall, then shortest median time), the paper grid (extended where the optimum sat on an edge), and K 200. The values are in docs/baseline_thresholds.md (and downloads/results/baseline_calib/thresholds_{Q,E,D}.txt, the files run_confirmatory.py reads). Sanity check, stated plainly: the same procedure applied to ArcFace (embedder A) does not return the frozen B2 point 0.62 / 0.20 / 0.8; under the current labels the frozen point fails 4 to 6 of the 32 calibration checks, mainly the look-alike pair IDs 31 and 17. The frozen point is kept anyway by the no-recalibration rule (DECISIONS.md, Paper strategy), so the baselines are calibrated by a procedure that would move the ArcFace point; this is reported.
- Fadhilla et al. track confirmation: implemented in analysis/replay.py (agent S17, in progress, rule name to be fixed before the tag), with its parameters taken from the original paper without tuning, on embedder A. If the original has no number for a parameter it is calibrated on the pilot with the same objective as above (written in docs/baseline_thresholds.md). Embedder I (Son et al. ArcFace, models/embedders/I_son_arcface_r100_ms1mv2) is not implemented and is NOT RUN for FAD: DECISIONS.md re-embeds only Q, E and D, so the planned secondary run with I is dropped (no result for it will be reported).

Commands (QCFace):

    .venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder Q --device cpu --sessions <X/Y/Z sessions>
    then scripts/run_confirmatory.py --emb_root downloads/logs_emb/QCFace_ir100 --ref_root downloads/confirmatory --out_root downloads/confirmatory_Q with the thresholds (--thresholds_file downloads/results/baseline_calib/thresholds_Q.txt, which names its embedder, or --tau --delta --rho --tau_b0 from docs/baseline_thresholds.md). It builds the gallery from the A manifest (section 9 commands with --emb_root and --same_faces) and runs section 11 with --logs of that root.

## 15. Order of work, locks, deviations

1. Extraction queue ends. Recurrence check (section 3): done, no change to sections 2 and 3 or to analysis/track_cluster.py CLASSES.
2. All code in this document is written, tested on synthetic fixtures and on the class_1 pilot logs only, and committed (remaining TODOs: section 18, "Still open"). Dry runs on X/Y/Z logs are limited to clustering, quality statistics and the recurrence check (none uses a gallery or a replay). The landmark computation for the X/Y/Z enroll tracks (section 9) is a gallery step: it runs after the labels-locked tag, with the gallery build.
3. Commit this document. Tag `confirmatory-protocol-v1`.
4. Labelling, then labels lock tag `confirmatory-labels-locked` (section 5.6). If the user finishes labelling before step 3, steps 3 and 6 can be done in one commit, but no replay before both tags.
5. Record the sha1 of every input the runner reads, with the runner itself (no hand-written sha1sum): `.venv/bin/python scripts/run_confirmatory.py --write_locks docs/confirmatory_locks.sha1` writes one "<sha1>  <path>" line for every .csv/.npy/.json of each session folder of X, Y and Z under downloads/logs, for downloads/logs/index.csv, docs/camera_overrides.csv and downloads/labels/<class>/labels.csv; it never overwrites a file. Baseline embedder files go in a second file, written when they exist and possibly after the first run: `.venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/<model> --write_locks docs/confirmatory_locks_baselines.sha1` (the .csv/.npy/.json of the same sessions under the embedder root). Commit the lock files. The gallery files are outputs and are not locked. Hashes are not biometric data and may be committed; the files stay under downloads/.
6. Build galleries (section 9), run replay and statistics (sections 11, 13, 14) once, with the frozen code. The runner enforces the order (guards of section 11: both tags are ancestors of HEAD, tracked files committed, docs/confirmatory_locks.sha1 matches). Tag `confirmatory-results-v1`.
7. Deviations: a bug found after the tag is fixed in a new commit, the full run is repeated, and both runs, the diff and the reason are listed in a "Deviations" section appended to this document and in the paper. No change motivated by a result is allowed. Anything not written here is exploratory and labelled so in the paper.

## 16. What is exploratory

- The 15/07 evening class_1 pilot and its reconstructed gallery (gallery_src07), the 12 class_1-gallery negatives, and everything in section 1a.
- The same rules on the ungated gallery (run_confirmatory.py --no_pose_gate, own --out_root) and the gate variants loose and strict.
- Recalibration of the operating point on X's second session and any grid on X/Y/Z.
- K sensitivity, other embedders (A-I), B3/B4 settings other than the presets, alignment and quality filters other than the defaults.
- Adjudicated numbers (12.3), per-quality-bin analyses, cluster threshold sensitivity.
- Any session that joined a class after the freeze tag.

## 17. Tables and figures, and what produces them

| Output | Content | Produced by |
|---|---|---|
| T1 design | sessions, clips, minutes, cameras, tracks, labelled tracks, students enrolled / present / absent / non-enrolled | scripts/make_confirmatory_inputs.py summary.csv |
| T2 primary | P1, P2 per class x session + pooled, primary rule B4n3 with B2 and FAD hits 3 next to it, student-cluster CI | analysis.stats metrics.csv, zero_events.csv (run_confirmatory.py slices by session) |
| T3 rules | B4n3 (primary), B2, B0, B1, B3, B4 n_min 1, FAD pooled; paired differences vs B4n3 | analysis.stats metrics.csv, diffs.csv |
| T4 camera | per camera (serial); seen vs unseen only if an unseen group exists (section 13: none expected) | analysis.stats on per-camera session strings; camera table |
| T5 leave-camera-out | full vs leave-out gallery, paired, for B4n3 and B2 | analysis.stats diffs.csv (gallery column) |
| T6 baselines | B4n3, B2, B0 (top-1), QCFace, Fadhilla | analysis.stats on the concatenated replay |
| T7 secondary | roster completion, time to confirm, probes, per-face rates | analysis.stats ttc.csv, coverage.csv; analysis/probes.py (face_rates.csv, nonenrolled_probes.csv) |
| T8 audit | correct / wrong / unresolved confirmations | analysis/audit_confirmations.py |
| Fig coverage | share of present students correctly confirmed by time | analysis.stats coverage.png |
| T9 gallery | vectors per step and per student; students below the 160-vector floor | scripts/clean_gallery.py step_counts_*.csv; floor_table.csv (run_confirmatory.py) |

Everything is run by scripts/run_confirmatory.py, which prints each command it runs and writes the git commit, the guard tags that are ancestors of HEAD, the lock file sha1 and the roots it ran with to run_info.json in its output folder.

## 18. Open questions (not settled by this draft)

- Q1: raw counts of absent/present students per session are unknown until labelling ends. If a class has fewer than about 8 enrolled students, the intervals will be too wide to say much. Decide then what to report; do not drop a class.
- Q2: DECIDED (user, 2026-12-15): test-session tracks with >= 5 faces are clustered and labelled; the enroll session keeps 10.
- Q3: the second embedder for the label cross-check (E AdaFace proposed; H SFace or G FaceNet are alternatives). DECISIONS.md says only "one non-ArcFace model".
- Q4: QCFace preprocessing (S18 result) and the Fadhilla parameters (S17) are not in this draft (baseline thresholds are: docs/baseline_thresholds.md).
- Q5: SETTLED (2026-12-16): frames of 10/07, 15/07 and 17/07 show the same camera positions with small view changes; "same camera" means the same position on a different day.
- Q6: the recurrence assignment thresholds 0.60 / 0.30 in section 3 are my proposal, not a decision of the user. The check is done and assigned no extra session; 0.30 was set from a partial look (max 27%) and the full logs show 0.33 and 0.34 for non-matching pairs, so the stated reason was corrected, the rule is kept.
- Q7: baseline thresholds are calibrated on the class_1 pilot clip, which is another class, another embedder-gallery and another room setup. Alternative: calibrate baselines on X's second session (it would then be exploratory for X). Decision needed from the user.
- Q8: there is no independent roster for X/Y/Z, so attendance means presence in camera view (R2.5). If the user has a real roll for these classes, add a roster-level endpoint before the tag.
- Q9: RESOLVED (2026-12-16): the 7 UNIDENTIFIED clips of X's enroll session got their serials from frames (docs/camera_overrides.csv, section 2). X's enroll session covers all six cameras, there is no unseen-camera group in X, Y or Z, and leave-camera-out can exclude every enroll clip with its camera, for X too.
- Q11 (PENDING USER APPROVAL): adopt the primary rule B4 n_min 3 (section 10) and the pose gate (section 9)? Recommended: B4 n_min 3 yes; gate no, because the evaluated part of it is implied by aligned = 1 and the rest is an untested geometry filter that removes about 9% of gallery faces (section 9). Both were chosen after seeing class_1 pilot and negatives (section 1a).
- Q10: the stats.py extension (student clusters) and the per-student bootstrap with students who recur across test sessions assume that students are independent of each other within a class; friends sitting together and the same seat across sessions are not modelled.

Still open (TODO markers that remain in this draft):

- Section 5 step 2: the second-embedder label cross-check (E AdaFace): the re-embed of the X/Y/Z sessions is still running; then analysis.track_cluster --emb_root, analysis.cluster_agree.
- Section 14: the QCFace preprocessing (Q4) and the Fadhilla parameters. Embedder I for FAD is dropped (not run).
- Q11 approval of the primary rule and the gate (this section), then the tag.
- Landmarks of the X/Y/Z enroll frames (section 9) are computed only after the labels-locked tag, with the gallery build; they were not run on X/Y/Z.
