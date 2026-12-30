# Confirmatory protocol: cross-session test on classes X, Y, Z

Status: FROZEN 2026-12-16 with the git tag `confirmatory-protocol-v1`, before any X/Y/Z replay result was computed. Any later change is a deviation (section 15), never an edit of the earlier text.

Decisions of the user for this version (DECISIONS.md, Paper strategy, 2026-12-16): the primary rule is B4 with n_min 3, min_gap 0, the frozen tau 0.62, delta 0.20, rho 0.8 and K 200, and the vote normalised by the candidate's gallery size (preset conf_b4_n3_vn); the gallery has no pose gate; the frozen paper rule B2 (plain vote, preset paper_b2) is reported next to it; students with fewer than 25 gallery vectors stay in the primary result and also get their own descriptive row (section 12.4). Section 1a says how these choices were made, and that they were made after seeing pilot and negative results.

Source of the decisions: DECISIONS.md, "Paper strategy" (2026-12-15 and 2026-12-16). Review points answered: R1.1, R2.1 (new frozen evaluation), R2.2 (clustered statistics), R2.4 (baselines), R2.5 (what "present" means), R2.6 (same camera vs unseen camera), R1.10 (label bias), R1.7 (two outcomes).

All numbers below are written down before any result exists. If something is not written here, it is decided by the rule in section 15, not by looking at results.

## 1. Question and claim

Question: does the primary rule (B4 with tau 0.62, delta 0.20, rho 0.8, K 200, n_min 3, min_gap 0 and the vote normalised by the candidate's gallery size, preset conf_b4_n3_vn, section 10) on a gallery without a pose gate take attendance correctly in a later session of the same class, with a gallery built from a first session only and no recalibration? The paper rule B2 (preset paper_b2: the same tau, delta, rho and K, plain vote, confirming on the first accepted face) and the Fadhilla et al. rule with hits 3 are reported next to it in every table. B0, B1, B3, B4 with n_min 1, the plain-vote B4 with n_min 3 (conf_b4_n3) and B2 with the normalised vote (conf_b2_vn) are secondary. Students with fewer than 25 gallery vectors stay in every primary table and also get their own descriptive row (section 12.4).

The test is descriptive. There is no pass/fail threshold and no hypothesis test. Every number in sections 11 and 12 is reported, including bad ones.

The 15/07 evening session (class_1, the paper) is the pilot. It is exploratory and is not part of this test.

## 1a. How the primary rule, the vote and the gate decision were chosen

Plain statement, to be repeated in the paper. The rule, n_min 3, the vote and dropping the gate were all chosen after seeing results, not before:

- The rule B4 with n_min 3, and the decision to drop the gate, were chosen after seeing the class_1 pilot (15/07 evening, 51 present students over the calibration clip and T07, T06, T02) and the class_1-gallery negatives: the class_1 gallery replayed against 12 other sessions (3,446,672 faces) in which no class_1 student should be confirmed. These 12 sessions include the X, Y and Z sessions of section 2 (10/07 morning and afternoon, 11/07 afternoon, 15/07 morning, 16/07 afternoon, 17/07 morning and afternoon), used there only as non-matching probes against the class_1 gallery. Negative results were seen as well: the gate made B2 worse (6 to 11 false attendances), and without the gate B4 n_min 3 falsely confirms ID 30 on 17/07 evening.
- The normalised vote was chosen because of the cluster sizes seen on X, Y and Z before labelling (downloads/results/vote_floor/README.md, lane R2: gallery-size statistics only; 52 of 176 clusters that also occur in a test session have fewer than 160 vectors, an upper bound because clusters are not people). Its class_1 evidence (pilot, negatives, thinning study) was also seen before the decision.
- No X, Y or Z result of a test session against an X, Y or Z gallery has been seen, and none is computed before both tags (section 15). The X/Y/Z labels do not exist yet. The labelling order is X, check, then Y and Z, with no result until all three are labelled and locked (section 5; class W was added later, see D1).
- Candidates with fewer than 25 vectors were not tested in the thinning study (it thinned one class_1 student at a time to 25, 50, 100 and 150 vectors). Nothing is known for them. They stay in the primary result and get their own row (section 12.4).

What was seen (downloads/results/gallery_gate/README.md; false attendance = identities confirmed in the 12 negative sessions; ungated gallery -> gated gallery, same crops; plain vote):

| Rule | false attendances, 12 negatives, ungated | gated | pilot: confirmed / identity-correct / missed, 51 present, gated |
|---|---|---|---|
| B0 | 81 | 0 | 38 / 27 / 13 |
| B1 | 29 | 0 | 46 / 36 / 6 |
| B2 (paper rule) | 6 | 11 | 49 / 36 / 3 |
| B4 n_min 3, gap 0 | 1 | 1 | 49 / 36 / 3 |
| FAD hits 3 | 20 | 0 | 41 / 36 / 10 |

Check of the final rule (downloads/results/vote_final/README.md, ungated class_1 gallery, code of analysis/replay.py): conf_b4_n3_vn gives the same as conf_b4_n3 on the pilot (49 confirmed / 36 identity-correct / 3 missed of 51) and on the 12 negatives (1 false attendance each: ID 34 on 11/07 morning, who really is there). On 17/07 evening both confirm 18, 30 and 33 (30 is false). B2 with either vote has 6 false attendances on the 12 negatives. On the pilot calibration clip the calibrated B2 points of QCFace, AdaFace and ArcFace R100 give the same result with the normalised vote as with the plain vote (no accepted face differs).

Reasoning, as it happened: the gate removes the hub crops (tops of heads, covered faces) that made B0, B1 and FAD confirm strangers (81, 29, 20 false attendances to 0). It does not help B2: with the gate B2 gets worse (6 to 11), because freed gallery slots let a few other crops of one identity become a new hub, and a single accepted face is enough for B2 to confirm. Asking for three accepted faces (B4 n_min 3) kept the pilot result of B2 and had 1 false attendance in both galleries, but not the same one: without the gate the single case is ID 34 on 11/07 morning, who the user says really is there, so 0 real errors; with the gate the single case is a real error. The gate helps B0, B1, FAD, and B4 n_min 3 on 17/07 evening (without it ID 30 is falsely confirmed, with it no false ID); for B4 n_min 3 on the 12 negatives it is neutral to slightly worse. The user decided on 2026-12-16 to drop the gate, because the evaluated part of it (landmark failure) is implied by aligned = 1 and the rest is an untested geometry filter (section 9). The cost, stated plainly: the false confirmation of ID 30 on 17/07 evening is accepted. All counts are single digits and are not significant. So n_min 3 and the vote were picked as the pair that does well on class_1 data and on the other classes' faces as strangers. The X/Y/Z test is confirmatory for these choices only in the sense that no X/Y/Z own-gallery result was seen. The gate values (score 0.30, |yaw| 1.0, height 0.45 to 2.5) were fixed from crop montages before any replay, with a loose and a strict variant fixed at the same time.

Alternatives that stay reported (not primary): B2 (paper_b2), the plain-vote B4 n_min 3 (conf_b4_n3), B2 with the normalised vote, FAD hits 3, B0, B1, B3, and the gated gallery as a sensitivity run (section 16).

## 2. Classes, sessions and roles

Classes were found by track recurrence (good tracks, cosine > 0.55; 71-92% recurrence for X, Y, Z; class_1 recurs nowhere: at most 0.34 with any session, see section 3). Session names are the log directories under downloads/logs/.

| Class | Enroll session (gallery only) | Test sessions |
|---|---|---|
| X | 2025-07-10_morning | 2025-07-15_morning, 2025-07-17_morning |
| Y | 2025-07-10_afternoon | 2025-07-17_afternoon |
| Z | 2025-07-11_afternoon | 2025-07-16_afternoon |
| W | 2025-07-11_morning | 2025-07-18_morning, 2025-07-25_morning |

Class W was added by deviation D1, 2026-12-23 (section 15). For 18/07 and 25/07 morning, D1 replaces the "Extra sessions" rule below.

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
- No source video is read: the gallery has no pose gate (section 9). Only the optional gate sensitivity run of section 16 reads the videos named in index.csv (video_path).

## 5. Labelling

Goal: one anonymous identity per person, per class, across the enroll and test sessions of that class.

Procedure:

1. Cluster good tracks of all sessions of the class (enroll and test together), average linkage on cosine distance, cut 0.5 (untuned; it only sets the labelling workload):

       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class X
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class Y
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class Z

   Defaults: --logs downloads/logs, --threshold 0.5, --min_width 40, --min_norm 20, --min_faces 10 (enroll session), --min_faces_test 5 (test sessions; user decision Q2, 2026-12-15), --crops 4, sessions = the preset in analysis/track_cluster.py CLASSES. If section 2 gains sessions, CLASSES is edited in the same commit as the tag. Re-running keeps existing labels.
2. Cross-check with a second embedder. The ArcFace clusters are the decision model's own, so they may hide ArcFace's look-alike errors (R1.10). Re-embed the good tracks of X/Y/Z with embedder E (AdaFace IR-101, models/embedders/E_adaface_ir101_webface12m; chosen because it is the best non-ArcFace model of paper Table 4, open question Q3), cluster again with the same cut and list the tracks whose cluster partner differs between A and E for priority review:

       CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder E --sessions <X/Y/Z sessions>
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.track_cluster --class X --emb_root downloads/logs_emb/E --out downloads/labels_E
       CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.cluster_agree --a downloads/labels --b downloads/labels_E --classes X Y Z

   Use of the result (user decision, 2026-12-16): the AdaFace cluster disagreements are used only to ask the user to re-check particular labels. They never change a label by themselves. No recognition result is involved. Status: the X embeddings are done and the check of the ArcFace and AdaFace clusters of X is written down in downloads/results/cluster_agree_X/README.md (5 ArcFace clusters that may mix people, 16 pairs that may be one person). The hub does not show cluster ids, so after the user has labelled X the main agent compares labels.csv with these hints and asks the user only about the conflicts. Y and Z follow when their embeddings exist.

3. Review on the local page (127.0.0.1 only):

       .venv/bin/python tools/label_clusters/server.py --port 8897

   Open http://127.0.0.1:8897. The annotator assigns an ID (X01..., Y01..., Z01..., never a name), merges clusters, moves tracks, and sets status: empty (student of this class), not_student (lecturer, passer-by, poster, non-face) or unsure. Labels autosave to downloads/labels/<class>/labels.csv (columns log_dir, camera, track_id, cluster, identity, status).
4. Same ID for the same person in every session of the class. People who appear only in a test session get new IDs (non-enrolled people). A track that changes person (ID switch) or cannot be decided is set to unsure.
5. Annotator: the user only. The annotator is not independent (one person, saw machine clusters, no second rater). The paper states this and that the labels are machine-suggested then human-reviewed (R1.10). The annotator reviews labels without ever seeing a recognizer decision, a gallery match or a replay output for X/Y/Z.
6. Lock: when labelling is done, write the sha1 of the three labels.csv (with all other inputs) into docs/confirmatory_locks.sha1 with the runner (section 15, step 5), commit and tag `confirmatory-labels-locked`. No label edit afterwards. The first replay of any X/Y/Z log against any gallery happens after this tag.

Order of labelling (user decision, 2026-12-16): class X first. The main agent checks the X labels (against the AdaFace hints of step 2, unsure share, consistency across sessions). Only then are Y and Z labelled. W is labelled with Y and Z, after the X check (D1). No result of any kind (no replay, no gallery match, no recognition number) is computed for any of the three classes until X, Y and Z are all labelled and locked (step 6).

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

- A confirmation of identity i in session S under rule R (and under the exact variant: tau, delta, rho, top_k, n_min, min_gap, d_min, hits, sample_interval, fad_prototypes, vote_norm, preset, class, gallery; the audit rows carry these columns and analysis.stats matches on them, so one variant's wrong set is never applied to another) is traced to the accepted faces of label i that count toward it. Only accepted faces are traced; labels carried along a track (B3) are not faces and are not counted.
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

Content: every face of every labelled track of the enroll session (empty status, non-empty identity), from all cameras including UNIDENTIFIED clips. Face filter, the same as the good-track filter: aligned = 1, box width >= 40 px, norm > 20. There is no pose gate (user decision, 2026-12-16): aligned = 1 is the gate, and no source video is read. Embeddings are the log embeddings of buffalo_l (same pipeline as the queries). Pseudo-paths are <identity>/<camera>__<track_id>__<row:06d>, so the sorted order is by identity, clip, track and row (the order that step 1 of the cleaning uses).

Why no gate (measured 2026-12-16 on class_1, 15/07 evening, three gallery clips, 3000 random faces each that pass the filter; downloads/results/gallery_gate_frames/): the optional gate of scripts/face_pose.py (SCRFD landmarks in the source frame with score >= 0.30, |yaw| <= 1.0 and 0.45 <= height <= 2.5, step 0 of scripts/clean_gallery.py, option --pose_csv) would remove 827 of 9000 faces (9.2%; 4.6, 9.2 and 13.8% per clip; 20.5% on one test clip, CAM_02). Only 4 of the 827 miss landmarks; 823 fail on geometry (|yaw| > 1: 415, height > 2.5: 778, height < 0.45: 35, overlapping). Recomputed detection agrees with the logs: of 14,330 sampled aligned = 1 faces, 11 (0.08%) had no landmarks now; of 1,150 aligned = 0 faces, 10 (0.9%) found some now (CPU against GPU numerics). So the landmark-failure part of the gate, which separated the hub crops in the crop-based class_1 gallery (14% of its crops had no landmarks in the tight crops), is already implied by aligned = 1 for a track gallery. What is left is a geometry-only filter that removes about 9% and whose effect on hubs and on recognition was not tested on track galleries (the class_1 gate results of section 1a were obtained with crop-based landmarks). The gate is therefore not part of the primary run. A sensitivity run with the gate stays possible (run_confirmatory.py --pose_gate with its own --out_root; section 16).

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

Known property, the 160-vector floor (Opus review of 6379dd6, finding 1): with the plain vote, the face-level decision of B2, B3 and B4 asks that at least rho = 0.8 of the K = 200 nearest gallery vectors carry the candidate's label. A student with fewer than rho x K = 160 vectors in the final gallery can then never pass the vote, however good the faces are, so the plain-vote rules (B2, B3, B4, conf_b4_n3) can never confirm him or her (B0, B1 and FAD do not use the vote). The primary rule uses the vote normalised by the candidate's gallery size (section 10) and has no such floor; B2, reported next to it, has. run_confirmatory.py writes floor_table.csv (class, gallery, identity, vectors, floor, rho, top_k) with every enrolled student below rho x K vectors, for the full gallery and each leave-camera-out gallery (and, in a baseline run, for the baseline's own rho and K). The table is reported next to Table 1. Students in it are expected misses of B2 and of the other plain-vote rules, a limit of the design and not of the faces. Students with fewer than 25 vectors are listed in low_vector_table.csv (section 12.4).

## 10. Decision rule and presets

Primary (user decision, 2026-12-16; section 1a says how it was chosen): preset conf_b4_n3_vn of config/settings.py PRESETS: rule B4, tau 0.62, delta 0.20, rho 0.8, top_k 200, n_min 3, min_gap 0, vote_norm candidate. A student is confirmed by 3 accepted faces, with no minimum gap between them. The face-level acceptance is the paper's B2 decision (tau, delta, rho, K), except that the vote is count of the candidate among the K nearest gallery vectors / min(K, number of gallery vectors of the candidate identity). The paper vote (vote_norm k, the default and the rule of every other preset except conf_b2_vn) is count / K. For a candidate with at least K = 200 vectors both are identical, so the two differ only on faces whose candidate has fewer than 200 vectors; by construction a candidate with fewer than rho x K = 160 vectors is no longer unreachable. It is implemented in core/decision.py decide(vote_norm, label_counts) and analysis/replay.py (offline only; the online recognizer refuses vote_norm other than k). No recalibration, no grid on X/Y/Z for any reported number.

Reported next to the primary rule in every table (the "headline set", run_confirmatory.py --set primary): the frozen paper rule B2 (preset paper_b2, plain vote, confirm on the first accepted face) and the Fadhilla et al. rule with hits 3 and sample interval 5 s (section 14).

Secondary, all from config/settings.py PRESETS with their own frozen parameters:

| Preset | Rule | tau | delta | rho | K | Other |
|---|---|---|---|---|---|---|
| paper_b0 | B0 | 0.74 | 0 | 0 | 200 | |
| paper_b1 | B1 | 0.70 | 0.16 | 0 | 200 | |
| paper_b2 | B2 | 0.62 | 0.20 | 0.8 | 200 | the paper rule, reported next to the primary |
| paper_b3 | B3 | 0.62 | 0.20 | 0.8 | 200 | d_min 1.0 s |
| paper_b4 | B4 | 0.62 | 0.20 | 0.8 | 200 | n_min 1, min_gap 0 (equals B2 by construction; reported as a check) |
| conf_b4_n3 | B4 | 0.62 | 0.20 | 0.8 | 200 | n_min 3, min_gap 0, plain vote (vote_norm k): SECONDARY |
| conf_b4_n3_vn | B4 | 0.62 | 0.20 | 0.8 | 200 | n_min 3, min_gap 0, vote_norm candidate: PRIMARY |
| conf_b2_vn | B2 | 0.62 | 0.20 | 0.8 | 200 | vote_norm candidate: SECONDARY |

The face-level decision (tau, delta, rho, K) is the same in B2, paper_b4, conf_b4_n3 and the two vn presets. The plain-vote presets B2, paper_b4 and conf_b4_n3 share the same accepted faces, and so do conf_b4_n3_vn and conf_b2_vn; the two groups differ only on faces whose candidate has fewer than 200 vectors. Only the number of accepted faces that confirm differs inside a group, so the per-face rates of section 12.2 are identical inside a group. The Fadhilla rule (FAD) is run with hits 3 and 2, sample interval 5 s and 0 s, with and without prototypes; hits 3 / 5 s / no prototypes is the one next to the primary.

The 160-vector floor of section 9 applies to B2, B3, B4 and conf_b4_n3 (plain vote; rho 0.8 and K 200 are not changed). It does not apply to the primary rule and to conf_b2_vn.

Why the normalised vote is the primary (exposure, written before any X/Y/Z recognition result): in the exploratory lane R2 (downloads/results/vote_floor/README.md, gallery sizes only, no recognition result on X, Y or Z), 52 of the 176 ArcFace clusters of X, Y and Z that also occur in a test session (30 percent; X 18 of 64, Y 17 of 53, Z 17 of 59) have fewer than 160 vectors after the cleaning (no pose gate in that count). This is an upper bound for people: clusters are not people, the cluster cut splits one person into several clusters, and many small clusters are fragments of a student who also has a large cluster. The count that is reported is the floor_table.csv of the actual galleries (section 9).
- Evidence so far (class_1 pilot, exploratory, 16 students, every student has at least 187 vectors): identical to the plain vote (B2 and B4 n_min 3: 49 confirmed, 48 present, 36 identity-correct, 1 not present, 3 missed; B4 n_min 3 has 1 false attendance in the 12 clean negative sessions with both votes). In a stress test that thinned the gallery of one student to 25 to 150 vectors it recovered 40 to 47 of 51 present student-sessions of that student where the plain vote recovered none, and it added no false attendance in 106 scenarios. These numbers come from class_1 and from synthetic thinning, not from X, Y, Z. Candidates with fewer than 25 vectors were not tested.
- Known weak spot, not tested: a candidate with very few vectors (1 to 5) reaches vote 1.0 with a single neighbour, so the vote test is vacuous for such a student. No minimum gallery size was chosen or tuned and none is applied (user decision, 2026-12-16: nobody is excluded for having few images). Students below 25 vectors get their own descriptive row (section 12.4).
- Status: the primary rule is fixed by the user decision of 2026-12-16 and frozen with the tag confirmatory-protocol-v1. After the tag it is not changed or replaced, whatever X, Y and Z show. The plain-vote B4 n_min 3 (conf_b4_n3) and B2 with the normalised vote (conf_b2_vn) are reported as SECONDARY runs in their own rows (preset, vote_norm), never pooled or mixed with the primary rule or with B2: replay, accepted, audit, probes and statistics all carry the vote_norm column, and analysis/stats.py reads a --rule spec without vote_norm as vote_norm = k, so a spec of the primary rule always names vote_norm=candidate.

Confirmation is per session over the union of cameras (log time + offset_sec), as in analysis/replay.py. Clip start times give offset_sec relative to the earliest clip of the session; time to confirm is seconds of video time from that start (clips are not contiguous, so it is a lower bound on lecture time). Decision code is not changed after the tag; the tag records the commit.

Exploratory only (never primary): the same rules on a pose-gated gallery (--pose_gate), and recalibration on the second session of X (grid of the paper: tau 0.30-0.80, delta 0-0.20 step 0.02, rho 0-1.0 step 0.2, d_min 1-..., objective of the paper: no false attendance in the calibration checks, then highest recall, then shortest median time). Reported only as exploratory.

## 11. Replay commands

Inputs are built by scripts/make_confirmatory_inputs.py from labels.csv, index.csv and the section 2 table: mapping.csv (log_dir, camera, session, offset_sec; each clip appears once under the session string "<class>|<session>" and once under "<class>|<session>|<serial>" so that replay writes an ALL row per camera), truth.csv (session, identity, present, cluster), and the camera table (seen/unseen, section 13).

Per class and per preset (example X, primary conf_b4_n3_vn; presets paper_b0..paper_b4 the same):

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.replay --mapping downloads/confirmatory/X/mapping.csv --index downloads/confirmatory/X/gallery_full/index.faiss --labels downloads/confirmatory/X/gallery_full/labels.pkl --preset conf_b4_n3_vn --dump_accepted downloads/confirmatory/X/accepted_b4n3vn_full.csv --out downloads/confirmatory/X/replay_b4n3vn_full.csv

Guards (scripts/run_confirmatory.py, before anything is written; they stop honest mistakes, not a determined attacker). A class counts as X, Y or Z when its session names (directory part and trailing slashes ignored) are those of section 2, or its log folder under --logs or --emb_root resolves (symlinks included) to a real X/Y/Z session folder, or a clip .csv there has the sha1 of a real X/Y/Z log (so renaming sessions in --classes_json does not escape the guard). For such a class the runner refuses to start unless: the tags `confirmatory-protocol-v1` and `confirmatory-labels-locked` both exist and are ancestors of HEAD; all tracked files are committed; the sessions and their roles (first = enroll) equal analysis/track_cluster.py CLASSES exactly; and docs/confirmatory_locks.sha1 matches and lists every input actually read (each log file of the sessions, index.csv, docs/camera_overrides.csv, which must exist, and the labels.csv of each class). A baseline run (--emb_root) also needs docs/confirmatory_locks_baselines.sha1 to match and list every embedder file of those sessions, and --emb_root must not be the --logs folder. For a known embedder folder (QCFace_ir100, E_..., D_...) explicit command-line thresholds must equal docs/baseline_thresholds.md or the per-model file thresholds_<Q|E|D>.txt; the source is recorded in run_info.json (thresholds, thresholds_source). Synthetic worlds and class_1 (other sessions, other content) are not guarded. The output folder must be empty or new (existing results are never overwritten or mixed); --pose_gate and --emb_root need an --out_root other than downloads/confirmatory, compared after resolving the path. --tau, --delta, --rho, --top_k, --tau_b0 and --thresholds_file are refused without --emb_root. run_info.json records the commit, which of the two tags are ancestors of HEAD (by ancestry, not by pointing at HEAD), the sha1 of the lock file, the sha1 of each labels.csv, the embedder root, the reference root, the thresholds and their source, and the list of tracked files that differ from the tag `confirmatory-protocol-v1` (files_changed_since_protocol_tag; null when the tag does not exist). run_info.json also records pose_gate (null without a gate) and pose_gate_on. A baseline run refuses --pose_gate, copies pose_gate (and the commit as ref_commit) from the run_info.json of its reference run (its galleries are that run's kept-face manifests, so it has that run's gate setting), stops if that file is missing, and stops if the labels_sha1 of the reference run differ from its own; the paired embedder comparison also stops when the truth (sessions, roster, present) of the two runs differs.

All classes, presets and galleries are run by scripts/run_confirmatory.py (it only calls the commands of this document and concatenates the replay CSVs with extra columns class and gallery). The preset conf_b4_n3_vn (the primary rule) is run first and is the reference of the paired differences (rule name B4n3vn in the tables; B4 is paper_b4 with n_min 1, B4n3 is conf_b4_n3, the plain vote). `--set primary` runs only the headline set (conf_b4_n3_vn, paper_b2, FAD hits 3 / 5 s); the default runs everything. Both sets also run the two secondary presets conf_b4_n3 and conf_b2_vn (section 10), as the last replays, so the order and the reference of everything else are unchanged. A baseline-embedder run (--emb_root) runs the primary rule, paper_b2, paper_b0 and FAD (section 14), each with that embedder's own thresholds. Without --pose_gate no source video is read.

Statistics:

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m analysis.stats --replay downloads/confirmatory/replay_all.csv --truth downloads/confirmatory/truth_all.csv --audit downloads/confirmatory/audit_all.csv --rule B4n3vn:rule=B4,n_min=3,vote_norm=candidate,gallery=full --rule B2:rule=B2,gallery=full --rule B0:rule=B0,gallery=full --rule B1:rule=B1,gallery=full --rule B3:rule=B3,gallery=full --rule B4:rule=B4,n_min=1,gallery=full --rule FAD_h3_s5:rule=FAD,hits=3,sample_interval=5,fad_prototypes=0,gallery=full [more FAD variants] --rule B4n3:rule=B4,n_min=3,vote_norm=k,gallery=full --rule B2vn:rule=B2,vote_norm=candidate,gallery=full --n_boot 10000 --seed 20260101 --cluster_by identity --out_dir downloads/confirmatory/stats_pooled

(The first --rule is the reference of the paired differences.) The per class x session tables are the same call on the rows of one (class, session) (done by run_confirmatory.py, which slices replay, truth and audit by the session column).

Resampling unit: the student (class letter + identity, e.g. X07; a student appears in all sessions of his or her class), not the session, track, face or frame. analysis/stats.py resamples whole sessions by default; the analysis is run with --cluster_by identity (class-prefixed IDs, so classes cannot merge). Draws: 10000, 95% percentile interval, seed 20260101, fixed in this document. The Clopper-Pearson columns are never reported as evidence.

## 12. Endpoints

### 12.1 Primary (per class x session, and pooled over all test sessions)

- P1: identity-correct recall = correctly confirmed present students / present students (analysis/stats.py recall_id; a present student confirmed by someone else's track counts as a miss; unresolved counts as a miss).
- P2: false attendance count = confirmed identities that are not present (known-absent enrolled students) + wrong-identity confirmations of present students (stats fp_id). Reported as a count with the breakdown known_absent / wrong_identity / unresolved (zero_event_report), and, when the count is 0, the cluster-level upper bound of stats.py (with the number of students at risk, not the number of faces).

audit_summary.csv (analysis/audit_confirmations.py --truth) gives the counts per variant and per level, in three blocks (column block: per class and session; per class pooled over its sessions; pooled over classes, class ALL), never adding the session level and the per-camera level (a confirmation is counted once in each, so adding them would count it twice): confirmations, correct, wrong, unresolved, and the unresolved and wrong confirmations split by whether the confirmed student was present or absent in that session string (unresolved_present, unresolved_absent, wrong_present, wrong_absent). A present student whose confirmation is unresolved is the case of section 5 (the faces are on unlabelled tracks); an absent one is a known-absent false attendance that may be a correct recognition.

Both at the primary rule (conf_b4_n3_vn, gallery without a pose gate), all cameras of the session together (union). The same two endpoints are given for B2 and for FAD hits 3 next to them in the same table. Primary unit of the paper statement: pooled estimate with the student-cluster interval; the per class x session numbers are descriptive.

### 12.2 Secondary

- Roster completion (recall_roster, precision_roster, f1_roster) and identity-correct precision and F1.
- Time to confirm: median and coverage curve (stats ttc, coverage.png), paired between rules on students correct under both.
- Non-enrolled probes (analysis/probes.py, nonenrolled_probes.csv): unit = a non-enrolled identity (all its tracks) or one not_student track. share_accepted = units with at least one accepted face / units; share_confirmed = units with at least one face traced to a confirmation (traced as in section 8) / units. Interval: units resampled. Unsure and unlabelled tracks are not units.
- Per-face TPIR, Wrong, FRIR, FPIR on labelled tracks, as paper Table 5 (analysis/probes.py, face_rates.csv): faces = aligned faces of labelled test tracks; enrolled person = track of a gallery identity, non-enrolled = other identity or not_student. TPIR = accepted with the right identity / faces of enrolled people; Wrong = accepted with another identity / the same; FRIR = 1 - TPIR - Wrong; FPIR = accepted (any identity) / faces of non-enrolled people. Faces are pooled for the estimate only; intervals resample students (enrolled identities for TPIR, Wrong, FRIR; non-enrolled units for FPIR). Same seed and draws as section 11. For a FAD variant with a sample interval above 0 only the faces of the frames that variant samples (the same frames as analysis/replay.py sampled_mask) are the denominator (faces and units); with 0 s every face is. A variant that accepted no face at all stays in both tables with its zero rates. Each table has one block per variant and class and one block per variant pooled over the classes (class column ALL; students and units are class-prefixed, so they cannot merge).
- B2, B0, B1, B3, B4 (n_min 1) and FAD against the primary rule: paired differences (stats diffs, the first --rule is the reference), same students and draws.
- The plain-vote B4 n_min 3 (B4n3, conf_b4_n3) and B2 with the normalised vote (B2vn, conf_b2_vn) (section 10, rule specs with vote_norm=k or vote_norm=candidate) in the same tables, against the primary rule (paired differences), and their per-face rates and probes in analysis/probes.py (own variant rows).
- Per camera (serial) tables with the per-camera truth.
- Gallery: vectors per student before/after each cleaning step.
- Unresolved count per rule.

### 12.3 Adjudication (reported separately)

After the numbers of 12.1 are written to disk, the user may look at the crops behind each false confirmation and mark it genuine error, label gap or unclear. This is not blind and not independent. It is reported as a second line next to the strict numbers and never replaces them.

### 12.4 Students with fewer than 25 gallery vectors (descriptive)

Nobody is excluded from the primary tables for having few images (user decision, 2026-12-16). In addition, run_confirmatory.py writes low_vector_table.csv: one row per class and one pooled row (class ALL), for the primary rule and for B2, on the full gallery, session level. The group is the enrolled students with fewer than 25 vectors in the gallery that was used (the final cleaned gallery_full, gallery_vectors.csv). Same definitions as 12.1 (analysis/stats.py rule_tables). Columns: n_enrolled, n_low (students in the group), present_pairs (student x session pairs of the group in which the student is present, section 7), correct_id (present, confirmed, not caused by someone else's tracks), missed (present, not confirmed), wrong_identity (present, confirmed by someone else's tracks), false_attendance (confirmed in a session where the student is not present, identity in the group), p2 (false_attendance + wrong_identity, the P2 count restricted to the group), recall_id (correct_id / present_pairs). Rows with n_low 0 are kept. No interval is given because the group is small. The thinning study of section 1a did not test candidates with fewer than 25 vectors, so these rows are the first evidence for them and are read as descriptive only.

## 13. Same camera vs unseen camera, leave-camera-out (R2.6)

Definitions, per test clip of serial k in session S of class c:

- Seen camera: the enroll session of c has at least one labelled track on serial k (so k contributes to the gallery). Same physical camera, a different day. Frames of 10/07, 15/07 and 17/07 show the same camera positions with small view changes (checked 2026-12-16), so "same camera" means the same position on a different day (Q5, settled).
- Unseen camera: serial k has no labelled track in the enroll session of c. With docs/camera_overrides.csv (section 2) the X enroll session has clips from all six cameras, and so do the Y and Z enroll sessions, so no unseen group is expected in X, Y or Z; the code still computes seen from the locked labels (a serial whose enroll clips have no labelled track would be unseen) and the seen/unseen tables are reported only if such a group appears. Clips with no serial are excluded from this split.

Consequence for R2.6: there is no natural unseen-camera group, so the seen/unseen contrast is not evidence. Leave-camera-out (below), valid for X, Y and Z, is the only R2.6 evidence: it removes a camera from the gallery and replays that camera's test clips, with the same session, lighting and students in both runs.

Controlled version, leave-camera-out: for each seen camera k of a test session, the replay on the clips of k is run twice, against the full gallery and against the gallery rebuilt without the enroll tracks of k (same cleaning commands, version v1, out_dir gallery_lco_<serial>; build_track_gallery.py --exclude_serial). Students whose enroll tracks were all on k are removed from that run's roster and truth (listed). Which clips belong to camera k is decided with docs/camera_overrides.csv applied (section 2), so the 7 formerly unidentified X enroll clips are excluded with their camera. The paired difference (full minus leave-out) on the same test clips and students isolates the effect of having the camera in the gallery from session, lighting and student mix. Truth files: one per gallery (the present set depends on who is enrolled in it).

Replay commands as in section 11, with --mapping restricted to the clips of serial k and --index/--labels of the leave-out gallery, for the primary preset conf_b4_n3_vn and for paper_b2; stats with --rule B4n3vn:rule=B4,n_min=3,vote_norm=candidate,gallery=full, --rule B4n3vn_lco:rule=B4,n_min=3,vote_norm=candidate,gallery=lco, and the same two for B2, pooled over serials (stats diffs). The leave-out galleries have no gate, like the full one (with --pose_gate the landmark table of the full source is reused).

## 14. Baselines (R2.4)

Same clips, same gallery faces (the labelled enroll tracks, with embedder A's cleaning decisions: see below), same truth and audit, same endpoints and statistics. Their thresholds are not tuned on X/Y/Z. scripts/run_confirmatory.py --emb_root refuses to run unless the thresholds are given explicitly (--tau --delta --rho, or docs/baseline_thresholds.md) and a separate --out_root is given: embedder A thresholds are never reused for another embedder, and only the primary rule B4n3vn (conf_b4_n3_vn with the baseline tau, delta, rho and K; n_min stays 3, vote_norm candidate), B2 (plain vote), B0 and FAD run. The primary rule, B2 and FAD use the B2 point of the baseline embedder (FAD uses its tau: the frozen ArcFace FAD tau 0.62 is the B2 tau, decided for all embedders); B0 has its own tau (--tau_b0), never the B2 tau. The baseline gallery is not cleaned again with the baseline embedder: it reuses embedder A's kept-face manifest (manifest_v1.csv of the A run, given by --ref_root, alias --landmarks_root; for leave-camera-out the manifest of the same leave-out gallery). The faces are exactly A's kept faces (cleaning included; the gate setting of the A run, which is none), only the vectors are the baseline embedder's (build_track_gallery.py --from_manifest --same_faces, which stops unless the manifest and the source list name the same faces). Dedup, outlier and mislabel decisions that ArcFace made are carried to the other embedders. The baseline thresholds of docs/baseline_thresholds.md were calibrated on the ungated class_1 gallery (aligned = 1 rows of manifest_src07m, as the X/Y/Z galleries) with the normalised vote, the vote of the primary rule, and the B2 first-face rule. An earlier calibration on the pose-gated gallery with the plain vote was replaced by this one before the tag, by a rule fixed before the result was seen (old and new values are in docs/baseline_thresholds.md). The calibration gallery is crop-based and cleaned with embedder A, the X/Y/Z galleries are track-based, so the kind of gallery is still not the same. Same faces for every model also makes the embedder comparison a comparison of embeddings only. Every clip usable in the extraction logs must be usable in the embedder root (csv, npy and json); if one is missing the run stops and lists it (it is never skipped silently). A thresholds file given with --thresholds_file must contain a line "embedder: <name of the --emb_root folder>" and is refused otherwise. Paired comparison between embedders: when the A run's replay_all.csv, audit_all.csv and truth_all.csv are in --ref_root, the baseline run concatenates the two replay tables (column embedder) and runs analysis.stats once on B4n3vn and B2 of both, so the first rule (B4n3vn of A) is the reference of the paired differences (stats_embedders/, same students and draws).

- Top-1 cosine: the B0 preset (tau 0.74), embedder A. No separate run.
- The primary rule on the baseline embedder: the same preset conf_b4_n3_vn structure (B4, n_min 3, gap 0, vote_norm candidate) with the baseline thresholds, so the embedder comparison is made with the same rule as the primary result; B2 (plain vote, preset paper_b2) and B0 with the baseline's own thresholds next to it. Each embedder uses its own calibrated thresholds, never those of embedder A.
- QCFace embedding: embedder Q (models/embedders/QCFace_ir100). Re-embed the faces of the X/Y/Z logs with scripts/reembed.py (detector and tracks unchanged: same boxes, same alignment as the logs; the gallery tracks are in the same logs), build the gallery from embedder A's manifest as above, then run the B4n3vn, B0 and B2 structures. The preprocessing of the Q embeddings is in Q4, section 18. Thresholds tau, delta, rho (B2 point) and tau_b0 (B0) are those chosen on the class_1 pilot calibration clips with the objective of the paper (no false attendance in the calibration checks, then highest recall, then shortest median time), the paper grid (extended where the optimum sat on an edge), and K 200. The values are in docs/baseline_thresholds.md (and downloads/results/baseline_calib_ungated/thresholds_{Q,E,D}.txt, the files run_confirmatory.py reads). Sanity check, stated plainly: the same procedure applied to ArcFace (embedder A) does not return the frozen B2 point 0.62 / 0.20 / 0.8; on the ungated class_1 galleries the frozen point fails 4 or 5 of the 32 calibration checks (2 absent and 2 or 3 leave-one-out). The frozen point is kept anyway by the no-recalibration rule (DECISIONS.md, Paper strategy), so the baselines are calibrated by a procedure that would move the ArcFace point; this is reported.
- Fadhilla et al. track confirmation: implemented in analysis/replay.py as rule FAD, on embedder A. Parameters (user decision, 2026-12-15): tau 0.62 (the B2 tau), sample interval 5 s (with 0 s as sensitivity), hits 3 (with 2 as sensitivity), with and without prototypes both reported; our tracker is an approximation of theirs and the paper says so. Embedder I (Son et al. ArcFace, models/embedders/I_son_arcface_r100_ms1mv2) is not implemented and is NOT RUN for FAD: DECISIONS.md re-embeds only Q, E and D, so the planned secondary run with I is dropped (no result for it will be reported).

- Vote in the calibration (downloads/results/baseline_calib_ungated/README.md, class_1 calibration clips only): the B0 and B2 points were selected with the normalised vote. Selecting with the plain vote gives the same points except Q B2, where rho would be 0.6 instead of 0.8 (both lie in the tied set). The earlier check of vote_final (gated gallery) is superseded. Only one enrolled student (ID 17, 187 vectors) has fewer than 200 vectors in that gallery, so the check says little about small galleries.

Commands (QCFace):

    .venv/bin/python scripts/reembed.py --index downloads/logs/index.csv --embedder Q --device cpu --sessions <X/Y/Z sessions>
    then scripts/run_confirmatory.py --emb_root downloads/logs_emb/QCFace_ir100 --ref_root downloads/confirmatory --out_root downloads/confirmatory_Q with the thresholds (--thresholds_file downloads/results/baseline_calib_ungated/thresholds_Q.txt, which names its embedder, or --tau --delta --rho --tau_b0 from docs/baseline_thresholds.md). It builds the gallery from the A manifest (section 9 commands with --emb_root and --same_faces) and runs section 11 with --logs of that root.

## 15. Order of work, locks, deviations

1. Extraction queue ends. Recurrence check (section 3): done, no change to sections 2 and 3 or to analysis/track_cluster.py CLASSES.
2. All code in this document is written, tested on synthetic fixtures and on the class_1 pilot logs only, and committed (open items: section 18, "Left to do"). Dry runs on X/Y/Z logs are limited to clustering, quality statistics and the recurrence check (none uses a gallery or a replay). The gallery has no gate, so no landmark computation and no video are needed.
3. Commit this document. Tag `confirmatory-protocol-v1`.
4. Labelling in the order of section 5 (X first, checked, then Y and Z), then labels lock tag `confirmatory-labels-locked` (section 5.6). If the user finishes labelling before step 3, steps 3 and 6 can be done in one commit, but no replay before both tags.
5. Record the sha1 of every input the runner reads, with the runner itself (no hand-written sha1sum): `.venv/bin/python scripts/run_confirmatory.py --write_locks docs/confirmatory_locks.sha1` writes one "<sha1>  <path>" line for every .csv/.npy/.json of each session folder of X, Y and Z under downloads/logs, for downloads/logs/index.csv, docs/camera_overrides.csv and downloads/labels/<class>/labels.csv; it never overwrites a file. Baseline embedder files go in a second file, written when they exist and possibly after the first run: `.venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/<model> --write_locks docs/confirmatory_locks_baselines.sha1` (the .csv/.npy/.json of the same sessions under the embedder root). Commit the lock files. The gallery files are outputs and are not locked. Hashes are not biometric data and may be committed; the files stay under downloads/.
6. Build galleries (section 9), run replay and statistics (sections 11, 13, 14) once, with the frozen code. The runner enforces the order (guards of section 11: both tags are ancestors of HEAD, tracked files committed, docs/confirmatory_locks.sha1 matches). Tag `confirmatory-results-v1`.
7. Deviations: a bug found after the tag is fixed in a new commit, the full run is repeated, and both runs, the diff and the reason are listed in a "Deviations" section appended to this document and in the paper. No change motivated by a result is allowed. Anything not written here is exploratory and labelled so in the paper.

### Deviations

D1 (2026-12-23): class W is added to the confirmatory test.

- What: class W = 2025-07-11_morning (enroll, gallery only) and 2025-07-18_morning and 2025-07-25_morning (tests). Wherever this document says X, Y and Z (sessions, labelling, locks, guards, baselines, tables), it now means X, Y, Z and W. W gets IDs W01.., and the lock file lists four labels.csv. The classes, sessions and labels of X, Y and Z do not change.
- Why: a full session x session face recurrence matrix showed that these three sessions are one class (18/07 with 11/07 morning 0.89, 25/07 with 11/07 morning 0.89, 18/07 with 25/07 0.80 and 0.72 in the two directions; every other class at most 0.35). The user also checked the whole-class frames. There is no per-face check of class membership. The section 3 check could not find this class, because it compared sessions only with the enroll sessions of X, Y, Z and class_1.
- When: after the tag confirmatory-protocol-v1, before any label lock, and before any replay of an X, Y, Z or W test session against an X, Y, Z or W gallery.
- What had already been seen: 11/07 morning, 18/07 morning and 25/07 morning were three of the 12 class_1-gallery negative sessions of section 1a, which were seen when B4 with n_min 3 was chosen and when the gate was dropped. The 12 were: 16/06 afternoon, 10/07 morning and afternoon, 11/07 morning and afternoon, 15/07 morning, 16/07 morning and afternoon, 17/07 morning and afternoon, 18/07 morning, 25/07 morning. Class_1 identities confirmed in the three W sessions, ungated class_1 gallery, plain vote (downloads/results/gallery_gate/gate_neg_by_session_src07m.csv), in the order 11/07, 18/07, 25/07: B0 7, 5, 6; B1 2, 2, 5; B2 1 (ID 34), 1 (ID 20), 0; B4 n_min 3 1 (ID 34), 0, 0; FAD hits 3 4, 1, 2. The user says ID 34 really is there on 11/07 morning. These are results against the class_1 gallery only. No result against a W gallery exists.
- Unchanged: the rules, thresholds, vote, gallery construction and cleaning, labelling procedure, endpoints and statistics. W is reported per session and in the pooled numbers like the other classes, and the paper states that it was added after the freeze.
- W data: 27 clips in the enroll session (6 cameras), 4 clips on 18/07 (4 cameras), 8 clips on 25/07 (6 cameras). Every test camera is also in the enroll session. No roll-call clips. index.csv has 32 rows for the 27 clips of 11/07 morning because four clip names have two or three files each. Each has one log, made from the file named in its .json.

D2 (2026-12-24): the labelling procedure differs from section 5.

- What: the tracks are clustered with ArcFace and cut as in section 5. The user reviewed class X clusters one by one at first (yes/no per session row, split, new person). For the remaining X clusters and all of Y, Z and W, the machine gave every cluster (Y, Z, W: every cluster x session part) its own new ID (tools/review_hub/auto_label.py). The user then merges IDs into persons on the review hub: pairs and groups ("Gộp người"), and proposed groups ("Nhóm đề xuất") from constrained average-linkage clustering of the mean embedding of each ID, with a threshold the user chooses in the page. Two IDs that co-occur in one clip (>= 3 shared frames) are never proposed. Proposed groups are ordered and tagged by the cosine inside the group and by the AdaFace hints; the tag changes no label. The AdaFace agreement hints (downloads/results/cluster_agree_<class>/) are shown or used for the review. The machine never merges IDs by itself (user decision, 2026-12-24). Clusters with fewer than 3 tracks are not asked and stay unlabelled (count reported per class). The user confirmed that the X clusters looked pure within a session.
- Also: the label-free pair benchmark (analysis/pairs.py, downloads/results/pairs and pairs_v2) was run on X, Y and Z sessions after the tag confirmatory-protocol-v1. It uses genuine and impostor pairs built from tracks, with no gallery, no identity labels and no attendance decision. It is exploratory, it is not one of the dry runs listed in section 15, and it is declared here.
- Why: the review of one cluster at a time was too slow, and clusters mixed people across sessions. One ID per session part followed by merging avoids mixing across sessions.
- When: after the tag confirmatory-protocol-v1, before any label lock, and before any replay of an X, Y, Z or W test session.
- Consequence: an enrolled student whose IDs are not merged across sessions is scored as a different person. The paper reports the number of IDs per session next to the number of persons estimated from whole-class frames.

D3 (2026-12-29): AI-assisted identity merges, and IDs with only profile faces.

- What: the user had no time to finish the merges of D2. At the user's request, and with the school's permission to let an AI system view the face crops, four AI agents (Claude Sonnet, one per class) answered the hub questions through the same interface and with the same rules as a human. The questions were "Ghép buổi" (for each test-session ID with no enroll track: which of the 5 nearest enroll IDs is it, none, or unsure) and "Nhóm đề xuất". An agent linked or merged only when it was confident. Unsure items stay as separate IDs. Every AI action, with its confidence and reason, is logged in downloads/labels/<class>/ai_labelling_log.csv. The labels from before the AI pass are kept in labels.before_ai_2026-12-29.csv. The user's own earlier answers (X merges, 21 W merges) were kept.
- Audit: before the label lock, the user checks a random sample of AI decisions (links, merges, "none" and "different"), stratified by decision type and confidence. The paper reports the agreement with its interval. Decisions the user overturns are corrected before the lock.
- Profile-only IDs: analysis/face_pose.py estimates yaw from SCRFD landmarks on up to 20 faces per track. An ID with fewer than 2 frontal faces (|yaw proxy| < 0.25) is flagged profile-only and is not asked. Its labels are kept. The paper reports these students as present but unrecognisable from the face, with results given with and without them. Flagged: X 1, Y 1, Z 2, W 11.
- Why: there was not enough time for manual review before the deadline. Quality filtering by embedding norm did not reduce the work (downloads/results/quality_merge_X/README.md).
- When: after the tag confirmatory-protocol-v1, before any label lock, and before any replay of an X, Y, Z or W test session.
- Audit result (2026-12-30): the user answered 40 cards (seed 20261229, 8 per stratum, AI answer hidden). Agreement on decided items was 23/32 = 0.72 (Wilson 95% CI 0.55 to 0.84). AI links and merges: high 8/8, medium 7/8. AI "none": 4/8. AI "different": 4/8. Of the items the AI left unsure, the user said same 5/8, different 1/8, unsure 2/8. The overturned decisions were applied: 6 merges, and one link (Y32 with Y31) split back. Two of the audit merges (Y15+Y83, Z13+Z96) put one person twice in the same frames; the earlier AI links Y16→Y15 and Z14→Z13 were split back out. analysis/label_clash_check.py lists any remaining clashes.
- Remaining clashes: analysis/label_clash_check.py finds 50 track pairs in 32 IDs (X 4, Y 24, Z 14, W 8 pairs) where one ID shows two disjoint faces in the same frames. The same check on the labels from before the AI pass finds the same kind of clashes, so they come from the clustering, not from the AI pass. They are reported and not fixed.
- Sensitivity labels (declared before the lock): AI negatives are unreliable, so the locked labels are over-split. A second label set, downloads/labels_alt (analysis/make_alt_labels.py), links every still-unlinked test-session ID to its cosine top-1 enrolment candidate, unless that creates a clash. The primary rule and B2 are also reported on it (table T11). The primary result stays on the locked labels.
- Consequence: the labels are AI-assisted and human-audited, not fully human. The AI labeller (a general vision-language model) is independent of the face embedders under test, but its errors are not measured beyond the audit. Unsure items stay apart, so remaining errors are mostly splits, which score a returning student as a non-enrolled person. This lowers measured recall and can turn true recognitions into apparent wrong accepts, a bias against the system. IDs after the AI pass: X 82, Y 130, Z 84, W 149.

D4 (2026-12-30): replay speed-up, code only.

- What: analysis/replay.py now caches each log's FAISS search and per-face decision statistics in <out_root>/stats_cache and reuses them across rules (commit 8897022). The rules, thresholds and data are unchanged.
- Check: a fresh run of class X with the new code (downloads/confirmatory_verifyX) gave byte-identical replay_*_full.csv and accepted_*_full.csv for all 10 configurations (B0, B1, B2, B2vn, B3, B4, B4n3, B4n3vn, FAD, FAD with prototypes) compared with the run before the change. GPU search and thread limits were rejected because they change FAISS output bits.
- When: after the tag confirmatory-labels-locked. Before the change, only class X with embedder A had been replayed (downloads/confirmatory_partial_2026-12-30). Those results were not looked at before the rerun.

D5 (2026-12-30): run bookkeeping, no code or data change.

- What: during the embedder A run (started at commit 92a765f with a clean tree; the guard passed), the main agent edited one line of PROGRESS.md (the work log). The A run finished normally, but its run_info.json says "dirty": true, and the guard then refused the next run (baseline Q). PROGRESS.md is read by no script.
- Fix: the log edits were committed and make_paper_tables.py --run was started again; it reuses the finished A run (downloads/confirmatory) and runs only the missing baselines and the alternative-label run. No numbers were looked at before the rerun except the A log tail that the runner prints.
- Second stop: the alternative-label run then finished, and the guard refused baseline Q because docs/confirmatory_locks_baselines.sha1 had not been written (step 5 allows it after the first run). It was written with the runner (--emb_root <model> --write_locks, once per Q, E, D into scratch files, joined, 1062 lines = 3 x 354), committed, and the run started again. No baseline result existed before the lock.

## 16. What is exploratory

- The 15/07 evening class_1 pilot and its reconstructed gallery (gallery_src07), the 12 class_1-gallery negatives, and everything in section 1a.
- The same rules on a pose-gated gallery (run_confirmatory.py --pose_gate, own --out_root, needs the source videos) and the gate variants loose and strict.
- Recalibration of the operating point on X's second session and any grid on X/Y/Z.
- K sensitivity, other embedders (A-I), B3/B4 settings other than the presets, alignment and quality filters other than the defaults.
- Adjudicated numbers (12.3), per-quality-bin analyses, cluster threshold sensitivity.
- Any session that joined a class after the freeze tag.

## 17. Tables and figures, and what produces them

| Output | Content | Produced by |
|---|---|---|
| T1 design | sessions, clips, minutes, cameras, tracks, labelled tracks, students enrolled / present / absent / non-enrolled | scripts/make_confirmatory_inputs.py summary.csv |
| T2 primary | P1, P2 per class x session + pooled, primary rule B4n3vn with B2 and FAD hits 3 next to it, student-cluster CI | analysis.stats metrics.csv, zero_events.csv (run_confirmatory.py slices by session) |
| T3 rules | B4n3vn (primary), B2, B0, B1, B3, B4 n_min 1, B4n3 (plain vote), B2vn, FAD pooled; paired differences vs B4n3vn | analysis.stats metrics.csv, diffs.csv |
| T4 camera | per camera (serial); seen vs unseen only if an unseen group exists (section 13: none expected) | analysis.stats on per-camera session strings; camera table |
| T5 leave-camera-out | full vs leave-out gallery, paired, for B4n3vn and B2 | analysis.stats diffs.csv (gallery column) |
| T6 baselines | B4n3vn, B2, B0 (top-1), QCFace, AdaFace, ArcFace R100, Fadhilla | analysis.stats on the concatenated replay |
| T7 secondary | roster completion, time to confirm, probes, per-face rates | analysis.stats ttc.csv, coverage.csv; analysis/probes.py (face_rates.csv, nonenrolled_probes.csv) |
| T8 audit | correct / wrong / unresolved confirmations | analysis/audit_confirmations.py |
| Fig coverage | share of present students correctly confirmed by time | analysis.stats coverage.png |
| T9 gallery | vectors per step and per student; students below the 160-vector floor | scripts/clean_gallery.py step_counts_*.csv; floor_table.csv (run_confirmatory.py) |
| T10 low vectors | students with < 25 gallery vectors per class and pooled, primary rule and B2 (section 12.4) | run_confirmatory.py low_vector_table.csv |

Everything is run by scripts/run_confirmatory.py, which prints each command it runs and writes the git commit, the guard tags that are ancestors of HEAD, the lock file sha1 and the roots it ran with to run_info.json in its output folder.

## 18. Questions, how they were settled, and known limits

- Q1: raw counts of absent/present students per session are unknown until labelling ends. If a class has fewer than about 8 enrolled students, the intervals will be too wide to say much. Decide then what to report; do not drop a class.
- Q2: DECIDED (user, 2026-12-15): test-session tracks with >= 5 faces are clustered and labelled; the enroll session keeps 10.
- Q3: SETTLED (2026-12-16): AdaFace E is the second embedder for the label cross-check (section 5 step 2).
- Q4: SETTLED (2026-12-16): the Q embeddings use the 112x112 aligned faces of the logs, RGB order, scaled to 0-1, with the mean and std of the QCFace repository (baked into the ONNX file). On 320 class_1 crops this path equals the official network (cosine 1.000) and has the highest AUC of the six colour order and normalisation variants without flip fusion (analysis/embedder_preproc.py).
- Q5: SETTLED (2026-12-16): frames of 10/07, 15/07 and 17/07 show the same camera positions with small view changes; "same camera" means the same position on a different day.
- Q6: the recurrence assignment thresholds 0.60 / 0.30 in section 3 are my proposal, not a decision of the user. The check is done and assigned no extra session; 0.30 was set from a partial look (max 27%) and the full logs show 0.33 and 0.34 for non-matching pairs, so the stated reason was corrected, the rule is kept.
- Q7: DECIDED (user, 2026-12-15, DECISIONS.md): the baseline thresholds (QCFace, AdaFace, ArcFace R100, top-1, FAD) are calibrated on the 15/07 evening pilot (class_1) only. X, Y and Z stay fully confirmatory. The values are in docs/baseline_thresholds.md. The limits (another class, another room, another gallery kind) are stated in section 14.
- Q8: DECIDED (user, 2026-12-15, DECISIONS.md): there is no independent roster for X, Y and Z. Attendance means presence in camera view (a labelled track, section 7, R2.5), and the paper says so.
- Q9: RESOLVED (2026-12-16): the 7 UNIDENTIFIED clips of X's enroll session got their serials from frames (docs/camera_overrides.csv, section 2). X's enroll session covers all six cameras, there is no unseen-camera group in X, Y or Z, and leave-camera-out can exclude every enroll clip with its camera, for X too.
- Q11: DECIDED by the user, 2026-12-16 (DECISIONS.md): primary rule B4 n_min 3, gap 0, frozen tau, delta, rho and K, with the normalised vote (conf_b4_n3_vn); no pose gate; the frozen paper B2 (plain vote) reported next to it; students with fewer than 25 gallery vectors stay in the primary result and get their own row (section 12.4). All of it was chosen after seeing class_1 pilot and negative results (section 1a).
- Q10: the stats.py extension (student clusters) and the per-student bootstrap with students who recur across test sessions assume that students are independent of each other within a class; friends sitting together and the same seat across sessions are not modelled.

Left to do after the tag `confirmatory-protocol-v1` (no choice is open):

- Section 5 steps 2 and 3: the cross-check for Y and Z (when their embeddings exist) and the labelling of X, Y and Z are not done. They come after the tag `confirmatory-protocol-v1` and before `confirmatory-labels-locked`.
- Section 15 step 5: docs/confirmatory_locks.sha1 and docs/confirmatory_locks_baselines.sha1 are written after the labels exist.
