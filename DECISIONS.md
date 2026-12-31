# Decisions

Newest first within each area. One line each: the decision, why, date.

## Annotators

- Identity confirmation, label review and the AI audit are described as done by student annotators from the faculty (user 2026-12-31). Number of annotators and their confidentiality agreement: authors to supply.

## Paper strategy

- Primary rule for X/Y/Z: B4 n_min=3, gap 0, frozen tau/delta/rho/K, with the normalised vote (count / min(K, candidate's gallery vectors); preset conf_b4_n3_vn), NO gallery pose gate; frozen paper B2 reported next to it. Why: with the plain vote a student with < 160 gallery vectors can never be accepted; the useful part of the gate is already implied by aligned=1. Baselines use the same vote. (user, 2026-12-16)
- Class W added to the confirmatory test (user, 2026-12-23): W = 2025-07-11_morning (enroll) + 2025-07-18_morning + 2025-07-25_morning (tests), found by a full session x session face recurrence (18/07→11/07 0.89, 25/07→11/07 0.89, 18↔25 0.80/0.72; other classes ≤ 0.35); the user also checked the whole-class frames. Added after the protocol tag but before any X/Y/Z/W replay result or label lock: a declared deviation (protocol section 15). Same rules, thresholds and labelling as X/Y/Z. Other sessions: 16/06 afternoon = paper demo class of 8 (excluded), 16/07 morning = one-session class (excluded), 17/07 evening = another class (only as negative). Class membership confirmed from recurrence + whole-class frames; no per-face check.
- Overnight 2026-12-24 (user): commit locally after each batch, no push; the machine does NOT merge identity labels (it only ranks/flags proposed groups for the user); extra lanes: update private notes, literature scan for a follow-up paper (generic keywords only), disk cleanup; user asks for anything else that speeds up submission.
- Students with < 25 vectors in the gallery stay in the primary result and also get their own descriptive row; nobody is excluded for having few images. (user, 2026-12-16)
- Labelling order: X first, the main agent checks it, then Y and Z; no result is computed until all three are labelled. (user, 2026-12-16)
- The main agent may tag confirmatory-protocol-v1 locally once the protocol/code edits are in and the tests pass (no push). (user, 2026-12-16)
- class_1 IDs 30 and 37 are the same student (user, 2026-12-15, review hub answers): merge 37 into 30 everywhere (gallery, track labels); the "ID 37 = non-enrolled latecomer" assumption was wrong. User answers in downloads/review/answers.json override crop-derived track labels for the tracks they cover (e.g. T07 track 2350, crop-labelled ID 6, is ID 30).
- 17/07 evening: the user confirms IDs 18 and 33 (class_1) attend it; all other candidate matches are other people. (2026-12-15)
- Ethics info (R2.7): the user skips it for now (2026-12-15); the response letter keeps it as a TODO for the authors.
- All user reviews go through one local web app (review hub, 127.0.0.1) with the questions, images and answer inputs built in; the cluster labelling page is redesigned to one cluster at a time with plain Vietnamese instructions (user: the old page was too hard). (2026-12-15)
- Batch B (user, 2026-12-15 14:08): run autonomously (commit local, no push, backlog); order: recurrence + re-cluster X/Y/Z first so labelling can start, then negative benchmark/quality/pairs (CPU) alongside GPU re-embeds of QCFace, AdaFace (E) and ArcFace R100 (D) only; build a sheet of 17/07-evening tracks matching class_1 students for the user to confirm (possible cross-session test for class_1).
- Protocol open questions (user, 2026-12-15): test-session tracks with ≥5 faces are clustered for labelling (Q2); baseline thresholds (QCFace, FAD, top-1) calibrated on the 15/07 pilot only, X/Y/Z stay fully confirmatory (Q7); no real roster for X/Y/Z: present = has a labelled track, stated in the paper (Q8). FAD params accepted as proposed: tau 0.62, sample interval 5 s (+0 s sensitivity), hits 3 (+2), prototype and full-gallery both reported, our tracker as approximation.
- Overnight runs: commit locally on paper-v4 after each batch, never push (user, 2026-12-15). Self-made decisions go to docs/backlog.md.
- Confirmatory X/Y/Z protocol (user, 2026-12-15): thresholds = frozen paper B2 point (tau 0.62, delta 0.20, rho 0.8, K 200), no recalibration (recalibration on X's 2nd session reported only as exploratory); gallery = every user-labelled track of the class's first session, all cameras, through the 4 cleaning steps with today's parameters (leave-camera-out drops the test camera); primary endpoints = identity-correct attendance recall over present students + false attendance count, per class × session, CI by cluster bootstrap over students; secondary: roster completion, time-to-confirm, per camera. Baselines (R2.4): QCFace embedding, Fadhilla et al. track confirmation, top-1 cosine (≈B0). Spec: docs/confirmatory_protocol.md (to be frozen with a git tag).
- Confirmatory cross-session test on three recurring classes found by track recurrence (good tracks, cos>0.55): X = 10/07 morning, 15/07 morning, 17/07 morning; Y = 10/07 afternoon, 17/07 afternoon; Z = 11/07 afternoon, 16/07 afternoon (71-92% recurrence; class_1 recurs in no session as a class; on the full logs max 0.34, on 17/07 evening, which IDs 18 and 33 attend). Enroll on the first session, test on later ones; protocol frozen (git tag) before any test result. Replaces the earlier 17/07-evening plan. (user, 2026-12-15)
- Identity labels for X/Y/Z: cluster tracks by embedding (ArcFace + one non-ArcFace model), the user reviews/merges/splits on a 127.0.0.1 page; anonymous IDs per class (X01.., Y01.., Z01..); declare machine-suggested labels (R1.10). (user, 2026-12-15)
- Leave-camera-out (R2.6) on X/Y/Z: each test camera with and without that camera in the gallery. (user, 2026-12-15)
- Reconstructed gallery (gallery_src07, 10,528 vectors; after merging ID 37 into 30: src07m, 10,638) replaces the lost paper gallery for all new 15/07 numbers (R1.2 matrix, baselines); declare it in paper + response letter. (user, 2026-12-15)
- Annotator: the user labels (detection set + new-session tracks); declare it as not independent. (user, 2026-12-15)
- Scope: >1 month, full plan incl. leave-camera-out (R2.6), a prior pipeline baseline, full reproducibility package. (user, 2026-12-15)
- The paper gallery list is lost (user, 2026-12-15); rebuild it by matching each crop to its source clip (crop frame number + max cosine to that clip's log, cos>0.7) and keeping only the paper's gallery clips. Lands within 1% of the paper's counts (10,528 vs 10,629). Crops with ambiguous source (cos≤0.7) are left out so no test-clip crop can leak in. (2026-12-15)
- Strategy A: keep 15/07 evening (class_1) as the exploratory/pilot study and add new evaluations with a protocol frozen before results are seen. Answers R1.1/R2.1. (2026-12-14)
- Use unlabeled sessions first: (1) large open-set negative benchmark with the class_1 gallery against all other classes, (3) per-camera/time quality stats, (2) track-pair verification benchmark for embedder baselines. (2026-12-14; positive test now the X/Y/Z cross-session plan above)

- Risk-controlled attendance: not started; the user said to leave it for now after seeing the results (2026-12-30). Overnight 2026-12-30 (user answers 1a, 2a, 3a; Q4 asked, default b): when the tables finish, check them and fill notes/new_results_for_paper.md and the [PENDING] spots of notes/response_letter_draft.md; on a run failure, fix plumbing that does not touch number computation (record as a deviation) and rerun, else stop for the user; commit locally per batch, no push; no risk-control prototype until the advisor decides. (2026-12-30)

- Overnight 2026-12-30b (user: "theo de xuat"): fill the response-letter TODOs; 1a run every pilot analysis the existing data allows (exploratory), leave lost-data items as [TODO: authors]; 2a speed benchmark on the GPU, one job at a time; 3a literature by web search with generic queries only, unverified items marked; 4a commit locally per batch, no push. Authors-only items stay open: consent/permission documents, retention, title, 144 detection frames. (2026-12-30)

## Data

- 17/07 evening is a different class from 15/07 evening; label it with anonymous IDs if used. (2026-12-14)
- `_diem_danh` clips are roll calls; ignore them for now. (2026-12-14)
- Only 15/07 evening has face labels (downloads/drive_videos_2/extracted, 17 IDs, 110,492 crops). (2026-12-14)

## Data access

- The no-sharing rule means no outside people see the data and nothing is published; processing face crops by the AI assistant for labelling is covered by the school permission (user, 2026-12-30). The paper says the crops were processed by a hosted AI model and seen by no one outside the team. (2026-12-30)

- Detection set (144 frames) is annotated model-assisted, not blind: SCRFD prefill (never the YOLO detectors under test), AI review for false and missed boxes, the user verifies every frame; edits vs prefill are reported. Disclosed in the paper. User request, 2026-12-30.

- After the audit (AI positives 15/16, negatives 8/16), lock the over-split labels and add an alternative label set (cosine top-1 links for unlinked test IDs) as a pre-declared sensitivity table T11, rather than a second review of about 250 items. User chose (a), 2026-12-30.

- AI labelling: the user is busy and asked on 2026-12-29 that the AI do the identity labelling itself. Sonnet sub-agents answer "Ghép buổi" and "Nhóm đề xuất" through the hub API. Only confident links and merges are applied; unsure ones stay separate, which can only over-split. Every action is logged in downloads/labels/<cls>/ai_labelling_log.csv, with backups in *.before_ai_2026-12-29.csv. A human audit of a random sample is needed before locking, and the paper must disclose AI-assisted labelling plus the audit agreement (protocol deviation D3). This replaces "the machine never merges labels" (2026-12-24). (2026-12-29)

- AI face viewing for labelling trial: user said on 2026-12-25 that the school has given permission. Sonnet sub-agents may view face crops of class X to suggest merges. Suggestions go to downloads/labels/X/ai_trial/ only, never into labels.csv; the user approves every merge, and any use is disclosed in the paper. (2026-12-25)
