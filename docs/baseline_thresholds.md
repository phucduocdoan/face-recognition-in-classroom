# Baseline thresholds (R2.4), calibrated on the class_1 pilot

Status: frozen with the protocol tag confirmatory-protocol-v1. Source: docs/confirmatory_protocol.md section 14, DECISIONS.md (Q7: baselines are calibrated on the 15/07 evening pilot only; X/Y/Z stay confirmatory). Script: scripts/calibrate_baselines.py. Outputs and the exploratory pilot tables: downloads/results/baseline_calib_ungated/ (README.md there). Biometric data, not committed.

## Values

Paper objective, paper grid, K 200: no false attendance in the calibration checks, then highest calibration recall, then shortest median time to confirm. Where the optimum of the paper grid sat on an edge (tau 0.80, delta 0.20) or no point was safe, the grid was extended (tau 0.10-0.96, delta 0-0.40, same steps) and the extended optimum was used when it was better. Ties: highest tau, then highest delta, then highest rho. Recalibrated 2026-12-16 on the UNGATED gallery (the X/Y/Z galleries have no pose gate), with the normalised vote (vote_norm candidate, the vote of the primary rule). The decision to replace the old values was fixed before the result was seen. With the plain vote (k) the same points are selected, except Q B2, where rho is 0.6 instead of 0.8 (both are in the tied set).

| Model | Rule | tau | delta | rho | Grid used | Calibration recall (present students confirmed) | Tied points |
|---|---|---|---|---|---|---|---|
| QCFace (Q) | B0 | 0.90 | 0 | 0 | extended (no safe point with tau <= 0.80) | 6/16 | 1 |
| QCFace (Q) | B2 | 0.76 | 0.38 | 0.8 | extended (delta edge; better than the paper grid) | 15/16 | 30 |
| AdaFace (E) | B0 | 0.82 | 0 | 0 | extended (no safe point with tau <= 0.80) | 11/16 | 1 |
| AdaFace (E) | B2 | 0.76 | 0.36 | 0.8 | extended (delta edge; better than the paper grid) | 15/16 | 5 |
| ArcFace R100 (D) | B0 | 0.82 | 0 | 0 | extended (no safe point with tau <= 0.80) | 11/16 | 1 |
| ArcFace R100 (D) | B2 | 0.62 | 0.40 | 0.8 | extended (delta edge; better than the paper grid) | 15/16 | 20 |

Superseded values (calibrated on the pose-GATED gallery gallery_src07mg, plain vote; kept for comparison only, not used):

| Model | B0 tau | B2 tau / delta / rho | Calibration recall B0, B2 |
|---|---|---|---|
| QCFace (Q) | 0.90 | 0.80 / 0.38 / 0.6 | 5/16, 15/16 |
| AdaFace (E) | 0.82 | 0.74 / 0.36 / 0.8 | 12/16, 15/16 |
| ArcFace R100 (D) | 0.82 | 0.68 / 0.40 / 0.8 | 12/16, 15/16 |


B4 (n_min 3, min_gap 0) uses the B2 point of its model. FAD (hits 3, sample interval 5 s, K 200) uses tau only, and it uses the B2 tau for every embedder (decided: the frozen ArcFace FAD tau 0.62 is the B2 tau). scripts/run_confirmatory.py runs B0 at tau_b0, and B2, B4 n_min 3 and FAD at tau, delta, rho of the B2 point. The FAD at the B0 tau is in the pilot tables only.

Per-model files in the format of scripts/run_confirmatory.py (lines "tau: 0.76", "delta", "rho", "top_k", and "tau_b0: 0.90" for B0): downloads/results/baseline_calib_ungated/thresholds_Q.txt, _E.txt, _D.txt (use --thresholds_file). This file itself has tables, so the default of run_confirmatory.py (--emb_root without --tau) stops with "no value for tau" on purpose; pass the values explicitly (--tau --delta --rho --tau_b0) or use the per-model file. B0 and B2 get different taus.

## Procedure

- Data: class_1 15/07 evening, calibration clips CAM_07__195019.394 and CAM_07__195523.468 (both clips of the split "calib", 31,212 aligned faces; the same split the paper calibrated on). T07, T06, T02 are not used for any choice. No X/Y/Z log is read.
- Gallery of each model: the crops kept by the UNGATED class_1 gallery (downloads/results/gallery_source/manifest_src07m.csv, ID 37 merged into 30), 10,638 crops. Each crop is mapped to its log row (same clip and frame, greedy one-to-one match by cosine between the crop embedding and the ArcFace log embeddings, > 0.7), and the model's own log embedding of that row is taken. 10,588 mapped, 50 not mappable (0.5%, left out for every model). Only rows with aligned = 1 are kept (as the X/Y/Z galleries): 96 mapped rows are dropped, 10,492 vectors are used (16 students; the smallest is ID 17 with 187, ID 18 has 261). No model-specific cleaning was run: dedup, outlier and mislabel steps of the ungated gallery were decided with ArcFace A embeddings.
- Identities: downloads/results/gallery_source/track_labels_m.csv (track identity from crops, merge 37 -> 30, user answers). 16 enrolled students are present in the calibration clips. 11,477 of 31,212 faces (37%) are on tracks without identity.
- Checks (16 absent + 16 leave-one-out; the paper's third check, 2 other-class clips, is not available, see Limits). B0 and B2 only, one confirmation per identity on the first accepted face.
  - Absent(s): s stays in the gallery, the faces of tracks labelled s are not queried. A fail is an accepted face with label s on a track labelled with another identity. Faces on unlabelled tracks are not probes (they may really be s).
  - Leave-one-out(s): s is removed from the gallery, only the faces of tracks labelled s are queried; any accepted face is a false attendance.
- Selection: points with 0 failures in all 32 checks; highest recall = confirmed present students / 16 in the unmodified run; shortest median time (seconds from the start of the first calibration clip); ties as above. The checks use the normalised vote (vote_norm candidate).
- Grid: tau 0.30-0.80 step 0.02, delta 0-0.20 step 0.02, rho 0-1.0 step 0.2 (B0: tau only); extended: tau 0.10-0.96, delta 0-0.40.

## Commands

    .venv/bin/python scripts/calibrate_baselines.py gallery --manifest downloads/results/gallery_source/manifest_src07m.csv --drop_unaligned --out_dir downloads/results/baseline_calib_ungated
    .venv/bin/python scripts/calibrate_baselines.py calibrate --models A_orig A Q E D --variant pilot --vote_norm candidate --out_dir downloads/results/baseline_calib_ungated --a_orig downloads/results/gallery_source/gallery_src07m.faiss downloads/results/gallery_source/gallery_src07m_labels.pkl
    .venv/bin/python scripts/calibrate_baselines.py pilot --thresholds downloads/results/baseline_calib_ungated/selected_pilot.json --vote_norm candidate --out_dir downloads/results/baseline_calib_ungated --models Q E D

Baseline runs (protocol section 14), for example QCFace, with the values above:

    .venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/QCFace_ir100 --tau 0.76 --delta 0.38 --rho 0.8 --tau_b0 0.90 --ref_root downloads/confirmatory --out_root downloads/confirmatory_Q
    .venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/E_adaface_ir101_webface12m --tau 0.76 --delta 0.36 --rho 0.8 --tau_b0 0.82 --ref_root downloads/confirmatory --out_root downloads/confirmatory_E
    .venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/D_arcface_r100_ms1mv3 --tau 0.62 --delta 0.40 --rho 0.8 --tau_b0 0.82 --ref_root downloads/confirmatory --out_root downloads/confirmatory_D

## Sanity check with the frozen ArcFace (A)

Report only; the frozen point does not change. The same procedure on embedder A (ungated gallery, vote_norm candidate) does not land on the frozen point:

| Gallery | B0 safe optimum | B2 optimum |
|---|---|---|
| gallery_src07m (crop embeddings, ungated, A_orig) | 0.84 (extended; recall 9/16) | 0.60 / 0.20 / 1.0 (paper grid, 15/16, 22 tied) |
| rebuilt from log embeddings (aligned = 1, same method as Q, E, D) | 0.88 (extended; recall 1/16) | 0.68 / 0.20 / 1.0 (paper grid, 15/16, 44 tied) |

The frozen B2 point 0.62 / 0.20 / 0.8 fails the checks on the ungated galleries: 2 absent and 3 leave-one-out failures on gallery_src07m, 2 and 2 on the rebuilt one. The frozen B0 point 0.74 fails 9 and 8 checks on the two ungated galleries (it was safe on the gated crop gallery). No frozen value was changed.

## Limits

- 16 students and 32 checks: a point is safe or not on a handful of faces (one look-alike pair, 31 and 17, decides several optima). Recall differences of 1/16 are single students. Ties and flat regions are large for B2 (5 tied points for E, 30 for Q, 20 for D in the extended grid; delta 0.34-0.40, rho anywhere in 0-0.8, because at K 200 the runner-up is mostly absent and delta, rho rarely bind); the chosen point is the most conservative of the tied set, not a unique optimum.
- Check (d) of the paper (two clips of another class) is not used: the paper's two clips are 15/07 morning, which is class X, and no X/Y/Z log may be replayed. A sensitivity with two 16 Jun clips (the two with most faces; nobody enrolled) changed nothing for A and Q (see the README); E and D have no embeddings of those clips (a CPU re-embed was stopped), so that sensitivity is not run for them. If the user wants check (d) in the objective, it needs E and D embeddings of these clips from reembed.py on the GPU.
- No second-session check (T07, T06, T02 are for reporting only). Absent check weakened by the 37% unlabelled faces.
- Gallery cleaning not redone per embedder; the log embeddings of Q, E, D come from reembed.py (and the gallery has no pose gate; 96 unaligned crops were dropped; aligned_flag_mismatch of up to a few faces per clip).
- The thresholds are exploratory choices on one class and one room; they are the baselines' disadvantage or advantage in unknown proportion (protocol Q7).
