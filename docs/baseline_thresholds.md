# Baseline thresholds (R2.4), calibrated on the class_1 pilot

Status: DRAFT until the protocol tag. Source: docs/confirmatory_protocol.md section 14, DECISIONS.md (Q7: baselines are calibrated on the 15/07 evening pilot only; X/Y/Z stay confirmatory). Script: scripts/calibrate_baselines.py. Outputs and the exploratory pilot tables: downloads/results/baseline_calib/ (README.md there). Biometric data, not committed.

## Values

Paper objective, paper grid, K 200: no false attendance in the calibration checks, then highest calibration recall, then shortest median time to confirm. Where the optimum of the paper grid sat on an edge (tau 0.80, delta 0.20) or no point was safe, the grid was extended (tau 0.10-0.96, delta 0-0.40, same steps) and the extended optimum was used when it was better. Ties: highest tau, then highest delta, then highest rho.

| Model | Rule | tau | delta | rho | Grid used | Calibration recall (present students confirmed) |
|---|---|---|---|---|---|---|
| QCFace (Q) | B0 | 0.90 | 0 | 0 | extended (no safe point with tau <= 0.80) | 5/16 |
| QCFace (Q) | B2 | 0.80 | 0.38 | 0.6 | extended (delta edge; better: 15/16 vs 13/16) | 15/16 |
| AdaFace (E) | B0 | 0.82 | 0 | 0 | extended (no safe point with tau <= 0.80) | 12/16 |
| AdaFace (E) | B2 | 0.74 | 0.36 | 0.8 | extended (delta edge; better: 15/16 vs 13/16) | 15/16 |
| ArcFace R100 (D) | B0 | 0.82 | 0 | 0 | extended (no safe point with tau <= 0.80) | 12/16 |
| ArcFace R100 (D) | B2 | 0.68 | 0.40 | 0.8 | extended (tau and delta edges; better: 15/16 vs 14/16) | 15/16 |

B4 (n_min 3, min_gap 0) uses the B2 point of its model. FAD (hits 3, sample interval 5 s, K 200) uses tau only, and it uses the B2 tau for every embedder (decided: the frozen ArcFace FAD tau 0.62 is the B2 tau). scripts/run_confirmatory.py runs B0 at tau_b0, and B2, B4 n_min 3 and FAD at tau, delta, rho of the B2 point. The FAD at the B0 tau is in the pilot tables only.

Per-model files in the format of scripts/run_confirmatory.py (lines "tau: 0.80", "delta", "rho", "top_k", and "tau_b0: 0.90" for B0): downloads/results/baseline_calib/thresholds_Q.txt, _E.txt, _D.txt (use --thresholds_file). This file itself has tables, so the default of run_confirmatory.py (--emb_root without --tau) stops with "no value for tau" on purpose; pass the values explicitly (--tau --delta --rho --tau_b0) or use the per-model file. B0 and B2 get different taus.

## Procedure

- Data: class_1 15/07 evening, calibration clips CAM_07__195019.394 and CAM_07__195523.468 (both clips of the split "calib", 31,212 aligned faces; the same split the paper calibrated on). T07, T06, T02 are not used for any choice. No X/Y/Z log is read.
- Gallery of each model: the crops kept by the gated gallery (downloads/results/gallery_gate/manifest_src07mg.csv, ID 37 merged into 30), 10,582 crops. Each crop is mapped to its log row (same clip and frame, greedy one-to-one match by cosine between the crop embedding and the ArcFace log embeddings, > 0.7), and the model's own log embedding of that row is taken. 10,532 mapped, 50 not mappable (0.5%, left out for every model), 0 unaligned. No model-specific cleaning was run: dedup, outlier and mislabel steps of the gated gallery were decided with ArcFace A embeddings.
- Identities: downloads/results/gallery_source/track_labels_m.csv (track identity from crops, merge 37 -> 30, user answers). 16 enrolled students are present in the calibration clips. 11,477 of 31,212 faces (37%) are on tracks without identity.
- Checks (16 absent + 16 leave-one-out; the paper's third check, 2 other-class clips, is not available, see Limits). B0 and B2 only, one confirmation per identity on the first accepted face.
  - Absent(s): s stays in the gallery, the faces of tracks labelled s are not queried. A fail is an accepted face with label s on a track labelled with another identity. Faces on unlabelled tracks are not probes (they may really be s).
  - Leave-one-out(s): s is removed from the gallery, only the faces of tracks labelled s are queried; any accepted face is a false attendance.
- Selection: points with 0 failures in all 32 checks; highest recall = confirmed present students / 16 in the unmodified run; shortest median time (seconds from the start of the first calibration clip); ties as above.
- Grid: tau 0.30-0.80 step 0.02, delta 0-0.20 step 0.02, rho 0-1.0 step 0.2 (B0: tau only); extended: tau 0.10-0.96, delta 0-0.40.

## Commands

    .venv/bin/python scripts/calibrate_baselines.py gallery
    .venv/bin/python scripts/calibrate_baselines.py calibrate --models A_orig A Q E D --variant pilot
    .venv/bin/python scripts/calibrate_baselines.py pilot --thresholds downloads/results/baseline_calib/selected_pilot.json --models Q E D

Baseline runs (protocol section 14), for example QCFace, with the values above:

    .venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/QCFace_ir100 --tau 0.80 --delta 0.38 --rho 0.6 --tau_b0 0.90 --landmarks_root downloads/confirmatory --out_root downloads/confirmatory_Q
    .venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/E_adaface_ir101_webface12m --tau 0.74 --delta 0.36 --rho 0.8 --tau_b0 0.82 --landmarks_root downloads/confirmatory --out_root downloads/confirmatory_E
    .venv/bin/python scripts/run_confirmatory.py --emb_root downloads/logs_emb/D_arcface_r100_ms1mv3 --tau 0.68 --delta 0.40 --rho 0.8 --tau_b0 0.82 --landmarks_root downloads/confirmatory --out_root downloads/confirmatory_D

## Sanity check with the frozen ArcFace (A)

The same procedure on embedder A did not land on the frozen point under the current labels.

| Gallery | B0 safe optimum | B2 optimum, paper grid | B2 optimum, extended grid |
|---|---|---|---|
| gallery_src07mg (crop embeddings, as in the pilot results) | 0.74 (the frozen value) | 0.72 / 0.20 / 0.8 | 0.64 / 0.32 / 0.8 (16/16) |
| rebuilt from log embeddings (same crops, same method as Q, E, D) | 0.80 (grid edge) | 0.64 / 0.20 / 1.0 | same recall and time (no gain) |

The frozen B2 point 0.62 / 0.20 / 0.8 fails the checks with the current labels: 2 absent and 4 leave-one-out failures on gallery_src07mg (IDs 31 -> 17 with 59 faces, 30 -> 18, 12 -> 34, 17 -> 14), 2 and 2 on the rebuilt gallery. The frozen B0 point 0.74 is safe on gallery_src07mg and fails 2 + 2 on the rebuilt one. No frozen value was changed. The spread between the two ArcFace galleries (B0 0.74 vs 0.80; B2 tau 0.72 vs 0.64) is the size of the noise in this calibration.

## Limits

- 16 students and 32 checks: a point is safe or not on a handful of faces (one look-alike pair, 31 and 17, decides several optima). Recall differences of 1/16 are single students. Ties and flat regions are large for B2 (5 tied points for E, 52 for Q, 60 for D; delta 0.32-0.40, rho anywhere in 0-0.8, because at K 200 the runner-up is mostly absent and delta, rho rarely bind); the chosen point is the most conservative of the tied set, not a unique optimum.
- Check (d) of the paper (two clips of another class) is not used: the paper's two clips are 15/07 morning, which is class X, and no X/Y/Z log may be replayed. A sensitivity with two 16 Jun clips (the two with most faces; nobody enrolled) changed nothing for A and Q (see the README); E and D have no embeddings of those clips (a CPU re-embed was stopped), so that sensitivity is not run for them. If the user wants check (d) in the objective, it needs E and D embeddings of these clips from reembed.py on the GPU.
- No second-session check (T07, T06, T02 are for reporting only). Absent check weakened by the 37% unlabelled faces.
- Gallery cleaning not redone per embedder; the log embeddings of Q, E, D come from reembed.py (aligned_flag_mismatch of up to a few faces per clip).
- The thresholds are exploratory choices on one class and one room; they are the baselines' disadvantage or advantage in unknown proportion (protocol Q7).
