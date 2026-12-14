# Baselines for R2.4: embedders, QCFace, Fadhilla et al., Son et al.

Written 2026-12-14 (task S12, research only). [Fact] = checked in this session (command or source text). [Infer] = my reading, to confirm. Checkpoints and hashes: models/embedders/SOURCES.md.

## 1. Embedder checkpoints (paper Table 4 A-H, plus QCFace and one extra)

How core.embedder takes them: `FaceEmbedder(model)` calls `insightface.model_zoo.get_model(path.onnx)`, which builds `ArcFaceONNX` for any ONNX whose input is square, >=112 and divisible by 16. `ArcFaceONNX` always swaps BGR to RGB and feeds raw 0-255 pixels; it sets mean/std = 127.5/127.5 unless one of the first 8 graph nodes has a name starting with Sub (or _minus) and one with Mul (or _mul), in which case it sets 0/1 (the model normalises itself). `FaceEmbedder.extract_embeddings` pads every call to a batch of 32.

| Id | Model / data | Format (size) | Input and normalisation | Out | Licence | Via --embedder .onnx? |
|---|---|---|---|---|---|---|
| A | ArcFace R50 / WebFace600K = buffalo_l w600k_r50 | .onnx (174 MB) | 112x112 RGB, (x-127.5)/127.5 | 512 | InsightFace: non-commercial research | Direct, already the default. [Fact] runs through get_model. |
| B | ArcFace R50-PFC / WebFace600K | .onnx (174 MB) | same | 512 | same | Direct. [Fact] get_model returns ArcFaceONNX, mean/std 127.5. |
| C | ArcFace R100 / Glint360K | .onnx (261 MB) | same | 512 | same | Direct. [Fact]. Alternative: antelopev2.zip glintr100.onnx (also insightface; not checked if identical). |
| D | ArcFace R100 / MS1MV3 | .onnx (261 MB) | same | 512 | same | Direct. [Fact]. |
| E | AdaFace IR-101 / WebFace12M | PyTorch Lightning .ckpt (1.5 GB, because it includes the 617k-class head; backbone keys start "model.") | 112x112 **BGR**, (x/255-0.5)/0.5; README warns InsightFace is RGB | 512, L2-normalised, plus a separate norm output | Free for non-commercial research; commercial needs MSU licence | **Needs conversion.** Export backbone only; the wrapper must flip RGB to BGR inside (insightface feeds RGB) and use Sub then Mul nodes. Needs AdaFace net.py (build_model("ir_101")); torch.load with weights_only=True works [Fact]. Third-party ONNX exist (yakhyo/adaface-onnx, HF CVLface) but they are not official. A 2026 GitHub mirror README says RGB, the official README says BGR: follow the official code and verify numerically. |
| F | MagFace iResNet100 / MS1MV2 | .pth (283 MB), keys "features.module.*" (+ "fc.weight" shard, drop it), arch iresnet100, epoch 25 [Fact] | cv2.imread BGR, ToTensor only (/255), mean 0, std 1 (inference/gen_feat.py) [Fact] | 512, **not** normalised; magnitude is the quality score | Code Apache-2.0; no separate weights licence stated | **Needs conversion.** Wrapper: flip RGB to BGR, Sub(0) then Mul(1/255) (insightface needs both node types to pick mean 0/std 1; a lone Mul would silently give 127.5/127.5). Use MagFace repo models/iresnet.py. |
| G | FaceNet Inception-ResNet-v1 / VGGFace2 | .pt state dict (112 MB) | **160x160** RGB, fixed standardisation (x-127.5)/128 | 512 | facenet-pytorch MIT; weights ported from davidsandberg/facenet (MIT) | **Needs conversion** (copy models/inception_resnet_v1.py from facenet-pytorch, do not pip install into .venv). After export, input 160 is fine for get_model (160%16==0) and cv2.dnn resizes the 112x112 aligned face to 160, but that is an upsample of the 112 crop; the paper may have aligned at 160 directly (unknown). |
| H | SFace 2021dec | .onnx (38.7 MB) | 112x112, Sub/Mul inside the graph, raw 0-255 RGB | **128** | Apache-2.0; training data not documented (opencv_zoo issue 313) | Direct but with two caveats [Fact]: (1) the graph has a fixed batch of 1, so `extract_embeddings` (batch 32) raises INVALID_ARGUMENT; need a per-face loop or re-export with a dynamic batch axis; (2) embeddings are 128-d, so any code assuming 512 must be checked (the empty-input fallback in core.embedder is 512). After a batch-1 loop, insightface output equals cv2.FaceRecognizerSF.feature (cos = 1.0 on 4 test images). |
| Q | QCFace-Arc IR100 (WACV 2026) | .pth (905 MB; state_dict with "backbone.*" and "head.weight" 512x93431, plus optimizer) | 112x112 **RGB**, ToTensor then Normalize mean [0.5312, 0.4265, 0.3753], std [0.2873, 0.2555, 0.2496] (hard-coded in train/dataloader.py and validation_hq/dataloader.py) | 512, not normalised; magnitude = recognisability | MIT for code; no weights statement | **Needs conversion; done.** models/embedders/QCFace_ir100/qcface_ir100_rgb255.onnx (backbone only, input raw RGB 0-255, normalisation baked in as Sub/Mul so insightface picks mean 0/std 1). Then `extract.py --embedder .../qcface_ir100_rgb255.onnx` works unchanged [Fact: get_model -> ArcFaceONNX, 0.0/1.0; ORT vs torch max abs diff 4.2e-5]. |
| I | ArcFace R100 / MS1MV2 (stand-in for Son et al.) | .onnx (261 MB) | same as A | 512 | InsightFace: non-commercial research | Direct. |

Facts about the model files worth knowing:
- A' (model_zoo "WebFace600K" GDrive file) is a different network from buffalo_l's w600k_r50 (different sha256, cos about 0 between their embeddings of the same images). Keep using buffalo_l for A. B is a separate model again. Do not mix their galleries.
- C and D have the same file size only because they are the same R100 architecture; the hashes differ.
- Only the log's raw norm column survives extract.py (L2-normalised vectors are stored), so the magnitude of MagFace/QCFace is available from the `norm` column, not from the embedding.
- Every embedder needs its own extraction pass (logs store embeddings of one model), i.e. one GPU pass per embedder per clip; galleries must be rebuilt per embedder (build_gallery.py with --embedder).

### QCFace specifics
- Paper: Duc-Phuong Doan-Ngo, Thanh-Dang Diep, Thanh Nguyen-Duc, Thanh-Sach Le, Nam Thoai, "QCFace: Image Quality Control for boosting Face Representation & Recognition", WACV 2026 (Oral), arXiv 2510.15289 (17 Oct 2025). Code https://github.com/hpcc-hcmut/QCFace (MIT code licence). Note: it is not CVPR 2025; the repo BibTeX says 2025.
- Released weights: IR100 and IR18 only (no IR50), hosted on SharePoint, no GitHub release assets. The README does not say which training set; the IR100 head has 93,431 classes, i.e. **MS1MV3** (the code comment says ni=10572 for CASIA-WebFace, 93431 for MS1MV3). So the fair paired comparison inside our table is D (ArcFace R100 / MS1MV3) vs Q (QCFace R100 / MS1MV3): same backbone and data, different loss. IR18 (CASIA vs MS1MV3 unknown) was not downloaded.
- The repo has no inference script and no alignment code; it assumes pre-aligned 112x112 crops (the same ArcFace template as InsightFace, as in the standard HQ benchmark sets). [Infer] it matches our aligner's output.
- Repo bug: `iresnet.iresnet100(num_classes=...)` raises TypeError (iresnet.py passes pretrained, progress positionally to _iresnet(arch, block, layers, **kwargs)); also `from torchvision.models.utils import load_state_dict_from_url` fails on torchvision >= 0.13. I bypassed both in a scratch script (stub module, call _iresnet('iresnet100', IBasicBlock, [3,13,30,3], num_classes=512)), keys matched strictly.
- Preprocessing check was inconclusive [Fact]: on 680 unaligned class_1 label crops (17 IDs x 40, resized to 112), pair AUC was QCFace repo-norm 0.594, QCFace with (x-127.5)/127.5 0.579, QCFace BGR 0.576, buffalo_l 0.724, Glint360K R100 0.743. The differences between QCFace variants are too small to confirm the normalisation, and unaligned crops are not representative. Re-check with aligned crops through analysis/pairs.py (genuine/impostor TAR@FAR) before trusting QCFace numbers. Possible mismatch: those mean/std may be the CASIA statistics rather than MS1MV3.
- How to use the magnitude: QCFace trains the norm to represent recognisability. Plain cosine ignores it; the repo also offers a QMagFace-style similarity (validation_hq/similarity/qmagface.py, alpha/beta set per model in similarity.py). For R2.4 report both: cosine only (drop-in, same decision rules), and optionally a quality gate on the `norm` column (e.g. drop faces below a calibration-chosen norm). The gate must be chosen on calibration only.

Conversion recipe that worked for Q (scratchpad script, not in the repo; adapt for E, F, G):
```
net = iresnet._iresnet('iresnet100', iresnet.IBasicBlock, [3,13,30,3], num_classes=512)
net.load_state_dict({k[9:]: v for k,v in ck['state_dict'].items() if k.startswith('backbone.')})
class W(nn.Module):  # input: RGB 0-255, NCHW float
    forward(x): return net((x - MEAN*255) * (1/(255*STD)))
torch.onnx.export(W, x, out, input_names=['input'], output_names=['embedding'],
                  dynamic_axes={'input':{0:'batch'},'embedding':{0:'batch'}}, opset_version=13, dynamo=False)
# then rename the first Sub node "Sub_0" and first Mul node "Mul_0" (torch names them "/Sub", "/Mul"; insightface checks startswith('Sub'/'Mul') in the first 8 nodes)
```
Always load untrusted checkpoints with `torch.load(..., weights_only=True)` and run Python with `-I`. The four torch files here (E, F, G, Q) all loaded with weights_only=True.

## 2. Fadhilla et al. (paper ref [24])

- Citation: M. Fadhilla, R. Wandri, D. Suryani, Y. Arta, "Edge-Based Face Recognition Pipeline Optimization for Class Attendance System", Sistemasi: Jurnal Sistem Informasi 15(9), 3691-3706, 2026, DOI 10.32520/stmsi.v15i9.6918, CC BY-SA 4.0. PDF https://sistemasi.ftik.unisi.ac.id/index.php/stmsi/article/download/6918/1393. [Fact] read in full. (The title is "Pipeline Optimization", the system is a Raspberry Pi 5 study; the track confirmation is only a few lines.)
- Pipeline [Fact, Sec 3.2-3.3]:
  1. Frame sampling at a fixed time interval, baseline **5 s** (3, 5, 7, 10 s tried). Not every frame, not 25 fps.
  2. Detector: OpenCV **Haar cascade** (baseline); YuNet (cv2.FaceDetectorYN) compared and not better. Optional frame downscale 0.75 (chosen as sweet spot) and static ROI (not helpful, e.g. 1920x1080 ROI (73,330,1836,996)).
  3. Crop (no landmark alignment mentioned), resize **160x160**, **FaceNet** from the keras-facenet library, 512-d. [Infer] keras-facenet ships the davidsandberg 20180402-114759 VGGFace2 weights, same family as our G; not verified.
  4. Enrollment: 18 students, **6 frontal reference photos each**, same detector and embedder, one prototype per student (stored in .npy). How the 6 vectors become a prototype (mean vs several) is **not stated**; "prototype" suggests one vector, likely the mean [Infer].
  5. Open set: cosine similarity of the query to the prototypes; accept the best student if similarity >= **0.75**, else "unknown". Threshold chosen among {0.65, 0.70, 0.75} on 54 known and 16 unknown face crops from class videos, preferring low FAR (Table 2: at 0.75 FAR 18.75%, FRR 22.22%).
  6. Tracking: associate detections across consecutive sampled frames by **IoU plus centre distance** (no thresholds stated).
  7. Confirmation: a student is present when matched **at least 3 times on the same track** ("confirm hits" = 3, tried 2 and 3; at 5 s, hits 2 gave 48 confirmed, hits 3 gave 47).
- Data: three 1920x1080 videos, 5:16, 5:27, 5:40 (16:23 total), 199 sampled frames, 18 enrolled students, 53 student-video present instances, 1,892 face detections. Ground truth: manual per-video appearance of each registered student. Parameters chosen on samples from the same video collection (no held-out set, acknowledged). Metrics: known accuracy, unknown rejection, FAR/FRR, confirmed students (47 at baseline), runtime, CPU, RAM, temperature.
- Missing from the paper (needed to re-implement faithfully): Haar parameters (scaleFactor, minNeighbors, min size), tracker thresholds and max gap, whether 3 hits must be consecutive, how prototypes are built from 6 photos, whether a track re-matches after an unknown, alignment, any normalisation of the crop, code/data availability (none found), per-student precision (only "confirmed students" and coverage are reported, no false-attendance count).

How to run it on our logs [Infer]:
- Level 1 (decision rule only, our detector, tracker and embedder A): per track, count recognised sampled frames (use recognition frames only, optionally thin to one per 5 s using time_sec), best-match cosine to a per-identity mean prototype of the gallery, accept at tau 0.75 (top-1, no margin, no vote = analysis/replay B0 with prototype index instead of top-K), confirm after 3 accepted hits on one track (B4-like with N_min=3, g=5 s, but per track not per label). Fixed parameters {tau 0.75, hits 3, interval 5 s}; no calibration, as published.
- Level 2: Level 1 with their embedder: extract with G (needs conversion, 160 px) and re-build a prototype gallery from 6 photos per student.
- Level 3 (full re-implementation incl. Haar + IoU tracker) cannot be replayed from our logs because the logs hold YOLO detections and ByteTrack ids; it needs a separate raw-video run (CPU is enough, Haar on sampled frames). Say plainly in the paper which level was run.
- Caveat: Fadhilla's cosine 0.75 is on FaceNet embeddings; on ArcFace the cosine scale differs, so Level 1 with A at tau 0.75 is "their rule", not "their system". Also report a calibrated tau for fairness (same objective as ours: no false attendance on calibration).

## 3. Son et al. (paper ref [20])

- Citation: N. T. Son, B. N. Anh, T. Q. Ban, L. P. Chi, B. D. Chien, D. X. Hoa, et al., "Implementing CCTV-Based Attendance Taking Support System Using Deep Face Recognition: A Case Study at FPT Polytechnic College", Symmetry 12(2), 307, 2020, DOI 10.3390/sym12020307 (open access, MDPI). [Fact] read from the article HTML.
- Pipeline [Fact]:
  1. Input: indoor CCTV (camera at 2.8 m, faces at 2-4 m, deployed 2.5-3.5 m), archived video cut into **2-minute jobs**; only the students scheduled for that class (from the academic portal) are matched.
  2. Detector and alignment: **MTCNN** with 5 landmarks, face aligned by landmarks. Frame sampling rate **not stated** (I did not find one).
  3. Embedder: **ArcFace LResNet100E-IR @ ms1m-refine-v2** (insightface MXNet model, = MS1MV2 R100, our row I), 512-d (the article text says 500). FaceNet compared and rejected (accuracy 0.633 mean vs ArcFace 0.830 over four classifiers).
  4. Enrollment: each student records about 30 s of video (>=720p, 30 fps); HopeNet head pose picks frames at yaw -0.3, 0, +0.3 rad, 3 faces per angle, **9 embeddings per student**.
  5. Classifier: **weighted KNN, K = 5, distance threshold 1.07** (a face farther than 1.07 from its neighbours is "unknown"); distance type not stated, [Infer] Euclidean on L2-normalised embeddings (1.07 would correspond to cosine about 0.43). SVMs and Naive Bayes were worse.
  6. Tracking by connected components: boxes in different frames are linked if at most **2 frames apart** and intersection ratio (IoU-like) **> 0.4**, transitively; components with **> 10 frames** are kept.
  7. Per-track "summarization": sliding window **s = 10** over the boxes of each component; a label wins the window if it covers **>= 0.6** of the window, else the whole window is "Unknown"; wrong labels are relabelled and later windows continue with the corrected labels.
  8. Attendance: check-in window 15 min before to 15 min after class start, check-out in the last 15 min (leaving earlier = absent); the system outputs first-appearance time; the teacher has the final say.
- Data: 120 students in 5 classes; test = 7,490 manually labelled face images from 2 sessions, 60 labels including "unknown" (staircase camera, many passers-by). Results: ArcFace + WKNN 91.3% per-face accuracy, 92.7% after summarization (false positives about 1%), 98.5% excluding unknowns; recall called the main weakness. Speed: 12 videos in 1,200 s on i5-3470 + GTX 1050 Ti.
- Missing: source of the video frame rate used for the 2-frame gap and 10-frame window, the weighting formula of "weighted KNN", the distance definition, how the window ratio is counted (frames vs time, "the time that label appears"), the session-level attendance accuracy (not reported: only per-face accuracy), code (not found). Note: Son et al. do not report session-level false attendance either, which supports our Table 1 claim "session-level attendance accuracy: No".

How to run it on our logs [Infer]:
- Replace detector/tracker with ours (YOLO + ByteTrack track ids) or reimplement their connected-component linking from boxes in the log (columns frame, x1..y2, track_id are present; recognition runs on 1 of 5 frames, so a "2 frames apart" rule must be scaled: our rows are 5 frames apart at 25 fps).
- Matching: KNN K=5 over the gallery (their gallery has 9 vectors per student; ours has up to 1,000, so use their K=5 on a gallery thinned to 9 farthest-point samples per identity as the faithful variant, and K=5 on the full gallery as the strong variant), distance 1.07 via cosine >= 1 - 1.07^2/2 = 0.4275 if embeddings are normalised.
- Decision: window s = 10 faces per track, majority label with ratio >= 0.6, then "present" at first window that labels a student. Session list = students with at least one labelled window (they report no minimum duration beyond the 10-frame track length).
- Use embedder I (ArcFace R100 MS1MV2) for the faithful version and A for the common-embedder version.

## 4. Suggested protocol for R2.4 (for discussion, nothing run)

1. Embedder table (cheap, no new decision code): B, C, D, I direct; H via a batch-1 loop; Q, E, F, G after conversion. Re-extract the class_1 15/07 clips per embedder (GPU, one embedder at a time, after the S5 job), rebuild the gallery per embedder, replay B2 calibration-frozen per model as in Table 4. Also run analysis/pairs.py with `--pairs_in` on the other sessions (no labels needed) to compare embedders at fixed pairs.
2. QCFace pair: D vs Q on the same data and backbone; cosine only and cosine + norm gate.
3. Pipelines: Fadhilla (Level 1, optionally Level 2) and Son (windowed KNN) as extra rules in analysis/replay.py, run with the paper's published parameters first (fixed, uncalibrated) and again calibrated under our objective (zero false attendance on calibration, then highest recall), same clips, same metrics (session recall, false attendance, time to confirm).
4. Claims: Say which fidelity level each baseline reached (rule-only vs full pipeline). Neither paper reports session-level false attendance, so only recall/time can be compared to their own numbers, which come from different data.

## 5. Open problems

- Licensing and ethics: all InsightFace weights are non-commercial research; AdaFace similar; training datasets (MS1MV2/MS1MV3 derive from MS-Celeb-1M, WebFace, Glint360K, VGGFace2) carry their own terms; the paper should state them (R2.7).
- QCFace normalisation not confirmed (see section 1) and the released checkpoint's training set is inferred from the head size, not documented.
- AdaFace channel order: official README says BGR; verify numerically on aligned faces (genuine/impostor AUC under both orders) when converting E.
- G (FaceNet) at 160 px: the original paper's input handling for 112 aligned crops is unknown.
- A' versus A: confirm with the authors which WebFace600K R50 file the paper meant (A is assumed buffalo_l, as the pipeline description says).
