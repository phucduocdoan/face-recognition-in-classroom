# Fadhilla et al. track-confirmation pipeline (baseline FAD, R2.3/R2.4)

Source: M. Fadhilla, R. Wandri, D. Suryani, Y. Arta, "Edge-based Face Recognition Pipeline
Optimization for Class Attendance System", Sistemasi: Jurnal Sistem Informasi 15(9), 2026,
pp. 3691-3706. DOI 10.32520/stmsi.v15i9.6918
(https://sistemasi.ftik.unisi.ac.id/index.php/stmsi/article/view/6918). Read from the public PDF,
Sec. 3.2, 3.3, 4.1. The paper is about Raspberry Pi 5 runtime optimisation; the attendance rule is a
small part of it and is described in a few sentences. I did not look for released code.

## What the paper says

- Pipeline (Sec. 3.2): frame sampling at fixed intervals -> face detector (Haar Cascade, or YuNet)
  -> crop resized to 160x160 -> FaceNet (keras-facenet) 512-d embedding -> cosine matching.
- Gallery: 18 students, six frontal reference photos each, "processed through the same detector and
  embedding model ... to generate prototype vectors for each student". How the six embeddings
  become the prototype is not stated.
- Open set: "a student is identified only if their highest similarity value to the database exceeds
  a certain threshold; otherwise, the face is classified as unknown". Threshold 0.75, chosen among
  0.65 / 0.70 / 0.75 on 54 known and 16 unknown face samples (Table 2).
- Tracking: "Each detected face is associated with a cross-frame track using a combination of
  Intersection over Union (IoU) and the center distance between consecutive bounding boxes".
- Confirmation: "A student is considered confirmed present only if their identity is successfully
  matched at least 3 times on the same track."
- Sampling: one frame every 5 s (tested 3 / 5 / 10 s); confirm hits tested 2 / 3. Final setting
  (end of Sec. 4): threshold 0.75, interval 5 s, confirm hits 3, frame scale 0.75, Haar Cascade.
- Evaluation: three videos of 5-6 min, 18 students, 53 student-video instances; threshold and
  temporal parameters were chosen on the same recording domain (the paper says so itself).

## Parameters

| Parameter | Paper value | Status |
|---|---|---|
| per-face score | cosine to prototype, top-1 | given |
| threshold tau | 0.75 (FaceNet) | given; not transferable to our embedder |
| margin delta, vote rho | none | given (absent) |
| confirm hits | 3 (2 tested) | given |
| sample interval | 5 s (3, 10 tested) | given |
| detector, tracker | Haar / YuNet; IoU + centre distance | thresholds, max age, min hits NOT given |
| prototype construction | one vector per student | construction not given |
| consecutive hits? | "at least 3 times on the same track" | not stated; counted, not required consecutive |
| time of presence | - | not given |
| hits for different identities on one track | - | not stated |

## Choices made in analysis/replay.py (rule FAD)

1. Same cached per-face search results as B0..B4. FAD acceptance is the B0 test (top-1 candidate
   with score >= tau; delta = rho = 0). Parameters: `--tau`, `--hits` (default 3),
   `--sample_interval` (default 5 s, 0 = every logged frame), `--top_k` (does not change top-1).
2. Tracks are the tracks of our extract.py logs (camera, track_id); we do not re-implement the
   paper's IoU + centre-distance tracker. Untracked faces (track_id < 0) cannot confirm.
3. Sampling: instants are fixed at 0, s, 2s, ... of the clip clock (log time_sec, not the session
   offset), s = `sample_interval`. For each instant the logged frame nearest to it is taken (the earlier
   one on a tie), with all its faces. The nearest frame is chosen among all logged frames before
   unaligned faces are dropped, so a sampled frame whose faces are all unaligned matches nothing (as
   a pipeline that fails to align a face at that instant). If the nearest logged frame is more than
   half a recognition interval (about 0.1 s) from the instant, no face was logged there (or the clip
   is over) and the instant gives nothing; this tolerance is my addition, without it the last frame
   would be reused for every later instant. Our logs recognise every 5th frame (about 0.2 s), so
   "5 s" thins the data about 25-fold; the track then needs to be alive at three sampled frames.
4. Hits are counted per (camera, track, identity), need not be consecutive, and never pool across
   tracks or cameras (this is the difference from B4). The student is confirmed at the time of the
   hit-th match; confirmation is per session (union over cameras, as for B0..B4).
   The accepted-face dump (`--dump_accepted`) carries hits, sample_interval and fad_prototypes for FAD
   rows, so the audit can tell variants apart and traces a FAD confirmation to the hits of the one track
   that reached `hits` (protocol section 8).
5. Gallery: default is every gallery vector (nearest-neighbour). `--fad_prototypes` (rule FAD
   alone) replaces it by one L2-normalised mean embedding per identity, which is the closest reading
   of the paper's prototypes.
6. tau must be set for our embedder; 0.75 is a FaceNet value. It is not recalibrated here.
